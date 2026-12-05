"""Prespecified offline photometric robustness study; no simulator/model retuning.

Run freeze, fit, then evaluate only when the 60-scene image group is complete.
Train/validation use corrected independent camera-calibration scenes. Test uses
one post-shift RGB per physical scene, transformed offline without geometry edits.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb

from learn_goal import ROOT, DATA, OUT as STANDARD, color_features, metric, tensor
from learn_heatmap import Heatmap, project, predict

OUT = ROOT / "results/appearance"
CONDITIONS = {
    "neutral": {"hue_turns": 0., "saturation_factor": 1., "rgb_gains": [1., 1., 1.]},
    "warm_dim": {"hue_turns": 0., "saturation_factor": 1., "rgb_gains": [.75, .60, .45]},
    "hue_shift": {"hue_turns": 1/3, "saturation_factor": 1., "rgb_gains": [1., 1., 1.]},
    "desaturated": {"hue_turns": 0., "saturation_factor": .25, "rgb_gains": [1., 1., 1.]},
}
METHODS = ["standard_heatmap", "augmented_heatmap", "cyan_quadratic", "saturation_geometry"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def transform(images, condition):
    spec = CONDITIONS[condition]
    x = images.astype(np.float32)/255
    if spec["hue_turns"] != 0 or spec["saturation_factor"] != 1:
        hsv = rgb_to_hsv(x)
        hsv[..., 0] = (hsv[..., 0] + spec["hue_turns"]) % 1
        hsv[..., 1] = np.clip(hsv[..., 1]*spec["saturation_factor"], 0, 1)
        x = hsv_to_rgb(hsv)
    return np.rint(np.clip(x*np.array(spec["rgb_gains"], dtype=np.float32), 0, 1)*255).astype(np.uint8)


def augment(x):
    """Global per-image HSV changes, preserving all spatial coordinates."""
    r, g, b = x.unbind(1)
    high = x.amax(1)
    low = x.amin(1)
    diff = high-low
    denom = diff.clamp_min(1e-8)
    hue = torch.where(high == r, ((g-b)/denom) % 6,
                      torch.where(high == g, (b-r)/denom+2, (r-g)/denom+4))/6
    hue = torch.where(diff > 1e-8, hue, 0.)
    sat = torch.where(high > 1e-8, diff/high.clamp_min(1e-8), 0.)
    n = len(x)
    hue = (hue + torch.empty((n, 1, 1), device=x.device).uniform_(-.5, .5)) % 1
    sat = (sat*torch.empty((n, 1, 1), device=x.device).uniform_(.35, 1.25)).clamp(0, 1)
    val = (high*torch.empty((n, 1, 1), device=x.device).uniform_(.5, 1.15)).clamp(0, 1)
    h6 = hue*6
    sector = h6.floor().long() % 6
    fraction = h6-h6.floor()
    p, q, t = val*(1-sat), val*(1-sat*fraction), val*(1-sat*(1-fraction))
    channel_values = ((val, q, p, p, t, val), (t, val, val, q, p, p), (p, p, t, val, val, q))
    rgb = torch.stack([torch.stack(v, 1).gather(1, sector[:, None]).squeeze(1) for v in channel_values], 1)
    gains = torch.empty((n, 3, 1, 1), device=x.device).uniform_(.8, 1.2)
    return (rgb*gains).clamp(0, 1)


def geometry_features(images, ratio):
    """Hue-invariant largest saturated component, with a relative threshold.

    Saturation cutoff is a fixed fraction of each image's 99.9th percentile.
    Remove border-touching components and implausible areas (<8 or >800 pixels).
    Geometry/threshold candidate set is fixed before validation/test evaluation.
    """
    features, found = [], []
    for image in images:
        hsv = rgb_to_hsv(image.astype(np.float32)/255)
        saturation, value = hsv[..., 1], hsv[..., 2]
        valid = value > .05
        scale = np.quantile(saturation[valid], .999) if valid.any() else 1.
        components, count = label((saturation > ratio*scale) & valid)
        sizes = np.bincount(components.ravel(), minlength=count+1)
        border = np.unique(np.r_[components[0], components[-1], components[:, 0], components[:, -1]])
        sizes[border] = 0
        sizes[(sizes < 8) | (sizes > 800)] = 0
        largest = int(sizes.argmax())
        if sizes[largest] > 0:
            yy, xx = np.nonzero(components == largest)
            u, v = xx.mean()/image.shape[1], yy.mean()/image.shape[0]
            found.append(True)
        else:
            u, v = .5, .75
            found.append(False)
        features.append([1., u, v, u*u, u*v, v*v])
    return np.asarray(features), np.asarray(found)


def input_paths():
    return [DATA/"train.npz", DATA/"val.npz", DATA/"scenes.json",
            STANDARD/"color_baseline.npz", *[STANDARD/f"heatmap_seed{s}.pt" for s in range(3)],
            Path(__file__).with_name("learn_heatmap.py"), Path(__file__).with_name("learn_goal.py")]


def freeze(args):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/"protocol.json").exists():
        raise FileExistsError("Protocol already frozen; do not overwrite it after viewing test outcomes.")
    pack = {s: np.load(DATA/f"{s}.npz") for s in ("train", "val")}
    assert [len(pack[s]["rgb"]) for s in ("train", "val")] == [1200, 240]
    scenes = json.loads((DATA/"scenes.json").read_text())
    poses = {s: sorted({r["pose_trial"] for r in scenes if r["split"] == s}) for s in ("train", "val")}
    assert not set(poses["train"]) & set(poses["val"])
    write(OUT/"protocol.json", {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": digest(__file__),
        "input_hashes": {str(p.relative_to(ROOT)): digest(p) for p in input_paths()},
        "training_images": 1200, "validation_images": 240, "size": [160, 120], "pose_trial_groups": poses,
        "test_unit": "one fixed-camera postshift image per each of 60 independent physical scenes; same image across conditions and methods",
        "test_source": "results/sim/test/smooth_correction/trial_*_postshift.png",
        "conditions": CONDITIONS,
        "condition_disclosure": "Offline global RGB/HSV transforms, not rerendered illumination/materials, no camera-pose change. Hue shift is novel relative to clean data but within augmentation's full hue support. Desaturation is stronger than augmentation's minimum saturation factor.",
        "models": "Same 27,849-parameter Heatmap class, calibrated geometric unprojection at z=.03m. Standard already has mild per-channel gains .95-1.05.",
        "augmentation": {"hue_turns": [-.5, .5], "saturation_factor": [.35, 1.25], "value_factor": [.5, 1.15], "channel_gains": [.8, 1.2], "sampling": "independent uniform per image and update; HSV then RGB gains; clip to [0,1]"},
        "budget": {"seeds": [0, 1, 2], "epochs": 40, "batch_size": 32, "optimizer": "Adam", "lr": .001, "lr_factor_at_epoch26": .25, "loss": "cross entropy to 3-pixel Gaussian pixel heatmap"},
        "selection": "Minimum clean-validation mean Euclidean XY error, per seed, matching standard. No selection on transformed validation or test.",
        "geometry_control": {"threshold_ratios": [.6, .7, .8, .9], "threshold": "ratio * 99.9th percentile saturation among pixels V>.05", "component": "largest nonborder component with 8..800 pixels", "fallback_uv": [.5, .75], "calibration": "6-term quadratic centroid features, least squares on original training images only", "selection": "ratio with minimum clean validation mean XY error"},
        "primary_statistic": "All-scene mean Euclidean localization error (mm), seeds averaged within each scene before paired scene bootstrap. Equal-weight mean across the three transformed conditions is the robustness summary; neutral is separate.",
        "uncertainty": {"unit": "physical scene", "paired_resamples": 10000, "seed": 20261205, "percentiles": [2.5, 97.5]},
        "limits": ["Fixed camera and single bin geometry; no visual imitation from human RGB.", "Only offline appearance prediction; transformed-image robot success is not tested.", "Three training seeds are not 180 independent test scenes.", "Calibration scenes share 40 training/10 validation robot pose trajectories, with independent bin coordinates; split is grouped by pose trajectory."],
    })
    print("Frozen", OUT/"protocol.json", digest(OUT/"protocol.json"), flush=True)


def verify_inputs():
    protocol = json.loads((OUT/"protocol.json").read_text())
    for relative, expected in protocol["input_hashes"].items():
        assert digest(ROOT/relative) == expected, f"Changed frozen input: {relative}"
    assert digest(__file__) == protocol["source_sha256"], "Frozen appearance implementation changed"
    return protocol


def fit(args):
    verify_inputs()
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tr, va = [np.load(DATA/f"{s}.npz") for s in ("train", "val")]
    x, y, uv = tr["rgb"], tr["xy_m"], project(tr["xy_m"])
    candidates = []
    for ratio in [.6, .7, .8, .9]:
        features, train_found = geometry_features(x, ratio)
        weights = np.linalg.lstsq(features, y, rcond=None)[0]
        vf, val_found = geometry_features(va["rgb"], ratio)
        candidates.append({"ratio": ratio, "validation": metric(vf@weights, va["xy_m"]), "train_found": int(train_found.sum()), "val_found": int(val_found.sum()), "weights": weights.tolist()})
    chosen = min(candidates, key=lambda a: a["validation"]["mean_mm"])
    np.savez(OUT/"geometry_control.npz", weights=np.asarray(chosen["weights"]), ratio=chosen["ratio"])
    write(OUT/"geometry_selection.json", {"candidates": candidates, "selected_ratio": chosen["ratio"], "selection": "clean validation only"})
    history, runs = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = Heatmap().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        begin, best = time.perf_counter(), float("inf")
        for epoch in range(1, 41):
            if epoch == 26:
                for group in optimizer.param_groups:
                    group["lr"] *= .25
            model.train()
            losses = []
            for ids in np.array_split(rng.permutation(len(x)), (len(x)+31)//32):
                rgb = augment(tensor(x[ids], device))
                target = torch.tensor(uv[ids], dtype=torch.float32, device=device)
                squared = (model.coords[None]-target[:, None]).square().sum(-1)
                target_probability = (-squared/(2*3.**2)).softmax(1)
                score = model(rgb)
                loss = -(target_probability*score.log_softmax(1)).sum(1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            error = metric(predict(model, va["rgb"], device), va["xy_m"])["mean_mm"]
            history.append({"seed": seed, "epoch": epoch, "augmented_training_cross_entropy": float(np.mean(losses)), "clean_validation_mm": error})
            if error < best:
                best = error
                torch.save({"state": model.state_dict(), "seed": seed, "epoch": epoch, "protocol_sha256": digest(OUT/"protocol.json")}, OUT/f"augmented_seed{seed}.pt")
            if epoch in [1, 5, 10, 20, 40]:
                print("augmented", seed, epoch, "clean validation mm", error, flush=True)
        packet = torch.load(OUT/f"augmented_seed{seed}.pt", map_location=device)
        model.load_state_dict(packet["state"])
        runs.append({"seed": seed, "selected_epoch": packet["epoch"], "clean_training": metric(predict(model, x, device), y), "clean_validation": metric(predict(model, va["rgb"], device), va["xy_m"]), "seconds": time.perf_counter()-begin, "checkpoint_sha256": digest(OUT/f"augmented_seed{seed}.pt")})
        write(OUT/"training_history.json", history)
        write(OUT/"training_runs.json", runs)
    write(OUT/"fit_complete.json", {"runs": runs, "total_fit_seconds": time.perf_counter()-started, "device": device, "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None, "protocol_sha256": digest(OUT/"protocol.json"), "geometry_control_sha256": digest(OUT/"geometry_control.npz")})
    print("Completed all three appearance fits", flush=True)


def evaluate(args):
    verify_inputs()
    assert (OUT/"fit_complete.json").is_file()
    files = sorted(args.images.glob("trial_*_postshift.png"))
    scene_ids = np.array([int(p.name.split("_")[1]) for p in files])
    scenes = np.load(ROOT/"results/sim/inputs/test.npz")
    assert len(files) == 60 and set(scene_ids) == set(scenes["trial_ids"]), "Wait for the complete frozen 60-scene group"
    lookup = {int(i): k for k, i in enumerate(scenes["trial_ids"])}
    targets = np.stack([(scenes["goals"][lookup[i]]+scenes["shifts"][lookup[i]])[:2] for i in scene_ids])
    imgs = np.stack([np.array(Image.open(p).convert("RGB").resize((160, 120), Image.Resampling.LANCZOS)) for p in files])
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cyan = np.load(STANDARD/"color_baseline.npz")["weights"]
    geometry = np.load(OUT/"geometry_control.npz")
    models = {}
    for method in METHODS[:2]:
        models[method] = []
        for seed in range(3):
            path = STANDARD/f"heatmap_seed{seed}.pt" if method == "standard_heatmap" else OUT/f"augmented_seed{seed}.pt"
            packet = torch.load(path, map_location=device)
            model = Heatmap().to(device)
            model.load_state_dict(packet["state"])
            model.eval()
            models[method].append(model)
    predictions, errors, metrics = {}, {}, {}
    for condition in CONDITIONS:
        images = transform(imgs, condition)
        cf = color_features(images)
        gf, gf_found = geometry_features(images, float(geometry["ratio"]))
        pred = {"cyan_quadratic": (cf@cyan)[None], "saturation_geometry": (gf@geometry["weights"])[None]}
        for method, nets in models.items():
            pred[method] = np.stack([predict(net, images, device) for net in nets])
        metrics[condition] = {}
        for method in METHODS:
            key = condition+"__"+method
            predictions[key] = pred[method]
            individual = np.linalg.norm(pred[method]-targets[None], axis=-1)*1000
            # Average each seed's error, not the errors of ensembled predictions.
            errors[key] = individual.mean(0)
            metrics[condition][method] = {"mean_mm": float(individual.mean()), "median_scene_mm": float(np.median(errors[key])), "p90_scene_mm": float(np.percentile(errors[key], 90)), "per_seed_mean_mm": individual.mean(1).tolist()}
        metrics[condition]["saturation_geometry"]["components_found"] = int(gf_found.sum())
        if condition == "neutral":
            selected = [0, 20, 40]
            sheet = Image.new("RGB", (160*4, 120*3))
            for row, i in enumerate(selected):
                for col, c in enumerate(CONDITIONS):
                    sheet.paste(Image.fromarray(transform(imgs[i:i+1], c)[0]), (160*col, 120*row))
            sheet.save(OUT/"appearance_examples.png")
    np.savez_compressed(OUT/"predictions.npz", scene_ids=scene_ids, target_xy_m=targets, **predictions)
    np.savez_compressed(OUT/"per_scene_errors.npz", scene_ids=scene_ids, **errors)
    rng = np.random.default_rng(20261205)
    index = rng.integers(0, 60, (10000, 60))
    comparison = {}
    for condition in [*CONDITIONS, "transformed_macro"]:
        ev = {m: errors[condition+"__"+m] if condition in CONDITIONS else np.mean([errors[c+"__"+m] for c in CONDITIONS if c != "neutral"], axis=0) for m in METHODS}
        comparison[condition] = {}
        for method in METHODS:
            ci = np.percentile(ev[method][index].mean(1), [2.5, 97.5])
            comparison[condition][method] = {"mean_mm": float(ev[method].mean()), "scene_bootstrap_ci_mm": ci.tolist()}
        for baseline in ["standard_heatmap", "cyan_quadratic", "saturation_geometry"]:
            delta = ev["augmented_heatmap"]-ev[baseline]
            comparison[condition]["augmented_minus_"+baseline] = {"mean_difference_mm": float(delta.mean()), "paired_scene_bootstrap_ci_mm": np.percentile(delta[index].mean(1), [2.5, 97.5]).tolist()}
    write(OUT/"test_manifest.json", {"protocol_sha256": digest(OUT/"protocol.json"), "source_sha256": digest(__file__), "test_inputs_sha256": digest(ROOT/"results/sim/inputs/test.npz"), "image_paths_and_hashes": {str(p.relative_to(ROOT)): digest(p) for p in files}, "scene_count": 60, "input_size": [160, 120], "input_resize": "PIL LANCZOS from physical postshift PNG before offline color transform", "evaluated_utc": datetime.now(timezone.utc).isoformat()})
    write(OUT/"analysis.json", {"scene_count": 60, "training_seeds": 3, "metrics": metrics, "paired_statistics": comparison, "unit": "mm", "uncertainty_unit": "scene; seeds averaged within scene, transforms paired within scene", "causal_scope": "Offline image localization, not transformed-image robot success."})
    plot(comparison)
    print(json.dumps(comparison, indent=2), flush=True)


def plot(statistics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw={"width_ratios": [1.2, 1]})
    names = {"standard_heatmap": "Standard CNN", "augmented_heatmap": "Color-augmented CNN", "cyan_quadratic": "Cyan quadratic", "saturation_geometry": "Hue-invariant geometry"}
    colors = ["#4775b8", "#bd482f", "#7c5694", "#338369"]
    for k, method in enumerate(METHODS):
        axes[0].plot(range(4), [statistics[c][method]["mean_mm"] for c in CONDITIONS], "o-", color=colors[k], label=names[method], markersize=3, linewidth=1.2)
        a = statistics["transformed_macro"][method]
        lo, hi = a["scene_bootstrap_ci_mm"]
        axes[1].barh(3-k, a["mean_mm"], color=colors[k], height=.6)
        axes[1].errorbar(a["mean_mm"], 3-k, xerr=[[a["mean_mm"]-lo], [hi-a["mean_mm"]]], fmt="none", color="black", linewidth=.8, capsize=2)
    axes[0].set_xticks(range(4), ["Clean", "Warm/dim", "Hue +120°", "Desat."])
    axes[0].set_ylabel("Mean XY error (mm)")
    axes[0].set_title("Fixed-camera appearance shifts")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    axes[1].set_yticks(range(4), [names[m] for m in METHODS[::-1]], fontsize=7)
    axes[1].set_xlabel("Mean XY error (mm), 95% scene CI")
    axes[1].set_title("Three shifted conditions, averaged")
    fig.tight_layout(pad=.5, w_pad=1.2)
    fig.savefig(OUT/"appearance_robustness.pdf")
    fig.savefig(OUT/"appearance_robustness.png", dpi=220)
    plt.close(fig)
    (OUT/"figure_caption.txt").write_text("Offline global photometric transforms of the same 60 post-shift Isaac RGB frames. Left: all-scene mean Euclidean bin XY localization error; each CNN averages errors over three seeds. Right: equal-weight mean across warm/dim, +120-degree hue, and 0.25-saturation conditions; 95% intervals bootstrap paired physical scenes (10,000 resamples), not seeds or pixels. Calibration and camera geometry are fixed. These are image-localization tests, not robot trials under changed illumination.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit", "evaluate"])
    parser.add_argument("--images", type=Path, default=ROOT/"results/sim/test/smooth_correction")
    arguments = parser.parse_args()
    {"freeze": freeze, "fit": fit, "evaluate": evaluate}[arguments.action](arguments)
