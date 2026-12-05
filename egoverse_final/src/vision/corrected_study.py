"""Matched-budget correction of calibration pose coverage, frozen before fresh test.

Six arms = static1200/corrected1200/corrected4800 x mild/broad color training.
All use the same corrected held-pose validation split and update budget.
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

from learn_heatmap import Heatmap, project, predict
from learn_goal import tensor, metric, color_features
from appearance_study import augment, transform, CONDITIONS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/vision_corrected"
DATA = ROOT/"data/vision_corrected"
ARMS = [(d, a) for d in ["static1200", "corrected1200", "corrected4800"] for a in ["mild", "broad"]]
STEPS, BATCH, EVAL_EVERY, LR_DROP = 1520, 32, 38, 988


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def freeze(args):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/"protocol.json").exists(), "Do not replace a frozen protocol"
    sources = [Path(__file__), Path(__file__).with_name("learn_heatmap.py"), Path(__file__).with_name("learn_goal.py"), Path(__file__).with_name("appearance_study.py")]
    write(OUT/"protocol.json", {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {p.name: sha(p) for p in sources},
        "arms": [f"{d}_{a}" for d, a in ARMS], "seeds": [0, 1, 2],
        "data": {"static": "data/vision/train.npz, first1200", "corrected": "data/vision_corrected/train.npz, first1200 or all4800", "validation": "same corrected960images for every arm", "intended_pairing": "Old and corrected first1200trainXY and scheduledpose IDs/rows match exactly via old seeds398001/398002; verify after collection", "independence": "Scheduled training pose trajectories0..39; validation40..49; fresh physical60scenes seed2026120412 not read during fitting/selection"},
        "architecture": {"class": "learn_heatmap.Heatmap", "parameters": 27849, "input": [3, 120, 160], "output": "30x40 spatial heatmap, softmaxexpectedpixel, calibrated plane unprojection at z=.03m"},
        "training": {"updates": STEPS, "batch_size": BATCH, "image_presentations": STEPS*BATCH, "sampling": "independent uniform image sampling with replacement; same seed gives identical indices for equal-size arms", "optimizer": "Adam", "learning_rate": .001, "lr_drop_update": LR_DROP, "lr_factor": .25, "loss": "cross entropy to Gaussian3pixel heatmap", "evaluation_updates": "step1 and every38updates through1520", "metric": "full clean training and full corrected-validation mean Euclidean XY error in mm, same metric on both; augmented minibatchCE stored separately"},
        "augmentation": {"mild": "independent per-image channel gains uniform[.95,1.05], identical to original standard", "broad": "EXACT original appearance_study.augment: hue[-.5,.5]turns,saturation[.35,1.25],value[.5,1.15],channelgains[.8,1.2],clip[0,1]"},
        "selection": "Per arm and seed, minimum corrected-clean-validation mean XY error. No test selection. Report all18fits. Physical comparisons fix static1200 vs corrected4800 and mild/broad variants, seed0, before test; no choice of dataset size from test.",
        "validation_stress": "At selected checkpoints, measure four already-fixed appearance conditions for diagnosis only; these do not select checkpoints.",
        "test": {"images": "results/sim/corrected_test/oracle/smooth_correction/trial_*_postshift.png", "scene_input": "hardware-supplied fresh60scene NPZ", "conditions": CONDITIONS, "read_gate": "all18 selected checkpoints and selection_frozen.json exist before opening fresh RGB/targets", "statistics": "average per-seed error within physical scene; paired scene bootstrap10000draws seed20261208; all60 scenes retained"},
        "physical_exports": ["clean_static_mild", "clean_corrected4800_mild", "clean_static_broad", "clean_corrected4800_broad", "hue_static_broad", "hue_corrected4800_broad"],
        "limits": ["Matched budget isolates unique-data count, not optimal convergence at every size:1200has~40.53expectedpasses,4800~10.13.", "Calibration correction includes visible articulation propagation and removing calibration-only collision effects; equal-size effect is data-pipeline correction, not more images.", "Fixed camera/object/task. Broadhue transform is synthetic and within its augmentation support.", "This is a follow-up intervention after discovering previous errors; only the new60physical scenes are newly held out."]})
    print("Frozen corrected study", sha(OUT/"protocol.json"), flush=True)


def verify_source():
    p = json.loads((OUT/"protocol.json").read_text())
    for name, expected in p["source_sha256"].items():
        assert sha(Path(__file__).with_name(name)) == expected, f"Changed study source {name}"
    return p


def input_manifest():
    old = np.load(ROOT/"data/vision/train.npz")
    corrected = np.load(DATA/"train.npz")
    val = np.load(DATA/"val.npz")
    assert len(old["rgb"]) == 1200 and len(corrected["rgb"]) == 4800 and len(val["rgb"]) == 960
    old_meta = json.loads((ROOT/"data/vision/scenes.json").read_text())
    new_meta = json.loads((DATA/"scenes.json").read_text())
    old_train = [r for r in old_meta if r["split"] == "train"]
    new_train = [r for r in new_meta if r["split"] == "train"]
    new_val = [r for r in new_meta if r["split"] == "val"]
    assert np.array_equal(old["xy_m"], corrected["xy_m"][:1200])
    assert all(all(a[k] == b[k] for k in ["x", "y", "pose_trial", "pose_row"]) for a, b in zip(old_train, new_train[:1200]))
    assert not {r["pose_trial"] for r in new_train} & {r["pose_trial"] for r in new_val}
    paths = [ROOT/"data/vision/train.npz", DATA/"train.npz", DATA/"val.npz", DATA/"scenes.json", DATA/"collection.json"]
    result = {"hashes": {str(p.relative_to(ROOT)): sha(p) for p in paths}, "paired_first1200_XY_and_scheduled_poses": True,
              "train_counts": [1200, 1200, 4800], "validation_count": 960,
              "train_pose_groups": sorted({r["pose_trial"] for r in new_train}), "validation_pose_groups": sorted({r["pose_trial"] for r in new_val})}
    write(OUT/"input_manifest.json", result)
    return old, corrected, val, np.array([r["pose_trial"] for r in new_val])


def pose_macro_error(pred, target, groups):
    error = np.linalg.norm(pred-target, axis=1)*1000
    return float(np.mean([error[groups == g].mean() for g in np.unique(groups)]))


def fit(args):
    verify_source()
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    old, corrected, va, val_groups = input_manifest()
    old_rgb, old_xy = old["rgb"], old["xy_m"]
    corrected_rgb, corrected_xy = corrected["rgb"], corrected["xy_m"]
    val_rgb, val_xy = va["rgb"], va["xy_m"]
    history, runs = [], []
    checkpoints = OUT/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for dataset, augmentation in ARMS:
        arm = dataset+"_"+augmentation
        images = old_rgb if dataset == "static1200" else corrected_rgb[:1200] if dataset == "corrected1200" else corrected_rgb
        targets = old_xy if dataset == "static1200" else corrected_xy[:1200] if dataset == "corrected1200" else corrected_xy
        uv = project(targets)
        for seed in range(3):
            begun = time.perf_counter()
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            model = Heatmap().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            best, best_step = float("inf"), None
            checkpoint = checkpoints/f"{arm}_seed{seed}.pt"
            loss_accumulator = []
            for step in range(1, STEPS+1):
                if step == LR_DROP:
                    for group in optimizer.param_groups:
                        group["lr"] *= .25
                ids = rng.integers(0, len(images), BATCH)
                rgb = tensor(images[ids], device)
                rgb = augment(rgb) if augmentation == "broad" else (rgb*torch.empty((BATCH, 3, 1, 1), device=device).uniform_(.95, 1.05)).clamp(0, 1)
                target = torch.tensor(uv[ids], dtype=torch.float32, device=device)
                squared = (model.coords[None]-target[:, None]).square().sum(-1)
                label = (-squared/(2*3.**2)).softmax(1)
                logits = model(rgb)
                loss = -(label*logits.log_softmax(1)).sum(1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_accumulator.append(float(loss.detach()))
                if step == 1 or step % EVAL_EVERY == 0:
                    train_pred = predict(model, images, device)
                    val_pred = predict(model, val_rgb, device)
                    tr_error = metric(train_pred, targets)
                    val_error = metric(val_pred, val_xy)
                    row = {"arm": arm, "seed": seed, "step": step, "train_clean_mean_mm": tr_error["mean_mm"], "validation_clean_mean_mm": val_error["mean_mm"], "validation_pose_macro_mean_mm": pose_macro_error(val_pred, val_xy, val_groups), "augmented_minibatch_cross_entropy": float(np.mean(loss_accumulator)), "learning_rate": optimizer.param_groups[0]["lr"]}
                    history.append(row)
                    loss_accumulator = []
                    if val_error["mean_mm"] < best:
                        best, best_step = val_error["mean_mm"], step
                        torch.save({"state": model.state_dict(), "arm": arm, "seed": seed, "step": step, "protocol_sha256": sha(OUT/"protocol.json"), "input_manifest_sha256": sha(OUT/"input_manifest.json")}, checkpoint)
                    if step in [1, 380, 760, 1140, 1520]:
                        print(arm, seed, step, "train/val mm", row["train_clean_mean_mm"], row["validation_clean_mean_mm"], flush=True)
            # Retain last weights for optimization diagnosis; deployment uses selected.
            torch.save({"state": model.state_dict(), "arm": arm, "seed": seed, "step": STEPS}, checkpoints/f"{arm}_seed{seed}_last.pt")
            packet = torch.load(checkpoint, map_location=device)
            model.load_state_dict(packet["state"])
            selected_train = metric(predict(model, images, device), targets)
            validation_predictions = {}
            validation_scores = {}
            for condition in CONDITIONS:
                prediction = predict(model, transform(val_rgb, condition), device)
                validation_predictions[condition] = prediction
                validation_scores[condition] = metric(prediction, val_xy)
            np.savez_compressed(OUT/f"{arm}_seed{seed}_validation.npz", pose_groups=val_groups, target_xy_m=val_xy, **validation_predictions)
            run = {"arm": arm, "dataset": dataset, "augmentation": augmentation, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "updates": STEPS, "image_presentations": STEPS*BATCH, "train_count": len(images), "selected_step": best_step, "selected_training_clean": selected_train, "selected_validation": validation_scores, "training_and_evaluation_seconds": time.perf_counter()-begun, "checkpoint_sha256": sha(checkpoint)}
            runs.append(run)
            write(OUT/"training_history.json", history)
            write(OUT/"training_runs.json", runs)
    assert len(runs) == 18
    # Fixed datasets/variants and seed0, chosen before fresh RGB is opened.
    selected = {arm: {"checkpoint": f"results/vision_corrected/checkpoints/{arm}_seed0.pt", "sha256": sha(checkpoints/f"{arm}_seed0.pt")} for arm in ["static1200_mild", "static1200_broad", "corrected4800_mild", "corrected4800_broad"]}
    write(OUT/"selection_frozen.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(), "all18fits_complete": True, "checkpoint_selection": "minimum corrected-clean-validation meanXYerror", "test_not_used": True, "physical_seed": 0, "physical_arms": selected, "runs_sha256": sha(OUT/"training_runs.json"), "protocol_sha256": sha(OUT/"protocol.json")})
    write(OUT/"compute.json", {"seconds_including_input_audit_all18fits_fullmetrics": time.perf_counter()-start, "sum_fit_seconds": sum(r["training_and_evaluation_seconds"] for r in runs), "device": device, "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None, "note": "Includes full clean training/validation forward passes at41checkpoints per fit; context/renderer memory excluded."})
    print("ALL18 SELECTIONS FROZEN; FRESH TEST MAY NOW BE OPENED", flush=True)


def evaluate(args):
    verify_source()
    selection = json.loads((OUT/"selection_frozen.json").read_text())
    assert selection["all18fits_complete"]
    assert selection["runs_sha256"] == sha(OUT/"training_runs.json")
    for rel, digest in json.loads((OUT/"input_manifest.json").read_text())["hashes"].items():
        assert sha(ROOT/rel) == digest
    scenes = np.load(args.scenes)
    files = sorted(args.images.glob("trial_*_postshift.png"))
    ids = np.array([int(f.name.split("_")[1]) for f in files])
    assert len(ids) == len(set(ids)) == 60 and set(ids) == set(scenes["trial_ids"])
    assert int(scenes["scene_seed"]) == 2026120412
    lookup = {int(i): k for k, i in enumerate(scenes["trial_ids"])}
    truth = np.stack([(scenes["goals"][lookup[i]]+scenes["shifts"][lookup[i]])[:2] for i in ids])
    images = np.stack([np.array(Image.open(f).convert("RGB").resize((160, 120), Image.Resampling.LANCZOS)) for f in files])
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions = {}
    for dataset, augmentation in ARMS:
        arm = dataset+"_"+augmentation
        collected = {c: [] for c in CONDITIONS}
        for seed in range(3):
            path = OUT/"checkpoints"/f"{arm}_seed{seed}.pt"
            packet = torch.load(path, map_location=device)
            model = Heatmap().to(device)
            model.load_state_dict(packet["state"])
            for condition in CONDITIONS:
                collected[condition].append(predict(model, transform(images, condition), device))
        for condition in CONDITIONS:
            predictions[f"{arm}__{condition}"] = np.stack(collected[condition])
    # Same simple non-neural control, fit only on corrected training centroids.
    tr = np.load(DATA/"train.npz")
    color_weights = np.linalg.lstsq(color_features(tr["rgb"]), tr["xy_m"], rcond=None)[0]
    np.savez(OUT/"cyan_corrected4800.npz", weights=color_weights)
    for condition in CONDITIONS:
        predictions[f"cyan_corrected4800__{condition}"] = (color_features(transform(images, condition))@color_weights)[None]
    # Historical checkpoints are supplementary, not part of the matched-budget factorial.
    for variant, location, prefix in [("historical_mild", ROOT/"results/vision", "heatmap"), ("historical_broad", ROOT/"results/appearance", "augmented")]:
        for condition in CONDITIONS:
            pp = []
            for seed in range(3):
                packet = torch.load(location/f"{prefix}_seed{seed}.pt", map_location=device)
                model = Heatmap().to(device); model.load_state_dict(packet["state"])
                pp.append(predict(model, transform(images, condition), device))
            predictions[f"{variant}__{condition}"] = np.stack(pp)
    np.savez_compressed(OUT/"fresh_predictions.npz", trial_ids=ids, target_xy_m=truth, **predictions)
    mapping = {"clean_static_mild": ("static1200_mild", "neutral"), "clean_corrected4800_mild": ("corrected4800_mild", "neutral"), "clean_static_broad": ("static1200_broad", "neutral"), "clean_corrected4800_broad": ("corrected4800_broad", "neutral"), "hue_static_broad": ("static1200_broad", "hue_shift"), "hue_corrected4800_broad": ("corrected4800_broad", "hue_shift")}
    export = {}
    for name, (arm, condition) in mapping.items():
        path = OUT/f"{name}_goals.npz"
        pred = predictions[f"{arm}__{condition}"][0]
        assert pred.shape == (60, 2) and np.isfinite(pred).all()
        np.savez(path, trial_ids=ids, predicted_goal_xy=pred)
        export[name] = {"arm": arm, "condition": condition, "seed": 0, "sha256": sha(path)}
    write(OUT/"fresh_test_manifest.json", {"evaluated_utc": datetime.now(timezone.utc).isoformat(), "selection_frozen_sha256": sha(OUT/"selection_frozen.json"), "scene_seed": int(scenes["scene_seed"]), "scenes_path": str(args.scenes.resolve()), "scenes_sha256": sha(args.scenes), "image_hashes": {str(f.relative_to(ROOT)): sha(f) for f in files}, "exports": export, "note": "All18checkpoints selected before fresh images/targets opened; no clipping or test-driven selection."})
    print("Fresh predictions and six physical goal files exported", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit", "evaluate"])
    parser.add_argument("--images", type=Path, default=ROOT/"results/sim/corrected_test/oracle/smooth_correction")
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    if args.action == "evaluate" and args.scenes is None:
        parser.error("evaluate requires --scenes pointing at the frozen fresh60scene NPZ")
    {"freeze": freeze, "fit": fit, "evaluate": evaluate}[args.action](args)
