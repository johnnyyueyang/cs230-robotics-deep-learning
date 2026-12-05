"""Post-hoc diagnostics of a fixed model's calibration-to-deployment gap.

No model, dataset, transform, or physical goal is modified or selected here.
Metadata pose strata are diagnostic and do not prove poses rendered correctly.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from learn_heatmap import Heatmap, predict, EYE, VIEW, RIGHT, UP, F
from appearance_study import ROOT, OUT, STANDARD


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def project_xyz(xyz):
    delta = np.asarray(xyz)-EYE
    depth = delta@(-VIEW)
    return np.column_stack([80+F*(delta@RIGHT)/depth, 60-F*(delta@UP)/depth])


def main():
    torch.set_num_threads(3)
    meta = json.loads((ROOT/"data/vision/scenes.json").read_text())
    traces = {}
    trace_root = ROOT.parent/"egoverse_milestone/results/isaac_batch/learned/endpoint_bc_seed0"
    for trial in range(50):
        with (trace_root/f"trial_{trial:03d}_states.csv").open() as stream:
            traces[trial] = [r for r in csv.DictReader(stream) if r["phase"] == "transport policy"]
    test = np.load(OUT/"predictions.npz")
    truth = test["target_xy_m"]
    low, high = truth.min(0), truth.max(0)
    rows = [r for r in meta if r["split"] == "val"]
    phase = np.array([r["pose_row"]/(len(traces[r["pose_trial"]])-1) for r in rows])
    val = np.load(ROOT/"data/vision/val.npz")
    inside = ((val["xy_m"] >= low) & (val["xy_m"] <= high)).all(1)
    mid = (phase >= .4) & (phase <= .6)
    subsets = {"all_validation": np.ones(len(rows), dtype=bool), "in_test_xy_bounds": inside,
               "metadata_mid_carry_40_to_60_percent": mid, "matched_metadata_mid_carry_and_xy": inside & mid}
    for k in range(4):
        subsets[f"metadata_phase_quartile_{k}"] = (phase >= k/4) & (phase < (k+1)/4)
    error = {}
    for method in ["standard", "augmented"]:
        error[method] = []
        for seed in range(3):
            path = STANDARD/f"heatmap_seed{seed}.pt" if method == "standard" else OUT/f"augmented_seed{seed}.pt"
            packet = torch.load(path, map_location="cpu")
            model = Heatmap()
            model.load_state_dict(packet["state"])
            p = predict(model, val["rgb"], "cpu")
            error[method].append(np.linalg.norm(p-val["xy_m"], axis=1)*1000)
        error[method] = np.stack(error[method])
    subset_metrics = {}
    for name, mask in subsets.items():
        subset_metrics[name] = {"n": int(mask.sum())}
        for method in error:
            subset_metrics[name][method+"_per_seed_mean_mm"] = error[method][:, mask].mean(1).tolist() if mask.any() else []
    crop_stats, q_stats = {}, {}
    overlay = Image.new("RGB", (160*3, 140*3), "white")
    for row, split in enumerate(["train", "val"]):
        images = np.load(ROOT/f"data/vision/{split}.npz")["rgb"]
        selected_meta = [r for r in meta if r["split"] == split]
        crop = images[:, 12:55, 60:116].astype(float)
        crop_stats[split] = {"crop_yx": [12, 55, 60, 116], "mean_pixel_std_0_255": float(crop.std(0).mean()), "median_pixel_std_0_255": float(np.median(crop.std(0)))}
        expected = [traces[m["pose_trial"]][m["pose_row"]] for m in selected_meta]
        q = np.array([[float(r[f"q{i}"]) for i in range(7)] for r in expected])
        q_stats[split] = {"joint_range_degrees": np.rad2deg(np.ptp(q, axis=0)).tolist(), "joint_std_degrees": np.rad2deg(q.std(0)).tolist()}
        for column in range(3):
            im = Image.fromarray(images[column]).resize((160, 120))
            draw = ImageDraw.Draw(im)
            src = expected[column]
            uv = project_xyz([[float(src[f"tcp_{a}"]) for a in "xyz"]])[0]
            x, y = uv
            draw.line((x-4, y, x+4, y), fill="red", width=1)
            draw.line((x, y-4, x, y+4), fill="red", width=1)
            overlay.paste(im, (160*column, row*140+20))
            ImageDraw.Draw(overlay).text((160*column+2, row*140+3), f"{split} {column}: source TCP +", fill="black")
    manifest = json.loads((OUT/"test_manifest.json").read_text())
    paths = sorted(manifest["image_paths_and_hashes"])
    for column in range(3):
        im = Image.open(ROOT/paths[column]).convert("RGB").resize((160, 120), Image.Resampling.LANCZOS)
        overlay.paste(im, (160*column, 300))
        ImageDraw.Draw(overlay).text((160*column+2, 283), f"physical test {column}", fill="black")
    overlay.resize((960, 840)).save(OUT/"calibration_pose_diagnostic.png")
    test_error = {m: np.linalg.norm(test[f"neutral__{m}_heatmap"]-truth[None], axis=-1)*1000 for m in ["standard", "augmented"]}
    test_metrics = {m: {"per_seed_mean_mm": v.mean(1).tolist(), "per_seed_median_mm": np.median(v, axis=1).tolist()} for m, v in test_error.items()}
    result = {"diagnostic_only": True, "model_data_transform_and_goals_unchanged": True,
              "subset_definition": "Validation metadata phase in [.4,.6] and XY within axis-aligned min/max of 60 physical test goals; post-hoc diagnostic, not model selection",
              "test_xy_bounds_m": [low.tolist(), high.tolist()], "subset_metrics": subset_metrics,
              "physical_clean_test": test_metrics, "calibration_robot_crop_variation": crop_stats,
              "intended_joint_pose_variation_from_source_traces": q_stats,
              "interpretation": "Calibration images show a nearly fixed upper-arm pose despite substantial intended joint variation in metadata. Overlay red crosses are the projected source-trace TCP, visibly displaced from the calibration arm gripper. This is consistent with articulation pose changes not reaching rendered geometry during render-only calibration; no simulator experiment is performed here to establish the exact API cause. Thus metadata-grouped train/val IDs do not establish rendered robot-pose diversity. Matched metadata phase/XY strata cannot remove this visual-context mismatch. This confounds a causal attribution of the deployment gap to color augmentation alone.",
              "no_retuning": "All fixed appearance models, conditions, and seed0 robot goal files remain unchanged; this diagnoses a limitation of the acquired calibration images.",
              "source_sha256": sha(__file__)}
    (OUT/"calibration_gap_diagnostic.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(OUT/"calibration_gap_per_image.npz", validation_index=np.arange(240), metadata_phase=phase, in_test_xy_bounds=inside, standard_error_mm=error["standard"], augmented_error_mm=error["augmented"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
