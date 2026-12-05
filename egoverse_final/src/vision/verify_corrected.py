"""Independent artifact/selection/paired-statistic checks for corrected vision."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/vision_corrected")
    args = parser.parse_args()
    out = args.output_dir
    protocol = json.loads((out/"protocol.json").read_text())
    inputs = json.loads((out/"input_manifest.json").read_text())
    runs = json.loads((out/"training_runs.json").read_text())
    history = json.loads((out/"training_history.json").read_text())
    selection = json.loads((out/"selection_frozen.json").read_text())
    checks = {}
    checks["frozen_sources_unchanged"] = all(sha(Path(__file__).with_name(name)) == value for name, value in protocol["source_sha256"].items())
    checks["training_data_unchanged"] = all(sha(ROOT/path) == value for path, value in inputs["hashes"].items())
    checks["training_and_validation_pose_groups_disjoint"] = not set(inputs["train_pose_groups"]) & set(inputs["validation_pose_groups"])
    old = np.load(ROOT/"data/vision/train.npz")
    fixed = np.load(ROOT/"data/vision_corrected/train.npz")
    checks["equal_size_targets_matched_exactly"] = np.array_equal(old["xy_m"], fixed["xy_m"][:1200])
    checks["all18_fits_and_fixed_dose"] = len(runs) == 18 and all(r["updates"] == protocol["training"]["updates"] and r["image_presentations"] == protocol["training"]["updates"]*32 and r["parameters"] == 27849 for r in runs)
    selected_checks = []
    expected_steps = [1]+list(range(38, protocol["training"]["updates"]+1, 38))
    for run in runs:
        rows = [r for r in history if r["arm"] == run["arm"] and r["seed"] == run["seed"]]
        cp = out/"checkpoints"/f"{run['arm']}_seed{run['seed']}.pt"
        packet = torch.load(cp, map_location="cpu")
        selected_checks.append([r["step"] for r in rows] == expected_steps and min(rows, key=lambda r: r["validation_clean_mean_mm"])["step"] == run["selected_step"] == packet["step"] and sha(cp) == run["checkpoint_sha256"] and packet["protocol_sha256"] == sha(out/"protocol.json") and packet["input_manifest_sha256"] == sha(out/"input_manifest.json"))
    checks["every_checkpoint_clean_validation_selected_and_hash_matched"] = all(selected_checks)
    checks["selection_manifest_matches_completed_runs"] = selection["runs_sha256"] == sha(out/"training_runs.json") and selection["all18fits_complete"] and selection["physical_seed"] == 0
    # Verify the actual rendered upper-arm distribution, not only pose metadata.
    a = old["rgb"][:, 12:55, 60:116].astype(float)
    b = fixed["rgb"][:1200, 12:55, 60:116].astype(float)
    static_sd, corrected_sd = float(a.std(0).mean()), float(b.std(0).mean())
    checks["rendered_arm_variation_materially_increased"] = corrected_sd > 5 and corrected_sd > 5*static_sd
    test_scope = "Fresh test not yet scored; training audit only."
    if (out/"fresh_test_manifest.json").exists():
        manifest = json.loads((out/"fresh_test_manifest.json").read_text())
        checks["selection_frozen_before_test_scoring"] = selection["frozen_utc"] < manifest["evaluated_utc"]
        checks["fresh_seed_and60_images"] = manifest["scene_seed"] == 2026120412 and len(manifest["image_hashes"]) == 60
        checks["all_test_image_hashes_match"] = all(sha(ROOT/path) == value for path, value in manifest["image_hashes"].items())
        p = np.load(out/"fresh_predictions.npz")
        checks["all_test_predictions_finite_and_paired"] = len(set(p["trial_ids"])) == 60 and all(p[k].shape[1:] == (60, 2) and np.isfinite(p[k]).all() for k in p.files if k not in ["trial_ids", "target_xy_m"])
        exports = []
        for name, meta in manifest["exports"].items():
            path = out/f"{name}_goals.npz"
            packed = np.load(path)
            exports.append(sha(path) == meta["sha256"] and np.array_equal(packed["trial_ids"], p["trial_ids"]) and np.array_equal(packed["predicted_goal_xy"], p[f"{meta['arm']}__{meta['condition']}"][0]))
        checks["six_seed0_goal_exports_exact_no_clipping"] = len(exports) == 6 and all(exports)
        if (out/"analysis.json").exists():
            analysis = json.loads((out/"analysis.json").read_text())["fresh_test"]
            errors = {k: np.linalg.norm(p[k]-p["target_xy_m"][None], axis=-1).mean(0)*1000 for k in p.files if k not in ["trial_ids", "target_xy_m"]}
            checks["all_mean_errors_recomputed"] = all(np.isclose(e.mean(), analysis["all_methods_and_conditions"][k]["mean_mm"], atol=1e-9, rtol=0) for k, e in errors.items())
            draws = np.random.default_rng(20261208).integers(0, 60, (10000, 60))
            pairs = []
            for condition in ["neutral", "warm_dim", "hue_shift", "desaturated"]:
                for aug in ["mild", "broad"]:
                    for name, a_data, b_data in [("coverage_correction", "corrected1200", "static1200"), ("size_increase", "corrected4800", "corrected1200"), ("full_correction", "corrected4800", "static1200")]:
                        delta = errors[f"{a_data}_{aug}__{condition}"]-errors[f"{b_data}_{aug}__{condition}"]
                        recorded = analysis["paired_contrasts"][condition][f"{name}_{aug}"]
                        pairs.append(np.isclose(delta.mean(), recorded["mean_difference_mm"], atol=1e-9, rtol=0) and np.allclose(np.percentile(delta[draws].mean(1), [2.5, 97.5]), recorded["paired_scene95_mm"], atol=1e-9, rtol=0))
            checks["paired_scene_comparisons_recomputed"] = all(pairs)
        test_scope = "Fresh60scene predictions and six unchanged physical-goal exports audited; this is not an audit of subsequent physical outcomes."
    result = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": {k: bool(v) for k, v in checks.items()}, "upper_arm_pixel_sd_0_to255": {"static1200": static_sd, "corrected1200": corrected_sd}, "scope": test_scope, "source_sha256": sha(__file__)}
    (out/"verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    assert all(checks.values())


if __name__ == "__main__":
    main()
