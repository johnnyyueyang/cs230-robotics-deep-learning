"""Read-only scientific reanalysis of existing human and robot outputs.

Writes only its own reviewer evidence. Never treats incomplete arms as final.
The human 2x2 is estimator (MLP/line) x observation (0/50 percent).
The robot 2x2 is suffix (smooth/learned) x updated goal (oracle/vision).
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def human_review(root):
    out = root/"results/learning"
    old = np.load(root.parent/"egoverse_milestone/data/processed/motions.npz")
    new = np.load(out/"causal_dataset.npz")
    checks = {k: bool(np.array_equal(old[k], new[k])) for k in ["curves", "distance", "dz", "episode", "split"]}
    protocol = json.loads((out/"frozen_protocol.json").read_text())
    splits = {}
    for fold, (train_labs, validation_lab, test_lab) in protocol["folds"].items():
        masks = [np.isin(new["lab"], train_labs), new["lab"] == validation_lab, new["lab"] == test_lab]
        row = {}
        for name, mask in zip(["train", "validation", "test"], masks):
            row[name] = {"segments": int(mask.sum()), "recordings": len(set(new["episode"][mask])), "labs": sorted(set(new["lab"][mask])), "operators": len(set(new["operator"][mask]))}
        row["recording_disjoint"] = not any(set(new["episode"][masks[i]]) & set(new["episode"][masks[j]]) for i in range(3) for j in range(i+1, 3))
        row["operator_disjoint"] = not any(set(new["operator"][masks[i]]) & set(new["operator"][masks[j]]) for i in range(3) for j in range(i+1, 3))
        splits[fold] = row
    records = list(csv.DictReader((out/"wang/recording_errors.csv").open()))
    ids = sorted({r["recording"] for r in records})
    values = {}
    for method in ["prefix_mlp", "connected_line"]:
        for fraction in [0., .5]:
            chosen = [r for r in records if r["method"] == method and abs(float(r["prefix_fraction"])-fraction) < 1e-6]
            values[f"{method}@{fraction:g}"] = np.array([np.mean([float(r["mse_m2"]) for r in chosen if r["recording"] == eid]) for eid in ids])
    draws = np.random.default_rng(20261206).integers(0, len(ids), (10000, len(ids)))
    statistic = {k: np.sqrt(v.mean())*100 for k, v in values.items()}
    bootstrap = {k: np.sqrt(v[draws].mean(1))*100 for k, v in values.items()}
    interactions = {}
    contrasts = {
        "mlp_prefix_benefit": {"prefix_mlp@0.5": 1, "prefix_mlp@0": -1},
        "line_prefix_benefit": {"connected_line@0.5": 1, "connected_line@0": -1},
        "prefix_by_estimator_interaction": {"prefix_mlp@0.5": 1, "prefix_mlp@0": -1, "connected_line@0.5": -1, "connected_line@0": 1},
    }
    for label, terms in contrasts.items():
        delta = sum(coef*statistic[key] for key, coef in terms.items())
        boots = sum(coef*bootstrap[key] for key, coef in terms.items())
        interactions[label] = {"difference_cm": float(delta), "paired_recording_ci_cm": np.percentile(boots, [2.5, 97.5]).tolist()}
    return {"identical_old_new_target_arrays": checks, "same_primary_training_segments": int((new["split"] == "train").sum()), "splits": splits,
            "two_by_two_rmse_cm": {k: float(v) for k, v in statistic.items()}, "two_by_two_contrasts": interactions,
            "bootstrap_unit": "15 Wang recordings, conditional on its single operator/lab; seed MSE averaged within recording; 10000 draws, seed20261206",
            "causal_scope": "MLP/line comparisons share future phases51-99 and supplied goal. Observing a prefix improves the simple line too. Milestone-to-final comparison also changes architecture and optimization; it uses the same training recordings, not new training data.",
            "generalization_limits": "Five operators across four labs; repeated lab rotations are not independent new datasets. Previously evaluated Wang recordings and preprocessing-calibration exposure prevent a fresh blinded-population claim.",
            "input_sha256": {"recording_errors": sha(out/"wang/recording_errors.csv"), "causal_data": sha(out/"causal_dataset.npz")}}


def summary(rows):
    error = np.array([r["destination_error_m"]*1000 for r in rows])
    return {"n": len(rows), "success": sum(r["success"] for r in rows), "inside_bin": sum(r["inside_bin"] for r in rows),
            "lift_success": sum(r["lift_success"] for r in rows), "mean_error_mm_all_trials": float(error.mean()),
            "median_error_mm_all_trials": float(np.median(error)), "p90_error_mm_all_trials": float(np.percentile(error, 90)),
            "ik_failed_queries_sum": sum(r["ik_failed_queries"] for r in rows), "mean_final_speed_m_s": float(np.mean([r["final_speed_m_s"] for r in rows])),
            "failure_ids": [r["trial_id"] for r in rows if not r["success"]],
            "failed_trials_with_zero_finger_contacts_at_close": [r["trial_id"] for r in rows if not r["success"] and r["grasp_contact_sides_at_close"] == 0]}


def robot_review(root):
    folder = root/"results/sim/test"
    expected = np.load(root/"results/sim/inputs/test.npz")
    expected_ids = set(expected["trial_ids"].tolist())
    methods = {}
    data = {}
    failures = []
    hashes = {}
    directories = {p.name: p for p in sorted(folder.iterdir()) if p.is_dir()}
    for label in ["appearance_standard", "appearance_augmented"]:
        directory = root/"results/sim"/label/"vision_smooth"
        if directory.is_dir():
            directories[label] = directory
    for method_label, directory in directories.items():
        rows = []
        for path in sorted(directory.glob("trial_*_result.json")):
            try:
                record = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue  # A still-writing result is not a completed trial.
            rows.append(record)
            hashes[str(path.relative_to(root))] = sha(path)
            final = np.asarray(record["final_cube_xyz"])
            goal = np.asarray(record["goal_xyz"])
            inside = bool(np.all(np.abs(final[:2]-goal[:2]) < .065) and .022 < final[2] < .065)
            lift = record["max_cube_height_m"] > .075
            success = inside and lift and record["final_speed_m_s"] < .08
            if inside != record["inside_bin"] or lift != record["lift_success"] or success != record["success"]:
                failures.append(str(path)+": success mismatch")
            if not np.isclose(np.linalg.norm(final[:2]-goal[:2]), record["destination_error_m"], atol=1e-9, rtol=0):
                failures.append(str(path)+": error mismatch")
        ids = [int(r["trial_id"]) for r in rows]
        complete = len(ids) == len(set(ids)) == 60 and set(ids) == expected_ids
        methods[method_label] = {"completed_results": len(rows), "complete_60_scene_arm": complete,
                                 "canonical_group": "hue_image_shift" if method_label.startswith("appearance_") else "core_test"}
        if complete:
            rows = sorted(rows, key=lambda r: r["trial_id"])
            data[method_label] = rows
            methods[method_label]["all_trials"] = summary(rows)
            shifts = sorted({int(round(np.linalg.norm(r["shift_xyz"])*100)) for r in rows})
            methods[method_label]["per_shift_cm"] = {str(s): summary([r for r in rows if int(round(np.linalg.norm(r["shift_xyz"])*100)) == s]) for s in shifts}
    cells = {"oracle_smooth": "smooth_correction", "oracle_learned_suffix": "prefix_replan", "vision_smooth": "vision_smooth", "vision_learned_suffix": "vision_prefix"}
    two = {"cells": cells, "complete": all(m in data for m in cells.values()), "missing_complete_arms": [m for m in cells.values() if m not in data]}
    if two["complete"]:
        draws = np.random.default_rng(20261207).integers(0, 60, (10000, 60))
        error = {k: np.array([r["destination_error_m"]*1000 for r in data[m]]) for k, m in cells.items()}
        success = {k: np.array([r["success"] for r in data[m]], dtype=float) for k, m in cells.items()}
        contrasts = {"vision_effect_smooth": {"vision_smooth": 1, "oracle_smooth": -1},
                     "vision_effect_learned": {"vision_learned_suffix": 1, "oracle_learned_suffix": -1},
                     "learned_minus_smooth_oracle": {"oracle_learned_suffix": 1, "oracle_smooth": -1},
                     "learned_minus_smooth_vision": {"vision_learned_suffix": 1, "vision_smooth": -1},
                     "interaction": {"vision_learned_suffix": 1, "oracle_learned_suffix": -1, "vision_smooth": -1, "oracle_smooth": 1}}
        two["contrasts"] = {}
        for label, terms in contrasts.items():
            d = sum(c*error[k] for k, c in terms.items())
            s = sum(c*success[k] for k, c in terms.items())
            two["contrasts"][label] = {"mean_error_difference_mm": float(d.mean()), "paired_scene_ci_mm": np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(), "success_count_difference": int(s.sum()), "success_rate_difference_ci": np.percentile(s[draws].mean(1), [2.5, 97.5]).tolist()}
        two["bootstrap"] = "60 scenes, paired10000 draws seed20261207; one neural execution seed, not three"
    prefix_checks = {}
    reference = "smooth_correction"
    if reference in data:
        for method in data:
            if method == "nominal_reference":
                continue
            max_target, max_observed = 0., 0.
            for i in sorted(expected_ids):
                a = np.load(directories[reference]/f"trial_{i:03d}_transport.npz")
                b = np.load(directories[method]/f"trial_{i:03d}_transport.npz")
                max_target = max(max_target, float(np.abs(a["targets"][:480]-b["targets"][:480]).max()))
                max_observed = max(max_observed, float(np.abs(a["observed_xyz"]-b["observed_xyz"]).max()))
            prefix_checks[method] = {"max_pre_event_target_difference_m": max_target, "max_causal_observation_difference_m": max_observed}
    return {"snapshot_utc": datetime.now(timezone.utc).isoformat(), "method_completion_and_stats": methods,
            "completed_trial_records_total_including_partial_arms": sum(m["completed_results"] for m in methods.values()),
            "trials_in_complete_arms": sum(60 for m in methods.values() if m["complete_60_scene_arm"]),
            "complete_trial_totals_by_group": {g: sum(60 for m in methods.values() if m["complete_60_scene_arm"] and m["canonical_group"] == g) for g in ["core_test", "hue_image_shift"]},
            "recomputed_success_and_errors_failures": failures, "two_by_two": two, "common_prefix_checks_vs_smooth": prefix_checks,
            "scope": "Every cell shares a frozen human-trained initial path and engineered grasp/IK. Smooth vs learned suffix tests the update method, not whether any human training is necessary. Nominal no-shift reference is separate. All-trial error retains failures. Partial-arm performance is intentionally omitted.",
            "input_result_hashes": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root/"results/verification/scientific_review.json"
    review = {"human": human_review(root), "robot": robot_review(root), "review_source_sha256": sha(__file__), "reviewed_report_sha256": sha(root/"report/main.tex")}
    diagnostic = root/"results/vision_pose_diagnostic/render_diagnostic.json"
    if diagnostic.exists():
        review["paired_renderer_diagnostic"] = {"artifact_sha256": sha(diagnostic), "evidence": json.loads(diagnostic.read_text()),
            "reviewer_limit": "Two physics steps increase visible articulation variation and worsen frozen CNN accuracy on matched XY schedules, supporting a context-gap mechanism. Realized joints differ from requested joints by up to0.458rad; this is not exact pose reconstruction or a repaired training dataset."}
    review["reviewer_findings"] = [
        {"priority": "clarify", "finding": "State explicitly that milestone and final motion models train on the same1039segments/49recordings. Their comparison changes inputs, architecture, and optimizer budget. The within-model prefix ablation more cleanly isolates information availability."},
        {"priority": "scope", "finding": "The primary15-recording CI is conditional on one Wang operator/lab. Lab/operator identities are largely confounded, and four rotations of the same five operators are not four independent replication populations."},
        {"priority": "scope", "finding": "The robot2x2 shares the human-trained initial path in every cell. Smooth-vs-learned suffix does not estimate the value of all human training. Grasp, release, IK, known phase, and supplied initial goals remain engineered/oracle."},
        {"priority": "precision", "finding": "Motion model-family selection uses mean validation MSE across seeds; the selected seed is fixed0. Avoid describing selection as best test seed or arithmetic mean RMSE."},
        {"priority": "scope", "finding": "Novel-hue physical execution is a separate60-scene paired test of sensor-image transforms. Count it separately from600planned core trials,56development trials, old milestone600rollouts, and video repeats. Include only actually completed groups."},
        {"priority": "scope", "finding": "Renderer diagnosis is post-hoc supporting evidence. Keep the frozen calibration/test results, reveal static-arm calibration defect, and distinguish heldout pose/context mismatch from a general failure of augmentation."},
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(review, indent=2))
    print(json.dumps({"human_2x2": review["human"]["two_by_two_rmse_cm"], "human_contrasts": review["human"]["two_by_two_contrasts"], "robot_arms": review["robot"]["method_completion_and_stats"], "robot_2x2": review["robot"]["two_by_two"], "metric_failures": review["robot"]["recomputed_success_and_errors_failures"]}, indent=2))


if __name__ == "__main__":
    main()
