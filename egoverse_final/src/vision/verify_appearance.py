"""Check the frozen appearance-study inputs, selections, and paired statistics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from appearance_study import ROOT, OUT, CONDITIONS, METHODS, transform, geometry_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol = json.loads((OUT/"protocol.json").read_text())
    complete = json.loads((OUT/"fit_complete.json").read_text())
    history = json.loads((OUT/"training_history.json").read_text())
    manifest = json.loads((OUT/"test_manifest.json").read_text())
    analysis = json.loads((OUT/"analysis.json").read_text())
    checks = {}
    checks["frozen_source"] = sha(Path(__file__).with_name("appearance_study.py")) == protocol["source_sha256"]
    checks["frozen_inputs"] = all(sha(ROOT/p) == h for p, h in protocol["input_hashes"].items())
    checks["same_protocol_everywhere"] = complete["protocol_sha256"] == manifest["protocol_sha256"] == sha(OUT/"protocol.json")
    checks["protocol_before_test_evaluation"] = protocol["frozen_utc"] < manifest["evaluated_utc"]
    checks["all_physical_images_unchanged"] = len(manifest["image_paths_and_hashes"]) == 60 and all(sha(ROOT/p) == h for p, h in manifest["image_paths_and_hashes"].items())
    checks["geometry_artifact_unchanged"] = complete["geometry_control_sha256"] == sha(OUT/"geometry_control.npz")
    checks["three_seeds_same_40epoch_budget"] = len(history) == 120 and all([r["epoch"] for r in history if r["seed"] == seed] == list(range(1, 41)) for seed in range(3))
    checks["finite_training_history"] = all(np.isfinite([r["augmented_training_cross_entropy"], r["clean_validation_mm"]]).all() for r in history)
    checkpoint_evidence = []
    for run in complete["runs"]:
        seed = run["seed"]
        packet = torch.load(OUT/f"augmented_seed{seed}.pt", map_location="cpu")
        chosen = min((r for r in history if r["seed"] == seed), key=lambda r: r["clean_validation_mm"])
        good = (packet["epoch"] == run["selected_epoch"] == chosen["epoch"] and
                packet["protocol_sha256"] == sha(OUT/"protocol.json") and
                run["checkpoint_sha256"] == sha(OUT/f"augmented_seed{seed}.pt"))
        checkpoint_evidence.append({"seed": seed, "selected_epoch": packet["epoch"], "correct_clean_validation_minimum_and_hash": good})
    checks["checkpoints_selected_on_clean_validation_only"] = all(r["correct_clean_validation_minimum_and_hash"] for r in checkpoint_evidence)
    selection = json.loads((OUT/"geometry_selection.json").read_text())
    chosen = min(selection["candidates"], key=lambda r: r["validation"]["mean_mm"])
    checks["geometry_ratio_chosen_on_clean_validation"] = chosen["ratio"] == selection["selected_ratio"]
    predictions = np.load(OUT/"predictions.npz")
    errors = np.load(OUT/"per_scene_errors.npz")
    scenes = np.load(ROOT/"results/sim/inputs/test.npz")
    ids = predictions["scene_ids"]
    checks["all_60_scenes_no_exclusion"] = len(ids) == len(set(ids.tolist())) == 60 and set(ids) == set(scenes["trial_ids"]) and np.array_equal(ids, errors["scene_ids"])
    lookup = {int(i): k for k, i in enumerate(scenes["trial_ids"])}
    truth = np.stack([(scenes["goals"][lookup[i]]+scenes["shifts"][lookup[i]])[:2] for i in ids])
    checks["targets_match_frozen_shifted_goals"] = np.array_equal(truth, predictions["target_xy_m"])
    statistical_checks = []
    for condition in CONDITIONS:
        for method in METHODS:
            key = condition+"__"+method
            pred = predictions[key]
            expected_shape = (3 if method in METHODS[:2] else 1, 60, 2)
            err = np.linalg.norm(pred-truth[None], axis=-1)*1000
            statistical_checks.append(pred.shape == expected_shape and np.isfinite(pred).all() and np.allclose(err.mean(0), errors[key], rtol=0, atol=1e-9) and np.isclose(err.mean(), analysis["metrics"][condition][method]["mean_mm"], rtol=0, atol=1e-9))
    checks["predictions_shapes_errors_and_means_recomputed"] = all(statistical_checks)
    index = np.random.default_rng(20261205).integers(0, 60, (10000, 60))
    paired_checks = []
    for condition in [*CONDITIONS, "transformed_macro"]:
        ev = {m: errors[condition+"__"+m] if condition in CONDITIONS else np.mean([errors[c+"__"+m] for c in CONDITIONS if c != "neutral"], axis=0) for m in METHODS}
        for baseline in ["standard_heatmap", "cyan_quadratic", "saturation_geometry"]:
            delta = ev["augmented_heatmap"]-ev[baseline]
            recorded = analysis["paired_statistics"][condition]["augmented_minus_"+baseline]
            paired_checks.append(np.isclose(delta.mean(), recorded["mean_difference_mm"], rtol=0, atol=1e-9) and np.allclose(np.percentile(delta[index].mean(1), [2.5, 97.5]), recorded["paired_scene_bootstrap_ci_mm"], rtol=0, atol=1e-9))
    checks["paired_scene_bootstrap_recomputed"] = all(paired_checks)
    files = sorted(manifest["image_paths_and_hashes"])
    sample = np.stack([np.array(Image.open(ROOT/p).convert("RGB").resize((160, 120), Image.Resampling.LANCZOS)) for p in files[:3]])
    checks["neutral_transform_byte_identity"] = np.array_equal(sample, transform(sample, "neutral"))
    ratio = float(np.load(OUT/"geometry_control.npz")["ratio"])
    original, _ = geometry_features(sample, ratio)
    hue_changed, _ = geometry_features(transform(sample, "hue_shift"), ratio)
    checks["geometry_hue_invariance_three_first_scenes"] = np.allclose(original, hue_changed, atol=1e-12, rtol=0)
    evidence = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": {k: bool(v) for k, v in checks.items()}, "checkpoint_evidence": checkpoint_evidence, "source_sha256": sha(__file__), "analysis_sha256": sha(OUT/"analysis.json"), "scope": "Independent artifact/statistics audit; not a validation of robustness beyond fixed-view synthetic pixel transforms."}
    (OUT/"verification.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))
    assert all(checks.values())


if __name__ == "__main__":
    main()
