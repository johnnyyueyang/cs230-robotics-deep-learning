"""Comparable learning curves and paired scene analysis for corrected vision."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/vision_corrected"
DATASETS = ["static1200", "corrected1200", "corrected4800"]
AUGMENTATIONS = ["mild", "broad"]
CONDITIONS = ["neutral", "warm_dim", "hue_shift", "desaturated"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def describe(values):
    a = np.asarray(values)
    return {"mean": float(a.mean()), "sample_sd": float(a.std(ddof=1)) if len(a) > 1 else 0., "range": [float(a.min()), float(a.max())], "per_seed": a.tolist()}


def training_summary(history, runs, budget):
    output = {}
    for data in DATASETS:
        for augmentation in AUGMENTATIONS:
            arm = data+"_"+augmentation
            selected = [r for r in runs if r["arm"] == arm]
            if len(selected) != 3:
                continue
            row = {"n_training_images": selected[0]["train_count"], "selected_steps": [r["selected_step"] for r in selected],
                   "selected_train_clean_mm": describe([r["selected_training_clean"]["mean_mm"] for r in selected]),
                   "selected_validation_clean_mm": describe([r["selected_validation"]["neutral"]["mean_mm"] for r in selected]),
                   "full_fit_seconds": sum(r["training_and_evaluation_seconds"] for r in selected)}
            row["validation_stress_mm"] = {c: describe([r["selected_validation"][c]["mean_mm"] for r in selected]) for c in CONDITIONS}
            curves = [r for r in history if r["arm"] == arm]
            last = [next(r for r in curves if r["seed"] == seed and r["step"] == budget) for seed in range(3)]
            three_quarters = [next(r for r in curves if r["seed"] == seed and r["step"] == budget*3//4) for seed in range(3)]
            row["last_train_clean_mm"] = describe([r["train_clean_mean_mm"] for r in last])
            row["last_validation_clean_mm"] = describe([r["validation_clean_mean_mm"] for r in last])
            row["validation_change_last_quarter_percent"] = [100*(last[i]["validation_clean_mean_mm"]/three_quarters[i]["validation_clean_mean_mm"]-1) for i in range(3)]
            row["validation_change_selected_to_last_percent"] = [100*(last[i]["validation_clean_mean_mm"]/selected[i]["selected_validation"]["neutral"]["mean_mm"]-1) for i in range(3)]
            row["uncertainty_note"] = "Ranges/SD are variation over3trainingseeds, not95%confidence intervals. Both train/val use full clean-image mean Euclidean error."
            output[arm] = row
    return output


def test_summary():
    if not (OUT/"fresh_predictions.npz").exists():
        return None
    p = np.load(OUT/"fresh_predictions.npz")
    assert len(p["trial_ids"]) == 60
    errors = {}
    summary = {}
    samples = np.random.default_rng(20261208).integers(0, 60, (10000, 60))
    for key in p.files:
        if key in ["trial_ids", "target_xy_m"]:
            continue
        raw = np.linalg.norm(p[key]-p["target_xy_m"][None], axis=-1)*1000
        assert np.isfinite(raw).all() and raw.shape[1] == 60
        errors[key] = raw.mean(0)
        summary[key] = {"mean_mm": float(raw.mean()), "median_seed_averaged_scene_mm": float(np.median(raw.mean(0))), "p90_seed_averaged_scene_mm": float(np.percentile(raw.mean(0), 90)), "seed_mean_errors_mm": describe(raw.mean(1)), "scene_bootstrap95_mm": np.percentile(raw.mean(0)[samples].mean(1), [2.5, 97.5]).tolist()}
    contrasts = {}
    for condition in CONDITIONS:
        pairs = {}
        for augmentation in AUGMENTATIONS:
            pairs[f"coverage_correction_{augmentation}"] = {f"corrected1200_{augmentation}__{condition}": 1, f"static1200_{augmentation}__{condition}": -1}
            pairs[f"size_increase_{augmentation}"] = {f"corrected4800_{augmentation}__{condition}": 1, f"corrected1200_{augmentation}__{condition}": -1}
            pairs[f"full_correction_{augmentation}"] = {f"corrected4800_{augmentation}__{condition}": 1, f"static1200_{augmentation}__{condition}": -1}
            pairs[f"historical_to_corrected_{augmentation}"] = {f"corrected4800_{augmentation}__{condition}": 1, f"historical_{augmentation}__{condition}": -1}
        pairs["coverage_by_augmentation_interaction"] = {f"corrected1200_broad__{condition}": 1, f"static1200_broad__{condition}": -1, f"corrected1200_mild__{condition}": -1, f"static1200_mild__{condition}": 1}
        pairs["size_by_augmentation_interaction"] = {f"corrected4800_broad__{condition}": 1, f"corrected1200_broad__{condition}": -1, f"corrected4800_mild__{condition}": -1, f"corrected1200_mild__{condition}": 1}
        contrasts[condition] = {}
        for name, terms in pairs.items():
            delta = sum(c*errors[k] for k, c in terms.items())
            contrasts[condition][name] = {"mean_difference_mm": float(delta.mean()), "paired_scene95_mm": np.percentile(delta[samples].mean(1), [2.5, 97.5]).tolist()}
    np.savez_compressed(OUT/"fresh_per_scene_errors.npz", trial_ids=p["trial_ids"], **errors)
    return {"all_methods_and_conditions": summary, "paired_contrasts": contrasts, "n_physical_scenes": 60, "bootstrap": "10000pairedscene resamples, seed20261208; average seed errors within scene; no exclusion/clipping", "multiple_comparisons": "Exploratory intervals; no multiplicity correction", "scope": "Fresh fixed-camera scenes after model selection; condition transforms are offline pixels. Historical checks have different validation selection and are supplementary, not part of the matched-budget factorial."}


def plots(history, training, test, budget):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.25))
    for ax, aug, title in zip(axes[:2], AUGMENTATIONS, ["A. Corrected4.8k, mild", "B. Corrected4.8k, broad"]):
        rows = [r for r in history if r["arm"] == "corrected4800_"+aug]
        steps = sorted({r["step"] for r in rows})
        for key, label, color in [("train_clean_mean_mm", "Train", "#287f9b"), ("validation_clean_mean_mm", "Validation", "#c05b37")]:
            values = np.array([[next(r[key] for r in rows if r["step"] == s and r["seed"] == seed) for s in steps] for seed in range(3)])
            ax.plot(steps, values.mean(0), color=color, label=label, lw=1)
            ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=.15)
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer updates")
        ax.set_title(title, fontsize=7.5)
        ax.set_ylabel("Clean XY error (mm)")
        ax.legend(fontsize=6, frameon=False)
    if test:
        for aug, label, color in [("mild", "Mild", "#287f9b"), ("broad", "Broad", "#c05b37")]:
            values = [test["all_methods_and_conditions"][f"{d}_{aug}__neutral"]["mean_mm"] for d in DATASETS]
            intervals = np.array([test["all_methods_and_conditions"][f"{d}_{aug}__neutral"]["scene_bootstrap95_mm"] for d in DATASETS])
            axes[2].errorbar(range(3), values, yerr=[np.array(values)-intervals[:, 0], intervals[:, 1]-np.array(values)], fmt="o-", color=color, label=label, markersize=3, linewidth=1, capsize=2)
        axes[2].set_title("C. Fresh clean scenes", fontsize=7.5)
    else:
        for aug, label, color in [("mild", "Mild", "#287f9b"), ("broad", "Broad", "#c05b37")]:
            values = [training[f"{d}_{aug}"]["selected_validation_clean_mm"]["mean"] for d in DATASETS]
            axes[2].plot(range(3), values, "o-", color=color, label=label, markersize=3, linewidth=1)
        axes[2].set_title("C. Corrected validation", fontsize=7.5)
    axes[2].set_xticks(range(3), ["Static\n1.2k", "Fixed\n1.2k", "Fixed\n4.8k"], fontsize=6.5)
    axes[2].set_ylabel("XY error (mm)")
    axes[2].legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=.6, w_pad=.6)
    fig.savefig(OUT/"corrected_learning.pdf")
    fig.savefig(OUT/"corrected_learning.png", dpi=240)
    plt.close(fig)
    (OUT/"figure_caption.txt").write_text(f"A,B: full clean training and corrected held-pose validation error for corrected4800models, identical mean Euclidean metric; lines average3seeds and shading is their range, not confidence. Logarithmic vertical scales expose early convergence. All data-size arms receive{budget}updates x32images. C: fresh60scene mean clean error with95%paired-scene bootstrap intervals after averaging seed errors within each scene; static1200 and corrected1200 share scheduled scenes/targets, isolating the data-pipeline correction. Corrected4800 changes unique-image count at fixed compute, not epoch count.")
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.7), sharex=True)
    for col, data in enumerate(DATASETS):
        for row, augmentation in enumerate(AUGMENTATIONS):
            ax = axes[row, col]
            selected = [r for r in history if r["arm"] == data+"_"+augmentation]
            steps = sorted({r["step"] for r in selected})
            for key, label, color in [("train_clean_mean_mm", "Train", "#287f9b"), ("validation_clean_mean_mm", "Validation", "#c05b37")]:
                values = np.array([[next(r[key] for r in selected if r["step"] == s and r["seed"] == seed) for s in steps] for seed in range(3)])
                ax.plot(steps, values.mean(0), color=color, label=label, lw=1)
                ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=.15)
            ax.set_yscale("log"); ax.set_title(data+" / "+augmentation)
            ax.set_xlabel("Optimizer updates"); ax.set_ylabel("Mean XY error (mm)"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"all_learning_curves.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    history = json.loads((OUT/"training_history.json").read_text())
    runs = json.loads((OUT/"training_runs.json").read_text())
    assert len(runs) == 18
    budget = json.loads((OUT/"protocol.json").read_text())["training"]["updates"]
    training = training_summary(history, runs, budget)
    test = test_summary()
    result = {"training": training, "fresh_test": test, "source_sha256": sha(__file__), "training_runs_sha256": sha(OUT/"training_runs.json"), "analysis_scope": "Matched budget, common corrected validation, and new heldout scenes; historical artifacts preserved."}
    (OUT/"analysis.json").write_text(json.dumps(result, indent=2))
    plots(history, training, test, budget)
    print(json.dumps({"training": training, "test_present": test is not None}, indent=2))
