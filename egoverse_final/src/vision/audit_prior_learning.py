"""Quantify existing fit curves and record a primary-source CS230 scope comparison."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
out = ROOT/"results/verification"
out.mkdir(parents=True, exist_ok=True)
history = list(csv.DictReader((ROOT/"results/learning/wang/training_history.csv").open()))
motion = []
for method in ["prefix_mlp", "prefix_gru"]:
    for seed in range(3):
        rows = [r for r in history if r["method"] == method and int(r["seed"]) == seed]
        best = min(rows, key=lambda r: float(r["validation_macro_future_rmse_m"]))
        final = max(rows, key=lambda r: int(r["step"]))
        record = {"method": method, "seed": seed, "selected_step": int(best["step"]), "last_step": int(final["step"])}
        for label, row in [("selected", best), ("last", final)]:
            record[label+"_training_cm"] = float(row["train_macro_future_rmse_m"])*100
            record[label+"_validation_cm"] = float(row["validation_macro_future_rmse_m"])*100
        record["validation_increase_after_selected_pct"] = 100*(record["last_validation_cm"]/record["selected_validation_cm"]-1)
        record["training_decrease_after_selected_pct"] = 100*(1-record["last_training_cm"]/record["selected_training_cm"])
        motion.append(record)
vision = {}
for seed in range(3):
    row = json.loads((ROOT/f"results/vision/heatmap_validation_seed{seed}.json").read_text())
    vision[f"original_standard_seed{seed}"] = {"selected_epoch": row["epoch"], "train_mean_mm": row["training"]["mean_mm"], "validation_mean_mm": row["validation"]["mean_mm"]}
for row in json.loads((ROOT/"results/appearance/training_runs.json").read_text()):
    vision[f"original_broad_seed{row['seed']}"] = {"selected_epoch": row["selected_epoch"], "train_mean_mm": row["clean_training"]["mean_mm"], "validation_mean_mm": row["clean_validation"]["mean_mm"]}
direct = json.loads((ROOT/"results/vision/validation.json").read_text())["validation"]
scope = [
    {"title": "GPU-Accelerated Deep Reinforcement Learning Simulation for Vision-Based Robotic Manipulation", "authors": "Kihiro Bando, Victor Zhang, Kingway Liang", "course_term": "Winter2019", "url": "https://cs230.stanford.edu/projects_winter_2019/reports/15811656.pdf", "primary_evidence": "Pages1-5 visually inspected. Single GTX1080; PPO reaching with and without RGBD; scaling study with16,64,256,1024 agents. Vision learning curve spans about11hours. Separate PyBullet grasping study reports78% after randomizing objects and addressing excessive optimization relative to collected episodes.", "comparison": "This is more extensive policy learning and GPU simulator scaling than our scripted grasp plus learned transport. Our course-scale contribution is instead paired control/perception ablations, data-pipeline diagnosis, and grouped human-motion forecasting. Their success percentage is not a comparable benchmark."},
    {"title": "Human Trajectory Prediction in Socially Interacting Crowds", "authors": "Haruki Nishimura and Bilan Yang", "course_term": "Fall2018", "url": "https://cs230.stanford.edu/projects_fall_2018/reports/12450132.pdf", "primary_evidence": "Pages1-5 visually inspected. Uses37 crowd-scene trajectory files, no camera images for fitting. Eight settings vary input/output horizons5/5 versus8/12, individual versus multi-person representation, and mixing versus scene-held-out splits. Reports training/error curves and failure cases. Formal comparison with external methods remained unfinished due implementation/preprocessing difficulties.", "comparison": "Our coordinate-based motion model is an appropriate narrow course project type. We add simple equal-information baselines and paired recording uncertainty, but our1039trainingsegments and five source operators provide limited effective diversity; expanded image counts do not increase human-operator coverage."},
    {"title": "Learning Distributions of Dynamics to Improve Sim-to-Real Transfer", "authors": "Gabrael T. Levine", "course_term": "Fall2021", "url": "https://cs230.stanford.edu/projects_fall_2021/reports/103176472.pdf", "primary_evidence": "Official PDF text pages1-5 inspected. Synthetic actuator data cover32 actuators for10000timesteps each, informed by a small real sample. A latent dynamics network is inserted into a PyBullet/ARS locomotion pipeline and deployed on a real Pupper. Simulation fidelity is poor while real behavior improves qualitatively; domain mismatch and limited real data remain limitations.", "comparison": "Our simulator-only contact experiments cannot claim this real-hardware transfer scope. The report demonstrates that mixed outcomes and a bounded data/model hypothesis can form a substantive course project when failures and limitations are analyzed honestly."}
]
result = {
    "official_index": "https://cs230.stanford.edu/past-projects/",
    "source_selection": "Three relevant official-hosted reports, descriptive comparison rather than a representative sample or grading rubric.",
    "project_comparisons": scope,
    "scope_assessment": "The current project has substantive applied-CS230 scope: real human-motion preprocessing/audits, two neural forecast models and simple baselines, grouped laboratory/operator splits, visual model training, controlled data-size/appearance interventions, and actual contact-physics evaluation. It does not establish state-of-the-art robotics, algorithmic novelty, multi-task learning, or real-hardware transfer. More images and rollouts do not remove the one-task/five-human-operator limits. No grade can be inferred from these example projects.",
    "human_curves": motion,
    "human_curve_interpretation": "For all six primary neural runs, full training error falls while held-lab validation error rises after its selected minimum. This is evidence of late overfitting in this fixed split. Validation-selected early checkpoints already address it. Longer training is not justified as a remedy for these motion models. Lab/operator distribution differences prevent interpreting the gap as pure IID variance.",
    "original_vision_selected_errors": vision,
    "vision_curve_interpretation": "Original standard and broad CNNs have small, similar clean training/validation errors within the static-arm collection. Their deployment gaps do not by themselves diagnose ordinary training-set overfitting or insufficient capacity. The visually static calibration defect and paired articulation intervention motivate correcting data coverage, followed by a fresh test.",
    "direct_coordinate_model_failed_seed": {"seed": 1, "train_mean_mm": direct["cnn_1"]["training"]["mean_mm"], "validation_mean_mm": direct["cnn_1"]["mean_mm"], "interpretation": "Both errors are high while other seeds train better: optimization failure/underfitting of this run, not classic low-training/high-validation overfit. Retain rather than discard the seed."},
    "corrected_experiment_status": "Protocol frozen before new data completed:3dataarms x2augmentationconditions x3seeds, matched1520updates, full comparable clean train/validation curves, fresh60scenes unopened until selection freezes. See results/vision_corrected for actual completion and results; no outcome presumed here."
}
(out/"scope_and_learning_audit.json").write_text(json.dumps(result, indent=2))
print(json.dumps({"motion_curve_summary": motion, "scope_assessment": result["scope_assessment"]}, indent=2))
