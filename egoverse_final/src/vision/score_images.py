"""Evaluate held-out image predictions and export the prespecified robot input."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
out=ROOT/"results/vision"
scenes=np.load(ROOT/"results/sim/inputs/test.npz")
ids=scenes["trial_ids"]
prediction=json.loads((out/"benchmark_predictions.json").read_text())
assert set(map(int,prediction))==set(ids.tolist())
truth=(scenes["goals"]+scenes["shifts"])[:,:2]
preds={k:np.array([prediction[str(i)][k] for i in ids]) for k in prediction[str(ids[0])]}
preds["original_goal"]=scenes["goals"][:,:2]
errors={key:np.linalg.norm(p-truth,axis=1)*1000 for key,p in preds.items()}
rng=np.random.default_rng(120402)
index=rng.integers(0,len(ids),(10000,len(ids)))
metrics={k:dict(mean_mm=float(v.mean()),median_mm=float(np.median(v)),p90_mm=float(np.percentile(v,90)),paired_difference_from_old_goal_mm=float((v-errors["original_goal"]).mean()),paired_interval_mm=np.percentile((v-errors["original_goal"])[index].mean(1),[2.5,97.5]).tolist()) for k,v in errors.items()}
(out/"heldout.json").write_text(json.dumps(dict(unit="60 new paired physics scenes",methods=metrics),indent=2))
selection=json.loads((out/"deployment_choice.json").read_text())["method"]
np.savez(out/"robot_goals.npz",trial_ids=ids,predicted_goal_xy=preds[selection])
np.savez(out/"color_robot_goals.npz",trial_ids=ids,predicted_goal_xy=preds["color"])
print(json.dumps(metrics,indent=2))
