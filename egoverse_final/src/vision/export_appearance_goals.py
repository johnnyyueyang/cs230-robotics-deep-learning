"""Export prespecified seed-0 hue-shift targets for separate physical trials."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/appearance"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    path = OUT/"physics_protocol.json"
    assert not path.exists()
    assert not (OUT/"analysis.json").exists(), "Select physical condition before heldout appearance evaluation"
    data = {"selected_utc": datetime.now(timezone.utc).isoformat(), "condition": "hue_shift", "hue_turns": 1/3,
            "selection": "Requested by root before any heldout appearance prediction; no choice based on test error or robot outcomes",
            "seed": 0, "methods": ["standard_heatmap", "augmented_heatmap"],
            "source_views": "Same 60 physical postshift RGB images, resized160x120 then globally hue-shifted offline",
            "goal_schema": ["trial_ids", "predicted_goal_xy"],
            "physics_scope": "Separate paired robot execution of predicted XY goals; synthetic offline color perturbation, not physical material/lighting/viewpoint changes",
            "appearance_protocol_sha256": sha(OUT/"protocol.json"), "export_source_sha256": sha(__file__)}
    path.write_text(json.dumps(data, indent=2))
    print(path)


def export():
    protocol = json.loads((OUT/"physics_protocol.json").read_text())
    assert protocol["appearance_protocol_sha256"] == sha(OUT/"protocol.json")
    assert protocol["export_source_sha256"] == sha(__file__)
    audit = json.loads((OUT/"verification.json").read_text())
    assert audit["status"] == "PASS"
    pack = np.load(OUT/"predictions.npz")
    ids = pack["scene_ids"]
    assert len(ids) == len(set(ids)) == 60
    outputs = {}
    for variant in ["standard", "augmented"]:
        pred = pack[f"hue_shift__{variant}_heatmap"][0]
        assert pred.shape == (60, 2) and np.isfinite(pred).all()
        path = OUT/f"novel_hue_{variant}_goals.npz"
        np.savez(path, trial_ids=ids, predicted_goal_xy=pred)
        outputs[path.name] = sha(path)
    manifest = {"physics_protocol_sha256": sha(OUT/"physics_protocol.json"), "source_predictions_sha256": sha(OUT/"predictions.npz"),
                "same_transformed_views": True, "seed": 0, "scene_count": 60, "outputs": outputs,
                "exported_utc": datetime.now(timezone.utc).isoformat()}
    (OUT/"robot_goal_export.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "export"])
    args = parser.parse_args()
    {"freeze": freeze, "export": export}[args.action]()
