"""Validation-only, prespecified longer-budget gate; preserves the primary study.

Root requested this gate before fresh-test access: if at least2/3seeds of either
corrected4800augmentation improve validation>10% over the last quarter AND choose
a checkpoint in the last10%, run all six arms for3040updates in a separate folder.
The long study is a fresh matched-budget refit, not a continuation without Adam state.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import corrected_study as study

PRIMARY = study.OUT
EXTENDED = study.ROOT/"results/vision_corrected_extended"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decision():
    assert not (PRIMARY/"fresh_test_manifest.json").exists(), "Do not use fresh test outcomes to choose training budget"
    rows = json.loads((PRIMARY/"training_history.json").read_text())
    runs = json.loads((PRIMARY/"training_runs.json").read_text())
    assert len(runs) == 18
    detail = {}
    for augmentation in ["mild", "broad"]:
        arm = "corrected4800_"+augmentation
        data = []
        for seed in range(3):
            earlier = next(r for r in rows if r["arm"] == arm and r["seed"] == seed and r["step"] == 1140)
            last = next(r for r in rows if r["arm"] == arm and r["seed"] == seed and r["step"] == 1520)
            run = next(r for r in runs if r["arm"] == arm and r["seed"] == seed)
            improvement = 100*(1-last["validation_clean_mean_mm"]/earlier["validation_clean_mean_mm"])
            hit = improvement > 10 and run["selected_step"] >= .9*1520
            data.append({"seed": seed, "last_quarter_validation_improvement_percent": improvement, "selected_step": run["selected_step"], "triggers": hit})
        detail[augmentation] = {"seeds": data, "trigger_count": sum(r["triggers"] for r in data)}
    result = {"triggered": any(d["trigger_count"] >= 2 for d in detail.values()), "criterion": "atleast2/3seeds in either corrected4800augmentation improvecleanvalidation>10% from1140to1520 andselectedstep>=1368", "details": detail, "decision_utc": datetime.now(timezone.utc).isoformat(), "before_fresh_test_access": True, "primary_runs_sha256": sha(PRIMARY/"training_runs.json"), "driver_sha256": sha(__file__)}
    (PRIMARY/"training_budget_decision.json").write_text(json.dumps(result, indent=2))
    return result


def fit(args):
    result = decision()
    assert result["triggered"], "Longer training is not authorized by the frozen validation criterion"
    assert not (EXTENDED/"protocol.json").exists(), "Do not overwrite a previous extension"
    study.OUT = EXTENDED
    study.STEPS = 3040
    study.freeze(args)
    protocol = json.loads((EXTENDED/"protocol.json").read_text())
    protocol["source_sha256"][Path(__file__).name] = sha(__file__)
    protocol["training"]["evaluation_updates"] = "step1 and every38updates through3040"
    protocol["limits"][0] = "Matched3040update budget gives1200~81.07expectedpasses and4800~20.27; primary1520study retained separately."
    protocol["extension"] = {"reason": result, "primary_protocol_sha256": sha(PRIMARY/"protocol.json"), "fresh_refit_all18": True, "learning_rate": "Same .001 until988 then .00025 through3040; no test-driven schedule change", "physical_mapping": "If used, all static/corrected mild/broad physical checkpoints come from this common3040budget, seed0, with clean-validation selection."}
    (EXTENDED/"protocol.json").write_text(json.dumps(protocol, indent=2))
    study.fit(args)
    selection = json.loads((EXTENDED/"selection_frozen.json").read_text())
    for item in selection["physical_arms"].values():
        item["checkpoint"] = item["checkpoint"].replace("results/vision_corrected/", "results/vision_corrected_extended/")
    selection["extension_driver_sha256"] = sha(__file__)
    (EXTENDED/"selection_frozen.json").write_text(json.dumps(selection, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "fit", "evaluate"])
    parser.add_argument("--images", type=Path, default=study.ROOT/"results/sim/corrected_test/oracle/smooth_correction")
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        print(json.dumps(decision(), indent=2))
    elif args.action == "fit":
        fit(args)
    else:
        assert args.scenes is not None
        study.OUT = EXTENDED
        study.STEPS = 3040
        study.evaluate(args)
