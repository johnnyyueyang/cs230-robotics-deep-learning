"""Run the frozen corrected-data experiment in a separate result directory."""
import argparse
import hashlib
import json
from pathlib import Path
import corrected_study as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit", "evaluate"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=study.ROOT/"results/sim/corrected_test/oracle/smooth_correction")
    parser.add_argument("--scenes", type=Path, default=study.ROOT/"results/sim/inputs_corrected/test.npz")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    assert output != study.OUT.resolve(), "Preserve the delivered result folder"
    study.OUT = output
    getattr(study, args.action)(args)
    if args.action == "freeze":
        protocol = json.loads((output/"protocol.json").read_text())
        protocol["source_sha256"][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        protocol["reproduction"] = "Same frozen experiment with output directory overridden; original artifacts preserved."
        (output/"protocol.json").write_text(json.dumps(protocol, indent=2))
    elif args.action == "fit":
        selection = json.loads((output/"selection_frozen.json").read_text())
        for item in selection["physical_arms"].values():
            item["checkpoint"] = str(output/"checkpoints"/Path(item["checkpoint"]).name)
        (output/"selection_frozen.json").write_text(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
