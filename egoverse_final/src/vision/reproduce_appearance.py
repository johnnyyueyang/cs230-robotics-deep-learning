"""Run the frozen appearance implementation in a separate result directory.

Examples:
  python src/vision/reproduce_appearance.py freeze --output results/appearance_reproduced
  python src/vision/reproduce_appearance.py fit --output results/appearance_reproduced
  python src/vision/reproduce_appearance.py freeze-physics --output results/appearance_reproduced
  python src/vision/reproduce_appearance.py evaluate --output results/appearance_reproduced
  python src/vision/reproduce_appearance.py verify --output results/appearance_reproduced
  python src/vision/reproduce_appearance.py export --output results/appearance_reproduced

Uses the packaged corrected data, standard checkpoints, and 60 physical images.
The adapter changes only the output directory, preserving the frozen study code.
"""
import argparse
from pathlib import Path
import appearance_study as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "fit", "freeze-physics", "evaluate", "verify", "export"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=study.ROOT/"results/sim/test/smooth_correction")
    args = parser.parse_args()
    output = args.output.resolve()
    assert output != study.OUT.resolve(), "Use a separate reproduction directory to preserve the delivered evidence"
    study.OUT = output
    if args.action in ["freeze", "fit", "evaluate"]:
        getattr(study, args.action)(args)
    elif args.action == "verify":
        import verify_appearance
        verify_appearance.OUT = output
        verify_appearance.main()
    else:
        import export_appearance_goals
        export_appearance_goals.OUT = output
        getattr(export_appearance_goals, "freeze" if args.action == "freeze-physics" else "export")()


if __name__ == "__main__":
    main()
