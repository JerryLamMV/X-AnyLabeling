"""CLI entrypoint for offline aircraft run evaluation and stratified split generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from anylabeling.services.auto_labeling.aircraft.evaluation import evaluate_run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate an aircraft_cascade run against human-checked labels."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-split", action="store_true")
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)

    report = evaluate_run(
        args.run_dir,
        args.label_root,
        args.output,
        write_split=args.write_split,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
