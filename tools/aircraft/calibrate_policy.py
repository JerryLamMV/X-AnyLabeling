"""CLI tool to fit a candidate policy on calibration split and freeze once on holdout."""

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
from anylabeling.services.auto_labeling.aircraft.policy import (
    fit_policy,
    freeze_policy,
    save_policy,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate and freeze an aircraft domain policy using a frozen split."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--domain-id", type=str, required=True)
    parser.add_argument("--work-out", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, default=None)
    parser.add_argument("--min-precision", type=float, default=0.98)
    parser.add_argument("--min-support", type=int, default=50)
    args = parser.parse_args(argv)

    run_manifest = json.loads(
        (args.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    weight_hashes = dict(run_manifest.get("weight_hashes") or {})
    split_data = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    cal_hashes = set(split_data.get("calibration_hashes") or [])
    hold_hashes = set(split_data.get("holdout_hashes") or [])
    if not cal_hashes.isdisjoint(hold_hashes):
        raise ValueError("Split manifest has overlapping calibration and holdout hashes")

    cal_report = evaluate_run(
        args.run_dir,
        args.label_root,
        args.work_out / "calibration_eval",
        allowed_hashes=cal_hashes,
    )
    hold_report = evaluate_run(
        args.run_dir,
        args.label_root,
        args.work_out / "holdout_eval",
        allowed_hashes=hold_hashes,
    )

    candidate = fit_policy(
        cal_report,
        domain_id=args.domain_id,
        weight_hashes=weight_hashes,
        min_precision=args.min_precision,
        min_support=args.min_support,
    )
    frozen = freeze_policy(candidate, hold_report)
    saved_path = save_policy(frozen, policy_dir=args.policy_dir)
    print(
        json.dumps(
            {
                "policy_path": str(saved_path),
                "released": frozen.released,
                "release_reason": frozen.release_reason,
                "domain_id": frozen.domain_id,
                "holdout_metrics": frozen.holdout_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
