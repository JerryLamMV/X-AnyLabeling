"""Summarize external A/B operator timing CSV records for aircraft auto-labeling."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

VALID_MODES: tuple[str, str, str] = ("manual", "r7_only", "cascade")
REQUIRED_COLUMNS: tuple[str, ...] = (
    "mode",
    "batch_id",
    "image_count",
    "operator_elapsed_seconds",
    "interruption_seconds",
)


@dataclasses.dataclass(frozen=True)
class TimingRecord:
    """One timed annotation batch entry."""

    mode: str
    batch_id: str
    image_count: int
    operator_elapsed_seconds: float
    interruption_seconds: float
    edits_count: int = 0

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Invalid timing mode {self.mode!r}; expected one of {VALID_MODES}"
            )
        if not isinstance(self.batch_id, str) or not self.batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        if int(self.image_count) <= 0:
            raise ValueError(f"image_count must be positive, got {self.image_count}")
        if (
            not math.isfinite(self.operator_elapsed_seconds)
            or self.operator_elapsed_seconds < 0.0
        ):
            raise ValueError(
                f"operator_elapsed_seconds must be non-negative finite, got {self.operator_elapsed_seconds}"
            )
        if (
            not math.isfinite(self.interruption_seconds)
            or self.interruption_seconds < 0.0
        ):
            raise ValueError(
                f"interruption_seconds must be non-negative finite, got {self.interruption_seconds}"
            )
        if self.interruption_seconds >= self.operator_elapsed_seconds:
            raise ValueError(
                "interruption_seconds must be strictly less than operator_elapsed_seconds"
            )
        if int(self.edits_count) < 0:
            raise ValueError(f"edits_count must be non-negative, got {self.edits_count}")

    @property
    def effective_seconds(self) -> float:
        return self.operator_elapsed_seconds - self.interruption_seconds


@dataclasses.dataclass(frozen=True)
class TimingSummary:
    """Aggregated operator timing metrics for one workflow mode."""

    mode: str
    total_images: int
    effective_seconds: float
    seconds_per_image: float
    total_edits: int
    speedup_vs_manual: float | None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class TimingReport:
    """Complete A/B timing comparison report."""

    by_mode: dict[str, TimingSummary]
    records_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "records_count": self.records_count,
            "by_mode": {k: v.to_dict() for k, v in self.by_mode.items()},
        }


def load_timing_csv(csv_path: Path) -> list[TimingRecord]:
    """Read and strictly validate a controlled A/B timing CSV file."""
    csv_path = Path(csv_path)
    records: list[TimingRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty timing CSV: {csv_path}")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required CSV columns: {missing}")
        for row in reader:
            edits_raw = (row.get("edits_count") or "").strip()
            records.append(
                TimingRecord(
                    mode=(row["mode"] or "").strip(),
                    batch_id=(row["batch_id"] or "").strip(),
                    image_count=int(row["image_count"]),
                    operator_elapsed_seconds=float(row["operator_elapsed_seconds"]),
                    interruption_seconds=float(row["interruption_seconds"]),
                    edits_count=int(edits_raw) if edits_raw else 0,
                )
            )
    return records


def summarize_timing(records: Sequence[TimingRecord]) -> TimingReport:
    """Aggregate effective seconds/image, edits, and speedup against manual baseline."""
    grouped: dict[str, list[TimingRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.mode].append(rec)

    raw_spi: dict[str, float] = {}
    for mode, items in grouped.items():
        tot_img = sum(r.image_count for r in items)
        eff_sec = sum(r.effective_seconds for r in items)
        raw_spi[mode] = eff_sec / tot_img

    manual_spi = raw_spi.get("manual")
    by_mode: dict[str, TimingSummary] = {}
    for mode, items in sorted(grouped.items()):
        tot_img = sum(r.image_count for r in items)
        eff_sec = sum(r.effective_seconds for r in items)
        spi = eff_sec / tot_img
        edits = sum(r.edits_count for r in items)
        speedup = (manual_spi / spi) if (manual_spi is not None and spi > 0.0) else None
        by_mode[mode] = TimingSummary(
            mode=mode,
            total_images=tot_img,
            effective_seconds=eff_sec,
            seconds_per_image=spi,
            total_edits=edits,
            speedup_vs_manual=speedup,
        )
    return TimingReport(by_mode=by_mode, records_count=len(records))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize A/B operator timing CSV.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    records = load_timing_csv(args.csv)
    report = summarize_timing(records)
    text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
