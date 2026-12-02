"""Unit tests for controlled A/B operator timing CSV parser and summarizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.aircraft.summarize_timing import (
    TimingRecord,
    TimingReport,
    load_timing_csv,
    summarize_timing,
)


def test_summarize_timing_deducts_interruptions_and_computes_speedup(tmp_path):
    csv_path = tmp_path / "ab_timing.csv"
    csv_path.write_text(
        "\n".join(
            [
                "mode,batch_id,image_count,operator_elapsed_seconds,interruption_seconds,edits_count",
                "manual,b01,20,660,60,40",
                "r7_only,b01,20,340,40,18",
                "cascade,b01,20,180,30,6",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_timing_csv(csv_path)
    report: TimingReport = summarize_timing(records)

    assert report.records_count == 3
    assert report.by_mode["manual"].total_images == 20
    assert report.by_mode["manual"].effective_seconds == pytest.approx(600.0)
    assert report.by_mode["manual"].seconds_per_image == pytest.approx(30.0)
    assert report.by_mode["manual"].total_edits == 40
    assert report.by_mode["manual"].speedup_vs_manual == pytest.approx(1.0)

    assert report.by_mode["r7_only"].seconds_per_image == pytest.approx(15.0)
    assert report.by_mode["r7_only"].speedup_vs_manual == pytest.approx(2.0)

    assert report.by_mode["cascade"].seconds_per_image == pytest.approx(7.5)
    assert report.by_mode["cascade"].total_edits == 6
    assert report.by_mode["cascade"].speedup_vs_manual == pytest.approx(4.0)


@pytest.mark.parametrize(
    "bad_row",
    [
        "invalid_mode,b1,10,100,0",
        "manual,b1,0,100,0",
        "manual,b1,-5,100,0",
        "manual,b1,10,-10,0",
        "manual,b1,10,100,-1",
        "manual,b1,10,100,120",
    ],
)
def test_load_timing_csv_rejects_invalid_mode_zero_images_or_negative_durations(
    tmp_path, bad_row
):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "mode,batch_id,image_count,operator_elapsed_seconds,interruption_seconds\n"
        + bad_row
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_timing_csv(csv_path)
