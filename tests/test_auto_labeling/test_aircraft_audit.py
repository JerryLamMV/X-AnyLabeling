"""Unit tests for append-only aircraft audit writer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anylabeling.services.auto_labeling.aircraft.audit import AuditWriter


def test_audit_writer_refuses_non_empty_directory(tmp_path):
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    (run_dir / "existing.txt").write_text("occupied", encoding="utf-8")

    with pytest.raises(FileExistsError):
        AuditWriter.create(run_dir, {"run_id": "run_001"})


def test_audit_writer_appends_jsonl_without_rewriting_history(tmp_path):
    run_dir = tmp_path / "run_002"
    writer = AuditWriter.create(run_dir, {"run_id": "run_002", "mode": "calibration"})

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "run_002"

    writer.append("proposals", {"image_sha256": "abc", "source": "r7", "count": 1})
    writer.append("proposals", {"image_sha256": "abc", "source": "r4", "count": 2})
    writer.append(
        "decisions",
        {
            "image_sha256": "abc",
            "image_route": "review_required",
            "source_shapes_hash": "deadbeef",
            "emitted_shapes": [
                {
                    "label": "FixedWing",
                    "proposal_id": "p1",
                    "points": [[1, 2], [11, 2], [11, 12], [1, 12]],
                }
            ],
        },
    )

    prop_lines = (run_dir / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(prop_lines) == 2
    assert json.loads(prop_lines[0])["source"] == "r7"
    assert json.loads(prop_lines[1])["source"] == "r4"

    dec_lines = (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(dec_lines) == 1
    dec = json.loads(dec_lines[0])
    assert dec["emitted_shapes"][0]["proposal_id"] == "p1"
    assert dec["source_shapes_hash"] == "deadbeef"


def test_audit_writer_rejects_unknown_event_and_base64_images(tmp_path):
    run_dir = tmp_path / "run_003"
    writer = AuditWriter.create(run_dir, {"run_id": "run_003"})

    with pytest.raises(ValueError):
        writer.append("arbitrary_file", {"k": "v"})

    with pytest.raises(ValueError, match="data:image"):
        writer.append(
            "verifications",
            {"nested": [{"payload": "data:image/png;base64,iVBORw0KGgo="}]},
        )

    with pytest.raises(ValueError, match="data:image"):
        AuditWriter.create(
            tmp_path / "run_bad_cfg",
            {"bad": "prefix data:image/jpeg;base64,AAAA"},
        )
