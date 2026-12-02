"""Unit tests for the dual-YOLO aircraft_cascade pseudo-model and contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6.QtGui import QImage
import pytest

from anylabeling.services.auto_labeling.aircraft.contracts import (
    ImageDecision,
    ObjectDecision,
)
from anylabeling.services.auto_labeling.aircraft.detectors import (
    DetectorExecutionError,
)
from anylabeling.services.auto_labeling.aircraft.model import AircraftCascade
from anylabeling.services.auto_labeling.aircraft.proposals import Proposal
from anylabeling.services.auto_labeling.types import AutoLabelingResult


@pytest.fixture(autouse=True)
def _mock_model_get_config(monkeypatch):
    monkeypatch.setattr(
        "anylabeling.services.auto_labeling.model.get_config", lambda: {}
    )


class FakeDetector:
    def __init__(
        self,
        source: str,
        proposals: list[Proposal] | None = None,
        *,
        weight_hash: str = "hash",
        input_size: int = 1280,
        call_log: list[str] | None = None,
        error: Exception | None = None,
        on_predict=None,
    ) -> None:
        self.source = source
        self.weight_hash = weight_hash
        self.input_size = input_size
        self._proposals = list(proposals or [])
        self._call_log = call_log
        self._error = error
        self._on_predict = on_predict
        self.unloaded = False

    def predict(self, image: QImage, filename: str) -> list[Proposal]:
        if self._call_log is not None:
            self._call_log.append(self.source)
        if self._on_predict is not None:
            self._on_predict()
        if self._error is not None:
            raise self._error
        return list(self._proposals)

    def unload(self) -> None:
        self.unloaded = True


def _make_sample_image(path: Path, size: tuple[int, int] = (320, 240)) -> tuple[Path, QImage]:
    Image.new("RGB", size, color=(30, 40, 50)).save(path)
    return path, QImage(size[0], size[1], QImage.Format.Format_RGB888)


def test_auto_labeling_result_preserves_legacy_positional_args():
    res = AutoLabelingResult([], False, "desc", "img.png", ["t"], {"f": True}, [])
    assert res.shapes == []
    assert res.replace is False
    assert res.description == "desc"
    assert res.image_path == "img.png"
    assert res.tags == ["t"]
    assert res.flags == {"f": True}
    assert res.relations == []
    assert res.image_metadata is None


def test_dual_yolo_runs_r7_then_r4_with_replace_false_and_source_scores(tmp_path):
    img_path, qimg = _make_sample_image(tmp_path / "frame.png")
    (tmp_path / "xanylabeling_domain.json").write_text(
        json.dumps({"camera_id": "cam1", "scene_id": "sky", "batch_id": "b1"}),
        encoding="utf-8",
    )
    run_dir = tmp_path / "audit_run"
    call_log: list[str] = []

    r7 = FakeDetector(
        "r7",
        [
            Proposal.from_xyxy(
                "r7_0", "r7", "FixedWing", 0.91, (40, 50, 90, 80), "hash_r7", 1280
            )
        ],
        weight_hash="hash_r7",
        input_size=1280,
        call_log=call_log,
    )
    r4 = FakeDetector(
        "r4",
        [
            Proposal.from_xyxy(
                "r4_0", "r4", "FixedWing", 0.84, (41, 51, 90, 80), "hash_r4", 1920
            )
        ],
        weight_hash="hash_r4",
        input_size=1920,
        call_log=call_log,
    )

    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "aircraft_cascade_test",
            "display_name": "Aircraft Cascade Test",
            "audit_run_dir": str(run_dir),
            "detectors": [
                {"source": "r7", "instance": r7},
                {"source": "r4", "instance": r4},
            ],
        },
        on_message=lambda _msg: None,
    )

    assert cascade.get_required_widgets() == ["button_run"]
    result = cascade.predict_shapes(qimg, str(img_path))

    assert call_log == ["r7", "r4"]
    assert result.replace is False
    assert result.failed is False
    assert result.image_path == str(img_path)
    assert len(result.shapes) == 1

    shape = result.shapes[0]
    assert shape.label == "FixedWing"
    assert shape.shape_type == "rectangle"
    assert len(shape.points) == 4
    assert shape.other_data["proposal_id"] == "r7_0"
    assert shape.other_data["acceptance_tier"] == "review_consensus"
    assert shape.other_data["source_scores"] == {"r7": 0.91, "r4": 0.84}
    assert shape.other_data["detector_relation"] == "agree"
    assert shape.other_data["review_status"] == "pending"

    pipeline_meta = result.image_metadata["pipeline"]
    assert pipeline_meta["image_route"] == "review_required"
    assert pipeline_meta["review_required"] is True
    assert pipeline_meta["domain_id"] == "cam1:sky:320x240"

    decisions = [
        json.loads(line)
        for line in (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(decisions) == 1
    assert len(decisions[0]["emitted_shapes"]) == 1
    assert decisions[0]["emitted_shapes"][0]["proposal_id"] == "r7_0"

    cascade.unload()
    assert r7.unloaded and r4.unloaded


def test_stale_async_result_is_tagged_with_source_path(tmp_path):
    img_path, qimg = _make_sample_image(tmp_path / "old.png")
    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "test",
            "display_name": "Test",
            "detectors": [
                {"source": "r7", "instance": FakeDetector("r7")},
                {"source": "r4", "instance": FakeDetector("r4")},
            ],
        },
        on_message=lambda _m: None,
    )
    result = cascade.predict_shapes(qimg, str(img_path))
    assert result.image_path == str(img_path)
    assert result.replace is False
    assert result.image_metadata["pipeline"]["image_route"] == "review_no_detection"


def test_missing_or_unreadable_filename_returns_review_error(tmp_path):
    _, qimg = _make_sample_image(tmp_path / "exists.png")
    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "test",
            "display_name": "Test",
            "detectors": [
                {"source": "r7", "instance": FakeDetector("r7")},
                {"source": "r4", "instance": FakeDetector("r4")},
            ],
        },
        on_message=lambda _m: None,
    )

    missing_fn = cascade.predict_shapes(qimg, None)
    assert missing_fn.failed is True
    assert missing_fn.replace is False
    assert missing_fn.shapes == []
    assert missing_fn.image_metadata["pipeline"]["image_route"] == "review_error"

    missing_file = cascade.predict_shapes(qimg, str(tmp_path / "does_not_exist.png"))
    assert missing_file.failed is True
    assert missing_file.replace is False
    assert missing_file.image_metadata["pipeline"]["image_route"] == "review_error"


def test_detector_failure_returns_review_error_without_partial_shapes(tmp_path):
    img_path, qimg = _make_sample_image(tmp_path / "frame.png")
    r7 = FakeDetector(
        "r7",
        [Proposal.from_xyxy("r7_0", "r7", "FixedWing", 0.9, (10, 10, 40, 40), "h7", 1280)],
    )
    r4 = FakeDetector("r4", error=DetectorExecutionError("corrupt image"))
    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "test",
            "display_name": "Test",
            "detectors": [
                {"source": "r7", "instance": r7},
                {"source": "r4", "instance": r4},
            ],
        },
        on_message=lambda _m: None,
    )

    result = cascade.predict_shapes(qimg, str(img_path))
    assert result.failed is True
    assert result.replace is False
    assert result.shapes == []
    assert result.image_metadata["pipeline"]["image_route"] == "review_error"


def test_cancel_event_stops_subsequent_detector_inference(tmp_path):
    img_path, qimg = _make_sample_image(tmp_path / "frame.png")
    cancel = Event()
    call_log: list[str] = []

    r7 = FakeDetector("r7", call_log=call_log, on_predict=cancel.set)
    r4 = FakeDetector("r4", call_log=call_log)
    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "test",
            "display_name": "Test",
            "_cancel_event": cancel,
            "detectors": [
                {"source": "r7", "instance": r7},
                {"source": "r4", "instance": r4},
            ],
        },
        on_message=lambda _m: None,
    )

    result = cascade.predict_shapes(qimg, str(img_path))
    assert call_log == ["r7"]
    assert result.failed is True
    assert result.replace is False
    assert result.image_metadata["pipeline"]["image_route"] == "review_error"


def test_duplicate_detector_sources_are_rejected():
    with pytest.raises(ValueError, match="Duplicate detector source"):
        AircraftCascade(
            {
                "type": "aircraft_cascade",
                "name": "dup",
                "display_name": "Dup",
                "detectors": [
                    {"source": "r7", "instance": FakeDetector("r7")},
                    {"source": "r7", "instance": FakeDetector("r7")},
                ],
            },
            on_message=lambda _m: None,
        )
