"""Unit tests for RF-DETR trigger policy, 3-logit class mapping, and 3-detector union."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PyQt6.QtGui import QImage
import pytest

from anylabeling.services.auto_labeling.aircraft.detectors import (
    DetectorExecutionError,
    RfDetrDetectorAdapter,
)
from anylabeling.services.auto_labeling.aircraft.model import AircraftCascade
from anylabeling.services.auto_labeling.aircraft.proposals import (
    MatchingConfig,
    Proposal,
    ProposalCluster,
)
from anylabeling.services.auto_labeling.aircraft.triggers import (
    TriggerPolicy,
    is_audit_selected,
    merge_detector_evidence,
    should_run_rfdetr,
)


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
        weight_hash: str = "h",
        input_size: int = 704,
        call_log: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.source = source
        self.weight_hash = weight_hash
        self.input_size = input_size
        self._proposals = list(proposals or [])
        self._call_log = call_log
        self._error = error

    def predict(self, image: QImage, filename: str) -> list[Proposal]:
        if self._call_log is not None:
            self._call_log.append(self.source)
        if self._error is not None:
            raise self._error
        return list(self._proposals)

    def unload(self) -> None:
        pass


def _cluster(relation: str, size: float = 40.0, score: float = 0.9) -> ProposalCluster:
    p1 = Proposal.from_xyxy(
        "r7_0", "r7", "FixedWing", score, (100, 100, 100 + size, 100 + size), "h7", 1280
    )
    if relation in ("r7_only", "r4_only"):
        src = "r7" if relation == "r7_only" else "r4"
        p = Proposal.from_xyxy(
            f"{src}_0", src, "FixedWing", score, (100, 100, 100 + size, 100 + size), "h", 1280
        )
        return ProposalCluster("c0", (p,), relation)
    lbl2 = "MultRotor" if relation == "class_conflict" else "FixedWing"
    p2 = Proposal.from_xyxy(
        "r4_0", "r4", lbl2, score, (101, 101, 101 + size, 101 + size), "h4", 1920
    )
    return ProposalCluster("c0", (p1, p2), relation)


@pytest.mark.parametrize(
    "relation, expected_stable",
    [
        ("agree", False),
        ("class_conflict", True),
        ("localization_conflict", True),
        ("r7_only", True),
        ("r4_only", True),
        ("no_yolo_candidate", True),
    ],
)
def test_should_run_rfdetr_matrix(relation, expected_stable):
    clusters = [] if relation == "no_yolo_candidate" else [_cluster(relation)]
    stable_policy = TriggerPolicy(
        calibration=False, review_small_objects=False, review_low_margin=False
    )
    cal_policy = TriggerPolicy(calibration=True)

    assert should_run_rfdetr(clusters, cal_policy, audit_selected=False) is True
    assert should_run_rfdetr(clusters, None, audit_selected=False) is True
    assert should_run_rfdetr(clusters, stable_policy, audit_selected=False) is expected_stable
    assert should_run_rfdetr(clusters, stable_policy, audit_selected=True) is True


def test_deterministic_audit_selection_is_order_independent():
    hashes = [f"img_{i:04d}" for i in range(100)]
    first = [is_audit_selected("pol_v1", 20261202, h, 0.05) for h in hashes]
    second = [is_audit_selected("pol_v1", 20261202, h, 0.05) for h in reversed(hashes)]
    assert first == list(reversed(second))
    assert is_audit_selected("pol_v1", 20261202, "x", 0.0) is False
    assert is_audit_selected("pol_v1", 20261202, "x", 1.0) is True


def test_merge_detector_evidence_preserves_yolo_single_source_and_marks_rf_possible_fn():
    r7_only = Proposal.from_xyxy("r7_0", "r7", "FixedWing", 0.8, (10, 10, 50, 50), "h7", 1280)
    rf_new = Proposal.from_xyxy("rf_0", "rfdetr", "MultRotor", 0.7, (200, 200, 240, 240), "hrf", 704)

    clusters, flags = merge_detector_evidence([r7_only], [rf_new], MatchingConfig())
    by_anchor = {c.anchor.proposal_id: c for c in clusters}
    assert set(by_anchor.keys()) == {"r7_0", "rf_0"}
    assert by_anchor["r7_0"].relation == "r7_only"
    assert by_anchor["rf_0"].relation == "rfdetr_only"
    assert "possible_fn" in flags[by_anchor["rf_0"].cluster_id]
    assert "suspected_fp" in flags[by_anchor["r7_0"].cluster_id]


def test_rfdetr_failure_prevents_auto_accept(tmp_path):
    img_path = tmp_path / "frame.png"
    Image.new("RGB", (320, 240), (10, 10, 10)).save(img_path)
    qimg = QImage(320, 240, QImage.Format.Format_RGB888)

    r7 = FakeDetector(
        "r7",
        [Proposal.from_xyxy("r7_0", "r7", "FixedWing", 0.9, (40, 40, 90, 90), "h7", 1280)],
        weight_hash="h7",
        input_size=1280,
    )
    r4 = FakeDetector(
        "r4",
        [Proposal.from_xyxy("r4_0", "r4", "FixedWing", 0.85, (40, 40, 90, 90), "h4", 1920)],
        weight_hash="h4",
        input_size=1920,
    )
    rf_bad = FakeDetector(
        "rfdetr",
        weight_hash="hrf_ema",
        input_size=704,
        error=DetectorExecutionError("ort runtime error"),
    )

    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "test_rf_fail",
            "display_name": "Test RF Fail",
            "detectors": [
                {"source": "r7", "instance": r7},
                {"source": "r4", "instance": r4},
            ],
            "rfdetr_reviewer": {"source": "rfdetr", "instance": rf_bad},
        },
        on_message=lambda _m: None,
    )

    result = cascade.predict_shapes(qimg, str(img_path))
    assert result.failed is True
    assert result.replace is False
    assert result.image_metadata["pipeline"]["image_route"] == "review_error"
    assert result.image_metadata["pipeline"]["auto_exportable"] is False


def test_rfdetr_adapter_filters_background_class_id_2_and_supports_memory_qimage():
    # Synthetic 3-logit output: query 0 -> class 0 (FixedWing), query 1 -> class 2 (background),
    # query 2 -> class 1 (MultRotor). Background index 2 must be filtered without IndexError/KeyError.
    out_boxes = np.zeros((1, 3, 4), dtype=np.float32)
    out_boxes[0, 0] = [0.5, 0.5, 0.2, 0.2]
    out_boxes[0, 1] = [0.2, 0.2, 0.1, 0.1]
    out_boxes[0, 2] = [0.8, 0.8, 0.2, 0.2]

    out_logits = np.full((1, 3, 3), -10.0, dtype=np.float32)
    out_logits[0, 0, 0] = 3.0  # FixedWing
    out_logits[0, 1, 2] = 4.0  # unmapped background class 2
    out_logits[0, 2, 1] = 2.5  # MultRotor

    class FakeNet:
        def get_input_shape(self):
            return (1, 3, 704, 704)

        def get_ort_inference(self, blob, extract=False, squeeze=False):
            assert blob.dtype == np.float32
            return [out_boxes, out_logits]

    adapter = RfDetrDetectorAdapter(
        source="rfdetr",
        model_config={
            "type": "rfdetr",
            "model_path": "unused.onnx",
            "input_width": 704,
            "input_height": 704,
            "conf_threshold": 0.5,
            "class_id_map": {0: "FixedWing", 1: "MultRotor"},
        },
    )
    adapter._net = FakeNet()
    adapter._input_size = 704
    adapter._weight_hash = "hash_ema"

    qimg = QImage(200, 100, QImage.Format.Format_RGB888)
    qimg.fill(0)
    props = adapter.predict(qimg, "")

    assert len(props) == 2
    assert {p.label for p in props} == {"FixedWing", "MultRotor"}
    assert all(p.weight_hash == "hash_ema" for p in props)


def test_rfdetr_adapter_raises_on_unreadable_path():
    adapter = RfDetrDetectorAdapter(
        source="rfdetr",
        model_config={
            "type": "rfdetr",
            "model_path": "unused.onnx",
            "class_id_map": {0: "FixedWing", 1: "MultRotor"},
        },
    )
    with pytest.raises(DetectorExecutionError):
        adapter.predict(QImage(), "definitely_missing_image.png")
