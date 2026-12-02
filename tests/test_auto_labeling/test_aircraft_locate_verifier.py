"""Unit tests for LocateAnything crop dual-prompt verification and safety invariants."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6 import QtCore
from PyQt6.QtGui import QImage
import pytest

from anylabeling.services.auto_labeling.aircraft.locate_verifier import (
    CropConfig,
    LocateGeometryGate,
    LocateVerdict,
    LocateVerifier,
    PromptEvidence,
)
from anylabeling.services.auto_labeling.aircraft.model import AircraftCascade
from anylabeling.services.auto_labeling.aircraft.proposals import Proposal
from anylabeling.services.auto_labeling.types import AutoLabelingResult
from anylabeling.views.labeling.shape import Shape


@pytest.fixture(autouse=True)
def _mock_model_get_config(monkeypatch):
    monkeypatch.setattr(
        "anylabeling.services.auto_labeling.model.get_config", lambda: {}
    )


def _rect_shape(label: str, x1: float, y1: float, x2: float, y2: float) -> Shape:
    s = Shape(label=label, shape_type="rectangle")
    s.add_point(QtCore.QPointF(x1, y1))
    s.add_point(QtCore.QPointF(x2, y1))
    s.add_point(QtCore.QPointF(x2, y2))
    s.add_point(QtCore.QPointF(x1, y2))
    return s


class FakeLocateClient:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict] = []

    def predict_shapes(self, image, image_path=None, text_prompt=None, run_tracker=False):
        self.calls.append(
            {
                "width": image.width(),
                "height": image.height(),
                "image_path": image_path,
                "text_prompt": text_prompt,
            }
        )
        return self.handler(image, text_prompt)


def _blank_qimage(w: int = 400, h: int = 300) -> QImage:
    img = QImage(w, h, QImage.Format.Format_RGB888)
    img.fill(0)
    return img


@pytest.mark.parametrize(
    "server_url",
    [
        "http://localhost:8000",
        "http://0.0.0.0:8000",
        "http://192.168.1.50:8000",
        "https://example.com:8000",
        "",
    ],
)
def test_verifier_rejects_non_loopback_server_url(server_url):
    with pytest.raises(ValueError, match="127.0.0.1"):
        LocateVerifier(server_url=server_url)


def test_verifier_initializes_private_remote_server_in_locateanything_mode():
    verifier = LocateVerifier(server_url="http://127.0.0.1:8000", timeout=180)
    client = verifier._ensure_client()
    assert client.server_url == "http://127.0.0.1:8000"
    assert client.current_model_id == "locateanything"
    assert client.current_task == "grounding"
    assert client._is_locateanything() is True
    assert client.timeout == 180


@pytest.mark.parametrize(
    "expected_label, fw_hit, mr_hit, failed_prompt, expected_status",
    [
        ("FixedWing", True, False, None, "supported"),
        ("MultRotor", False, True, None, "supported"),
        ("FixedWing", False, True, None, "la_class_conflict"),
        ("MultRotor", True, False, None, "la_class_conflict"),
        ("FixedWing", True, True, None, "la_class_ambiguous"),
        ("MultRotor", True, True, None, "la_class_ambiguous"),
        ("FixedWing", False, False, None, "suspected_fp"),
        ("FixedWing", True, False, "multirotor drone", "verification_unavailable"),
        ("FixedWing", False, True, "fixed-wing aircraft", "verification_unavailable"),
    ],
)
def test_dual_prompt_verdict_matrix(
    expected_label, fw_hit, mr_hit, failed_prompt, expected_status
):
    prop = Proposal.from_xyxy(
        "r7_0001", "r7", expected_label, 0.9, (180, 130, 220, 170), "h7", 1280
    )
    img = _blank_qimage(400, 300)

    def handler(crop_img: QImage, prompt: str) -> AutoLabelingResult:
        if prompt == failed_prompt:
            res = AutoLabelingResult([], replace=False)
            res.failed = True
            return res
        hit = fw_hit if prompt == "fixed-wing aircraft" else mr_hit
        if not hit:
            return AutoLabelingResult([], replace=False)
        # Centered box inside the crop matching the proposal
        cw, ch = crop_img.width(), crop_img.height()
        # Proposal is 40x40 centered in 128x128 crop -> fraction 40/128 = 0.3125
        pad_x = cw * (1.0 - 40.0 / 128.0) / 2.0
        pad_y = ch * (1.0 - 40.0 / 128.0) / 2.0
        return AutoLabelingResult(
            [_rect_shape(prompt, pad_x, pad_y, cw - pad_x, ch - pad_y)],
            replace=False,
        )

    client = FakeLocateClient(handler)
    verifier = LocateVerifier(server_url="http://127.0.0.1:8000", client=client)
    verdict: LocateVerdict = verifier.verify(img, prop)

    assert verdict.status == expected_status
    # Never sends original image_path and calls each prompt at most once (no auto retry)
    assert all(c["image_path"] is None for c in client.calls)
    assert len(client.calls) == 2
    if expected_status == "supported":
        assert verdict.refined_xyxy is not None
        assert abs(verdict.refined_xyxy[0] - 180.0) < 2.0
        assert abs(verdict.refined_xyxy[2] - 220.0) < 2.0


def test_tiny_border_proposal_requires_valid_geometry():
    border_qimage = _blank_qimage(200, 200)
    tiny_border_proposal = Proposal.from_xyxy(
        "r7_tiny", "r7", "FixedWing", 0.85, (0.0, 0.0, 8.0, 8.0), "h7", 1280
    )

    # Degenerate response covering 95% of the crop must be filtered and NEVER pass via center rule
    def degenerate_handler(crop_img: QImage, prompt: str) -> AutoLabelingResult:
        cw, ch = crop_img.width(), crop_img.height()
        return AutoLabelingResult(
            [_rect_shape(prompt, 0.0, 0.0, cw * 0.98, ch * 0.98)],
            replace=False,
        )

    verifier = LocateVerifier(
        server_url="http://127.0.0.1:8000",
        client=FakeLocateClient(degenerate_handler),
    )
    verdict = verifier.verify(border_qimage, tiny_border_proposal)
    assert verdict.status != "supported"
    assert all(math.isfinite(v) for v in (verdict.refined_xyxy or (0.0, 0.0, 0.0, 0.0)))


def test_large_crop_is_capped_at_max_upscaled_side_and_maps_coordinates():
    img = _blank_qimage(1920, 1080)
    # 200x200 box -> 2.5x crop = 500x500; uncapped 4x would be 2000px, must cap at 1024px!
    large_prop = Proposal.from_xyxy(
        "r7_big", "r7", "FixedWing", 0.95, (860, 440, 1060, 640), "h7", 1280
    )
    seen_sizes: list[tuple[int, int]] = []

    def handler(crop_img: QImage, prompt: str) -> AutoLabelingResult:
        cw, ch = crop_img.width(), crop_img.height()
        seen_sizes.append((cw, ch))
        if prompt != "fixed-wing aircraft":
            return AutoLabelingResult([], replace=False)
        # 200/500 = 0.4 centered in the crop -> [0.3, 0.7]
        return AutoLabelingResult(
            [_rect_shape(prompt, cw * 0.3, ch * 0.3, cw * 0.7, ch * 0.7)],
            replace=False,
        )

    verifier = LocateVerifier(
        server_url="http://127.0.0.1:8000",
        crop_config=CropConfig(factor=2.5, min_side=128, upscale=4.0, max_upscaled_side=1024),
        client=FakeLocateClient(handler),
    )
    verdict = verifier.verify(img, large_prop)
    assert all(max(w, h) <= 1024 for w, h in seen_sizes)
    assert verdict.status == "supported"
    assert verdict.refined_xyxy is not None
    assert abs(verdict.refined_xyxy[0] - 860.0) < 2.0
    assert abs(verdict.refined_xyxy[2] - 1060.0) < 2.0


def test_full_image_rescue_only_runs_when_all_detectors_return_empty(tmp_path):
    img_path = tmp_path / "empty_det.png"
    Image.new("RGB", (320, 240), (20, 20, 20)).save(img_path)
    qimg = QImage(320, 240, QImage.Format.Format_RGB888)
    run_dir = tmp_path / "run_la_rescue"

    class EmptyDetector:
        def __init__(self, source):
            self.source = source
            self.weight_hash = f"h_{source}"
            self.input_size = 1280

        def predict(self, image, filename):
            return []

        def unload(self):
            pass

    def full_handler(image: QImage, prompt: str) -> AutoLabelingResult:
        if prompt == "multirotor drone":
            return AutoLabelingResult(
                [_rect_shape(prompt, 50.0, 60.0, 90.0, 100.0)], replace=False
            )
        return AutoLabelingResult([], replace=False)

    verifier = LocateVerifier(
        server_url="http://127.0.0.1:8000",
        client=FakeLocateClient(full_handler),
    )
    cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "la_rescue_test",
            "display_name": "LA Rescue Test",
            "audit_run_dir": str(run_dir),
            "detectors": [
                {"source": "r7", "instance": EmptyDetector("r7")},
                {"source": "r4", "instance": EmptyDetector("r4")},
            ],
            "locate_verifier": {"instance": verifier},
        },
        on_message=lambda _m: None,
    )

    result = cascade.predict_shapes(qimg, str(img_path))
    assert result.failed is False
    assert result.replace is False
    assert len(result.shapes) == 1
    sh = result.shapes[0]
    assert sh.label == "MultRotor"
    assert sh.other_data["acceptance_tier"] == "review_rescue"
    assert sh.other_data["box_source"] == "la_full"
    assert "la_only_possible_fn" in sh.other_data["divergence_flags"]
    assert result.image_metadata["pipeline"]["image_route"] == "review_required"
    assert result.image_metadata["pipeline"]["auto_exportable"] is False

    # Audit log must never contain base64 image content
    verif_text = (run_dir / "verifications.jsonl").read_text(encoding="utf-8")
    assert "data:image" not in verif_text.lower()
