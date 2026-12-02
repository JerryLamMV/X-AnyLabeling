"""Unit tests for training export gating, YOLO formatting, and fake end-to-end flow."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PyQt6.QtGui import QImage
import pytest

from anylabeling.services.auto_labeling.aircraft.audit import AuditWriter
from anylabeling.services.auto_labeling.aircraft.evaluation import evaluate_run
from anylabeling.services.auto_labeling.aircraft.locate_verifier import LocateVerifier
from anylabeling.services.auto_labeling.aircraft.model import AircraftCascade
from anylabeling.services.auto_labeling.aircraft.persistence import (
    atomic_write_json,
    merge_pipeline_result,
)
from anylabeling.services.auto_labeling.aircraft.policy import (
    fit_policy,
    freeze_policy,
    save_policy,
)
from anylabeling.services.auto_labeling.aircraft.proposals import Proposal
from anylabeling.services.auto_labeling.types import AutoLabelingResult
from anylabeling.views.labeling.shape import Shape
from PyQt6 import QtCore
from tools.aircraft.export_training import export_training


@pytest.fixture(autouse=True)
def _mock_model_get_config(monkeypatch):
    monkeypatch.setattr(
        "anylabeling.services.auto_labeling.model.get_config", lambda: {}
    )


def _box_shape(label: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {
        "label": label,
        "shape_type": "rectangle",
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    }


def test_export_training_includes_only_checked_or_released_auto_accept(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    run_dir = tmp_path / "run_001"
    out_dir = tmp_path / "export_out"

    writer = AuditWriter.create(run_dir, {"pipeline_run_id": "run_001"})

    specs = [
        ("human_ok", True, "review_required", False, [_box_shape("FixedWing", 10, 20, 50, 60)]),
        ("auto_ok", False, "auto_accept", True, [_box_shape("MultRotor", 40, 40, 80, 80)]),
        ("mixed_rev", False, "review_required", False, [_box_shape("FixedWing", 10, 10, 30, 30)]),
        ("no_det", False, "review_no_detection", False, []),
        ("err_img", False, "review_error", False, []),
    ]
    for stem, checked, route, auto_exp, shapes in specs:
        img_p = img_dir / f"{stem}.png"
        Image.new("RGB", (100, 100), (0, 0, 0)).save(img_p)
        writer.append(
            "decisions",
            {
                "pipeline_run_id": "run_001",
                "image_path": str(img_p),
                "image_sha256": f"sha_{stem}",
                "domain_id": "cam1:sky:100x100",
                "image_route": route,
                "review_required": not auto_exp,
                "auto_exportable": auto_exp,
                "emitted_shapes": [],
            },
        )
        (img_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "imagePath": f"{stem}.png",
                    "imageWidth": 100,
                    "imageHeight": 100,
                    "checked": checked,
                    "shapes": shapes,
                    "pipeline": {
                        "image_route": route,
                        "review_required": not auto_exp,
                        "auto_exportable": auto_exp,
                        "pipeline_run_id": "run_001",
                    },
                }
            ),
            encoding="utf-8",
        )

    manifest = export_training(run_dir, img_dir, out_dir)
    assert manifest.exported_images == 2
    assert manifest.checked_images == 1
    assert manifest.auto_accepted_images == 1
    assert manifest.excluded_images == 3

    # Standard YOLO 0/1 labels written without copying raw PNG binaries
    assert list(out_dir.rglob("*.png")) == []
    fw_txt = (out_dir / "labels" / "human_ok.txt").read_text(encoding="utf-8").strip()
    assert fw_txt.startswith("0 ")
    mr_txt = (out_dir / "labels" / "auto_ok.txt").read_text(encoding="utf-8").strip()
    assert mr_txt.startswith("1 ")
    assert not (out_dir / "labels" / "mixed_rev.txt").exists()
    assert not (out_dir / "labels" / "no_det.txt").exists()
    assert not (out_dir / "labels" / "err_img.txt").exists()

    # Refuses non-empty output directory
    with pytest.raises(FileExistsError):
        export_training(run_dir, img_dir, out_dir)


def test_fake_e2e_calibration_to_frozen_policy_to_stable_auto_accept_and_export(tmp_path):
    policy_dir = tmp_path / "policies"
    batch_cal = tmp_path / "batch_cal"
    batch_stable = tmp_path / "batch_stable"
    batch_cal.mkdir()
    batch_stable.mkdir()

    manifest_json = json.dumps({"camera_id": "camA", "scene_id": "field", "batch_id": "b1"})
    (batch_cal / "xanylabeling_domain.json").write_text(manifest_json, encoding="utf-8")
    (batch_stable / "xanylabeling_domain.json").write_text(
        json.dumps({"camera_id": "camA", "scene_id": "field", "batch_id": "b2"}),
        encoding="utf-8",
    )

    class FixedDet:
        def __init__(self, source, weight_hash, score):
            self.source = source
            self.weight_hash = weight_hash
            self.input_size = 1280
            self._score = score

        def predict(self, image, filename):
            return [
                Proposal.from_xyxy(
                    f"{self.source}_0",
                    self.source,
                    "FixedWing",
                    self._score,
                    (100.0, 100.0, 140.0, 140.0),
                    self.weight_hash,
                    self.input_size,
                )
            ]

        def unload(self):
            pass

    class AsymmetricLaClient:
        def predict_shapes(self, crop_img, image_path=None, text_prompt=None, run_tracker=False):
            if text_prompt != "fixed-wing aircraft":
                return AutoLabelingResult([], replace=False)
            cw, ch = crop_img.width(), crop_img.height()
            pad_x = cw * (1.0 - 40.0 / 128.0) / 2.0
            pad_y = ch * (1.0 - 40.0 / 128.0) / 2.0
            sh = Shape(label=text_prompt, shape_type="rectangle")
            for px, py in ((pad_x, pad_y), (cw - pad_x, pad_y), (cw - pad_x, ch - pad_y), (pad_x, ch - pad_y)):
                sh.add_point(QtCore.QPointF(px, py))
            return AutoLabelingResult([sh], replace=False)

    verifier = LocateVerifier(server_url="http://127.0.0.1:8000", client=AsymmetricLaClient())

    # 1. Calibration run (no policy released yet -> NEVER auto_accept)
    cal_run_dir = tmp_path / "run_cal"
    cal_cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "e2e_cal",
            "display_name": "E2E Cal",
            "audit_run_dir": str(cal_run_dir),
            "policy_dir": str(policy_dir),
            "detectors": [
                {"source": "r7", "instance": FixedDet("r7", "h7", 0.92)},
                {"source": "r4", "instance": FixedDet("r4", "h4", 0.88)},
            ],
            "rfdetr_reviewer": {"source": "rfdetr", "instance": FixedDet("rfdetr", "hrf", 0.85)},
            "locate_verifier": {"instance": verifier},
        },
        on_message=lambda _m: None,
    )
    for idx in range(8):
        img_p = batch_cal / f"cal_{idx:02d}.png"
        Image.new("RGB", (320, 240), (idx, 20, 30)).save(img_p)
        res = cal_cascade.predict_shapes(QImage(str(img_p)), str(img_p))
        assert res.image_metadata["pipeline"]["image_route"] == "review_required"
        assert res.image_metadata["pipeline"]["auto_exportable"] is False
        # Human reviews and checks=True
        merged = merge_pipeline_result(
            {"imagePath": img_p.name, "imageWidth": 320, "imageHeight": 240, "shapes": [], "checked": False},
            res,
        )
        merged["checked"] = True
        merged["target_presence"] = "present"
        atomic_write_json(batch_cal / f"cal_{idx:02d}.json", merged)

    # 2. Evaluate calibration + holdout splits, fit and freeze policy
    eval_cal = evaluate_run(cal_run_dir, batch_cal, tmp_path / "eval_all", write_split=True)
    split = eval_cal.split_manifest
    assert split is not None
    rep_cal = evaluate_run(
        cal_run_dir, batch_cal, tmp_path / "eval_cal", allowed_hashes=set(split.calibration_hashes)
    )
    rep_hold = evaluate_run(
        cal_run_dir, batch_cal, tmp_path / "eval_hold", allowed_hashes=set(split.holdout_hashes)
    )
    cand = fit_policy(
        rep_cal,
        domain_id="camA:field:320x240",
        weight_hashes=cal_cascade.get_weight_hashes(),
        min_precision=0.98,
        min_support=4,
    )
    frozen = freeze_policy(cand, rep_hold, min_holdout_support=2)
    assert frozen.released is True
    save_policy(frozen, policy_dir=policy_dir)

    # 3. Stable run picks up released policy -> auto_accept (still checked=False!)
    stable_run_dir = tmp_path / "run_stable"
    stable_cascade = AircraftCascade(
        {
            "type": "aircraft_cascade",
            "name": "e2e_stable",
            "display_name": "E2E Stable",
            "audit_run_dir": str(stable_run_dir),
            "policy_dir": str(policy_dir),
            "trigger_policy": {"calibration": False},
            "detectors": [
                {"source": "r7", "instance": FixedDet("r7", "h7", 0.92)},
                {"source": "r4", "instance": FixedDet("r4", "h4", 0.88)},
            ],
            "rfdetr_reviewer": {"source": "rfdetr", "instance": FixedDet("rfdetr", "hrf", 0.85)},
            "locate_verifier": {"instance": verifier},
        },
        on_message=lambda _m: None,
    )
    img_new = batch_stable / "new_00.png"
    Image.new("RGB", (320, 240), (99, 20, 30)).save(img_new)
    res_stable = stable_cascade.predict_shapes(QImage(str(img_new)), str(img_new))
    assert res_stable.image_metadata["pipeline"]["image_route"] == "auto_accept"
    assert res_stable.image_metadata["pipeline"]["auto_exportable"] is True
    saved = merge_pipeline_result(
        {"imagePath": img_new.name, "imageWidth": 320, "imageHeight": 240, "shapes": [], "checked": False},
        res_stable,
    )
    assert saved["checked"] is False  # auto_accept is NEVER checked=True!
    atomic_write_json(batch_stable / "new_00.json", saved)

    # 4. Training export accepts the released auto_accept image
    exp = export_training(stable_run_dir, batch_stable, tmp_path / "train_export")
    assert exp.exported_images == 1
    assert exp.auto_accepted_images == 1
