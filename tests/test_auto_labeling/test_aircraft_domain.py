"""Unit tests for domain manifest loading and image identity context."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest

from anylabeling.services.auto_labeling.aircraft.domain import (
    DOMAIN_MANIFEST_FILENAME,
    DomainManifest,
    ImageContext,
    build_image_context,
    load_domain_manifest,
)


def _make_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path)
    return path


def test_domain_changes_with_resolution(tmp_path):
    manifest = DomainManifest(camera_id="cam-a", scene_id="roof", batch_id="b01")
    img_hd = _make_image(tmp_path / "hd.png", (1920, 1080), (10, 20, 30))
    img_720 = _make_image(tmp_path / "sd.png", (1280, 720), (10, 20, 30))

    ctx_hd = build_image_context(img_hd, manifest)
    ctx_720 = build_image_context(img_720, manifest)

    assert ctx_hd.domain_id == "cam-a:roof:1920x1080"
    assert ctx_720.domain_id == "cam-a:roof:1280x720"
    assert ctx_hd.domain_id != ctx_720.domain_id
    assert ctx_hd.is_known_domain is True


def test_batch_id_does_not_alter_domain_id(tmp_path):
    img = _make_image(tmp_path / "frame.png", (640, 480), (1, 2, 3))
    c1 = build_image_context(img, DomainManifest("cam1", "field", "batch_1"))
    c2 = build_image_context(img, DomainManifest("cam1", "field", "batch_2"))

    assert c1.domain_id == c2.domain_id == "cam1:field:640x480"
    assert c1.batch_id == "batch_1"
    assert c2.batch_id == "batch_2"


def test_load_domain_manifest_default_and_external(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    default_manifest = image_root / DOMAIN_MANIFEST_FILENAME
    default_manifest.write_text(
        json.dumps({"camera_id": "c1", "scene_id": "s1", "batch_id": "b1"}),
        encoding="utf-8",
    )

    loaded = load_domain_manifest(image_root, None)
    assert loaded == DomainManifest("c1", "s1", "b1")

    ext_manifest = tmp_path / "external_manifest.json"
    ext_manifest.write_text(
        json.dumps({"camera_id": "c2", "scene_id": "s2", "batch_id": "b2"}),
        encoding="utf-8",
    )
    loaded_ext = load_domain_manifest(image_root, ext_manifest)
    assert loaded_ext == DomainManifest("c2", "s2", "b2")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "{invalid-json",
        json.dumps([]),
        json.dumps({"camera_id": "", "scene_id": "s1", "batch_id": "b1"}),
        json.dumps({"camera_id": "c1", "scene_id": "   ", "batch_id": "b1"}),
        json.dumps({"camera_id": "c1", "scene_id": "s1"}),
        json.dumps({"camera_id": 123, "scene_id": "s1", "batch_id": "b1"}),
    ],
)
def test_missing_or_invalid_manifest_returns_unknown_domain(tmp_path, payload):
    image_root = tmp_path / "batch"
    image_root.mkdir()
    if payload is not None:
        (image_root / DOMAIN_MANIFEST_FILENAME).write_text(payload, encoding="utf-8")

    manifest = load_domain_manifest(image_root, None)
    assert manifest is None

    img = _make_image(image_root / "a.png", (320, 240), (50, 50, 50))
    ctx: ImageContext = build_image_context(img, manifest)
    assert ctx.is_known_domain is False
    assert ctx.domain_id == "unknown:unknown:320x240"


def test_image_sha256_is_stable_and_changes_on_modification(tmp_path):
    img = _make_image(tmp_path / "frame.png", (64, 64), (10, 20, 30))
    manifest = DomainManifest("cam", "sky", "b1")

    first = build_image_context(img, manifest)
    second = build_image_context(img, manifest)
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64

    _make_image(img, (64, 64), (11, 20, 30))
    third = build_image_context(img, manifest)
    assert third.sha256 != first.sha256
