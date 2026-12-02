"""Domain manifest loading and deterministic image identity context."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from PIL import Image

DOMAIN_MANIFEST_FILENAME = "xanylabeling_domain.json"
UNKNOWN_DOMAIN_TOKEN = "unknown"


@dataclasses.dataclass(frozen=True)
class DomainManifest:
    """Explicit domain identity declared per image batch."""

    camera_id: str
    scene_id: str
    batch_id: str

    def __post_init__(self) -> None:
        for field_name in ("camera_id", "scene_id", "batch_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            object.__setattr__(self, field_name, value.strip())


@dataclasses.dataclass(frozen=True)
class ImageContext:
    """Per-image domain identity, resolution, and content hash."""

    image_path: Path
    domain_id: str
    batch_id: str
    width: int
    height: int
    sha256: str
    is_known_domain: bool = True


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_domain_manifest(
    image_root: Path, configured_path: Path | None = None
) -> DomainManifest | None:
    """Load and strictly validate a domain manifest JSON file.

    Returns ``None`` when the manifest is missing, unreadable, malformed,
    or contains non-string / blank required fields so callers fall back
    to calibration mode.
    """
    manifest_path = (
        Path(configured_path)
        if configured_path is not None
        else Path(image_root) / DOMAIN_MANIFEST_FILENAME
    )
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    values: dict[str, str] = {}
    for key in ("camera_id", "scene_id", "batch_id"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            return None
        values[key] = val.strip()
    return DomainManifest(**values)


def build_image_context(
    image_path: Path, manifest: DomainManifest | None
) -> ImageContext:
    """Build per-image domain identity using Pillow dimensions and chunked SHA256."""
    resolved = Path(image_path)
    with Image.open(resolved) as img:
        width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for {resolved}: {width}x{height}")
    file_hash = _sha256_file(resolved)
    if manifest is None:
        domain_id = f"{UNKNOWN_DOMAIN_TOKEN}:{UNKNOWN_DOMAIN_TOKEN}:{width}x{height}"
        return ImageContext(
            image_path=resolved,
            domain_id=domain_id,
            batch_id=UNKNOWN_DOMAIN_TOKEN,
            width=int(width),
            height=int(height),
            sha256=file_hash,
            is_known_domain=False,
        )
    domain_id = f"{manifest.camera_id}:{manifest.scene_id}:{width}x{height}"
    return ImageContext(
        image_path=resolved,
        domain_id=domain_id,
        batch_id=manifest.batch_id,
        width=int(width),
        height=int(height),
        sha256=file_hash,
        is_known_domain=True,
    )
