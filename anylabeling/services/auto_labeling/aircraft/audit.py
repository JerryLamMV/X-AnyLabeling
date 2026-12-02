"""Append-only JSONL audit writer for aircraft tiered auto-labeling runs."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {"proposals", "verifications", "decisions", "corrections"}
)


def _reject_base64_images(value: Any, path: str = "$") -> None:
    """Recursively reject embedded data:image payloads in audit logs."""
    if isinstance(value, str):
        if "data:image" in value.lower():
            raise ValueError(
                f"Audit record at {path} must not contain base64 'data:image' content"
            )
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _reject_base64_images(str(k), f"{path}.{k}")
            _reject_base64_images(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _reject_base64_images(item, f"{path}[{idx}]")


class AuditWriter:
    """Append-only audit writer bound to a fresh run directory."""

    def __init__(self, run_root: Path) -> None:
        self.run_root = Path(run_root)

    @classmethod
    def create(cls, run_root: Path, config: dict[str, Any]) -> "AuditWriter":
        """Create an audit directory (refusing non-empty dirs) and write manifest.json."""
        run_root = Path(run_root)
        _reject_base64_images(config)
        if run_root.exists():
            if not run_root.is_dir():
                raise FileExistsError(
                    f"Audit path exists and is not a directory: {run_root}"
                )
            if any(run_root.iterdir()):
                raise FileExistsError(
                    f"Refusing to reuse non-empty audit directory: {run_root}"
                )
        run_root.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            **config,
        }
        manifest_path = run_root / "manifest.json"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(run_root), prefix=".manifest_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(manifest_payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(tmp_name, manifest_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise
        return cls(run_root)

    def append(self, event: str, record: dict[str, Any]) -> None:
        """Append one validated JSONL record to a fixed event log and flush immediately."""
        if event not in ALLOWED_AUDIT_EVENTS:
            raise ValueError(
                f"Unsupported audit event {event!r}; expected one of {sorted(ALLOWED_AUDIT_EVENTS)}"
            )
        if not isinstance(record, dict):
            raise TypeError("Audit record must be a dict")
        _reject_base64_images(record)
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        target = self.run_root / f"{event}.jsonl"
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
