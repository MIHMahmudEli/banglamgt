"""Artifact IO with manifests (every data directory carries a manifest.json
recording row count, sha256, and producing-config hash)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable 12-hex hash of a config dict (order-insensitive)."""
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(
    rows: list[dict],
    path: str | Path,
    producing_config: dict[str, Any] | None = None,
) -> Path:
    """Write JSONL + sibling `<name>.manifest.json`. Overwrites atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    h = hashlib.sha256()
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False)
            f.write(line + "\n")
            h.update((line + "\n").encode("utf-8"))
    tmp.replace(path)
    manifest = {
        "file": path.name,
        "rows": len(rows),
        "sha256": h.hexdigest(),
        "config_hash": config_hash(producing_config) if producing_config else None,
        "created": date.today().isoformat(),
    }
    manifest_path = (
        path.with_suffix("").with_suffix(".manifest.json")
        if path.suffix == ".jsonl"
        else path.with_name(path.name + ".manifest.json")
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def verify_manifest(path: str | Path) -> bool:
    """Recompute hash/rows of a jsonl file against its manifest."""
    path = Path(path)
    manifest_path = path.with_suffix("").with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    h = hashlib.sha256()
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
                h.update(line.rstrip("\n").encode("utf-8") + b"\n")
    return n == manifest["rows"] and h.hexdigest() == manifest["sha256"]


def read_yaml_config(path: str | Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
