"""Opt-in diagnostics writers for the experiments."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def diagnostics_enabled() -> bool:
    raw = os.environ.get("CALM_RPHI_DIAG", "0").strip().lower()
    return raw in ("1", "true", "yes") or bool(os.environ.get("CALM_DIAG_DIR", "").strip())


def _diag_dir() -> Path:
    default_dir = Path(__file__).resolve().parents[1] / "results" / "diagnostics"
    return Path(os.environ.get("CALM_DIAG_DIR", str(default_dir))).expanduser()


def write_jsonl(record: dict, *, filename: str = "rphi_proxy.jsonl") -> None:
    """Append one JSON record, including common experiment context from env."""
    if not diagnostics_enabled():
        return

    out_dir = _diag_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / os.environ.get("CALM_DIAG_FILE", filename)

    context = {}
    raw_context = os.environ.get("CALM_DIAG_CONTEXT", "").strip()
    if raw_context:
        try:
            context = json.loads(raw_context)
        except json.JSONDecodeError:
            context = {"raw_context": raw_context}

    payload = {
        "time": time.time(),
        "pid": os.getpid(),
        **context,
        **record,
    }

    line = json.dumps(payload, sort_keys=True, default=str)
    with out_path.open("a", encoding="utf-8") as f:
        try:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(line + "\n")
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception:
            f.write(line + "\n")
