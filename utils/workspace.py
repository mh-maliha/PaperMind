"""Private, temporary per-session workspaces for public (hosted) mode.

Each browser session gets its own folder under `data/sessions/` holding its
SQLite database, uploaded PDFs and vector index, so visitors never see each
other's papers. Folders untouched for `SESSION_TTL_HOURS` are deleted.
"""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from config import SESSION_TTL_HOURS, SESSIONS_DIR

_ALIVE = ".alive"


def touch(ws: Path) -> None:
    """Record activity so an open session is not cleaned up."""
    try:
        (ws / _ALIVE).touch()
    except OSError:
        pass


def _last_activity(ws: Path) -> float:
    marker = ws / _ALIVE
    try:
        return marker.stat().st_mtime if marker.exists() else ws.stat().st_mtime
    except OSError:
        return 0.0


def cleanup_stale(ttl_hours: float = SESSION_TTL_HOURS) -> int:
    """Delete workspaces with no activity for `ttl_hours`. Returns how many were removed."""
    if not SESSIONS_DIR.exists():
        return 0
    cutoff = time.time() - ttl_hours * 3600
    removed = 0
    for d in SESSIONS_DIR.iterdir():
        if d.is_dir() and _last_activity(d) < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed += not d.exists()
    return removed


def new_workspace() -> Path:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_stale()
    ws = Path(tempfile.mkdtemp(prefix="s_", dir=SESSIONS_DIR))
    touch(ws)
    return ws


def delete_workspace(ws: Path | None) -> None:
    if ws:
        shutil.rmtree(ws, ignore_errors=True)
