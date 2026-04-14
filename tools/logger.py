"""Tool 6 — log_decision. Writes a decision checkpoint JSON to disk and
doubles as the agent's stop-and-report action."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"


def log_decision(summary: dict, session_id: str | None = None) -> dict:
    CHECKPOINTS.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sid = session_id or "session"
    out = CHECKPOINTS / f"decision_{sid}_{ts}.json"
    payload = {"timestamp_utc": ts, "session_id": sid, "summary": summary}
    out.write_text(json.dumps(payload, indent=2, default=str))
    return {"ok": True, "data": {"checkpoint_path": str(out),
                                 "timestamp_utc": ts,
                                 "summary": summary},
            "error": None, "confidence": 1.0}
