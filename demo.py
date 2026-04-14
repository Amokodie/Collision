"""Headless end-to-end demo: render reports, run agent on each event, save logs.

Usage:
    py -3.11 demo.py                   # mock mode (no API calls)
    py -3.11 demo.py --live            # real Claude Sonnet 4.5
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from renderer.report import render_report
from agent.loop import run_agent
from app.streamlit_app import _mock_client, _mock_vlm_from_csv   # reuse helpers

EVENTS = [1719, 1951, 1796]


def _print_event(ev):
    tag = {"thought": "T", "tool_use": "A", "tool_result": "O",
           "error": "!", "final": "#"}.get(ev.kind, "?")
    if ev.kind == "thought":
        print(f"  [{tag}] step {ev.step}: {ev.payload['text']}")
    elif ev.kind == "tool_use":
        print(f"  [{tag}] step {ev.step}: call {ev.payload['name']}")
    elif ev.kind == "tool_result":
        ok = "ok" if ev.payload['result'].get('ok') else "FAIL"
        conf = ev.payload['result'].get('confidence')
        conf_s = f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
        print(f"  [{tag}] step {ev.step}: {ev.payload['name']} -> {ok}{conf_s}")
    elif ev.kind == "error":
        print(f"  [{tag}] step {ev.step}: {ev.payload.get('detail')}")
    elif ev.kind == "final":
        print(f"  [{tag}] halt_reason: {ev.payload['halt_reason']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Use real Anthropic API")
    args = ap.parse_args()

    logs_dir = ROOT / "logs"; logs_dir.mkdir(exist_ok=True)

    for eid in EVENTS:
        print(f"\n=== Event {eid} ===")
        pdf = ROOT / "reports" / f"screening_report_event_{eid}.pdf"
        if not pdf.exists():
            render_report(eid, pdf)
            print(f"  rendered {pdf.name}")

        if args.live:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                print("  ERROR: --live requires ANTHROPIC_API_KEY in env"); sys.exit(2)
            client = None      # agent.loop will build its own anthropic.Anthropic()
            extract_cb = None
        else:
            client = _mock_client(eid)
            for turn in client.messages.turns:
                for b in turn:
                    if getattr(b, "name", None) == "extract_screening_report":
                        b.input = {**b.input, "image_path": str(pdf)}
            extract_cb = _mock_vlm_from_csv(eid)

        events = []
        for ev in run_agent(str(pdf), claude_client=client, extract_vlm_callable=extract_cb):
            events.append(ev.to_dict())
            _print_event(ev)

        log = logs_dir / f"agent_trace_event_{eid}.json"
        log.write_text(json.dumps(events, indent=2, default=str))
        print(f"  wrote {log}")


if __name__ == "__main__":
    main()
