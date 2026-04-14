"""End-to-end eval harness.

For each locked event:
  * Render the screening PDF (if missing).
  * Run the extractor TWICE (V1 zero-shot, V2 few-shot) against the mocked
    VLM, measure cell accuracy, structure F1, calibration.
  * Run the full agent loop with the V2 extractor in mock mode, record step
    count / halt reason / latency.

Writes:
  eval_out/metrics.json   — aggregate numbers
  eval_out/per_event.json — per-event detail
  eval_out/v1_vs_v2.png   — bar chart of the ablation
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from renderer.report import render_report
from extractor.extract import extract_screening_report
from agent.loop import run_agent
from app.streamlit_app import _mock_client
from eval.ground_truth import ground_truth
from eval.mock_vlm import make_vlm_callable
from eval.metrics import (
    cell_accuracy, structure_f1, confidence_calibration, agent_metrics, estimate_cost,
)

EVENTS = [1719, 1951, 1796]
OUT = ROOT / "eval_out"


def run_extract_variant(pdf, variant: str, gt: dict) -> dict:
    vlm = make_vlm_callable(variant, gt, seed=hash(variant) & 0xFFFF)
    t0 = time.perf_counter()
    res = extract_screening_report(pdf, prompt_variant=variant, vlm_callable=vlm)
    dt = time.perf_counter() - t0
    if not res.ok:
        return {"variant": variant, "ok": False, "error": res.error,
                "latency_ms": dt * 1000}
    ca = cell_accuracy(res.data, gt)
    sf = structure_f1(res.data, gt)
    cal = confidence_calibration(res.data, gt)
    return {
        "variant": variant, "ok": True,
        "latency_ms": dt * 1000,
        "cell_accuracy":  ca["accuracy"],
        "n_correct":      ca["n_correct"],
        "n_total":        ca["n_total"],
        "structure_f1":   sf["f1"],
        "structure_precision": sf["precision"],
        "structure_recall":    sf["recall"],
        "calibration_mae":     cal["mean_abs_calibration_error"],
        "overall_confidence":  res.confidence,
        "per_field_errors": [p for p, d in ca["per_field"].items() if not d["ok"]],
    }


def run_agent_once(pdf, event_id: int) -> dict:
    client = _mock_client(event_id)
    for turn in client.messages.turns:
        for b in turn:
            if getattr(b, "name", None) == "extract_screening_report":
                b.input = {**b.input, "image_path": str(pdf)}
    vlm = make_vlm_callable("v2", ground_truth(event_id))
    events = []
    t0 = time.perf_counter()
    for ev in run_agent(str(pdf), claude_client=client, extract_vlm_callable=vlm):
        events.append(ev.to_dict())
    dt = time.perf_counter() - t0
    m = agent_metrics(events)
    return {**m, "latency_ms": dt * 1000,
            "est_cost_usd": estimate_cost(n_extract_calls=1, n_agent_turns=m["steps"]),
            "trace_len": len(events)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true",
                    help="Use real Claude API for the extraction stage "
                         "(agent dispatch still uses mock scripted client)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    per_event = []
    for eid in EVENTS:
        print(f"\n=== Event {eid} ===")
        pdf = ROOT / "reports" / f"screening_report_event_{eid}.pdf"
        if not pdf.exists():
            render_report(eid, pdf)
        gt = ground_truth(eid)

        v1 = run_extract_variant(pdf, "v1", gt)
        v2 = run_extract_variant(pdf, "v2", gt)
        ag = run_agent_once(pdf, eid)

        for tag, row in (("V1", v1), ("V2", v2)):
            print(f"  {tag}  acc={row.get('cell_accuracy', 0):.3f}  "
                  f"F1={row.get('structure_f1', 0):.3f}  "
                  f"cal_mae={row.get('calibration_mae') or float('nan'):.3f}  "
                  f"lat={row['latency_ms']:.1f} ms")
        print(f"  AGENT  steps={ag['steps']}  decision={ag['decision']}  "
              f"cost~${ag['est_cost_usd']:.3f}  lat={ag['latency_ms']:.1f} ms")

        per_event.append({"event_id": eid, "v1": v1, "v2": v2, "agent": ag})

    # Aggregate
    def mean(key, rows):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else None

    v1_rows = [e["v1"] for e in per_event]
    v2_rows = [e["v2"] for e in per_event]
    ag_rows = [e["agent"] for e in per_event]

    summary = {
        "events": EVENTS,
        "v1": {
            "mean_cell_accuracy": mean("cell_accuracy", v1_rows),
            "mean_structure_f1":  mean("structure_f1", v1_rows),
            "mean_calibration_mae": mean("calibration_mae", v1_rows),
            "mean_latency_ms":    mean("latency_ms", v1_rows),
        },
        "v2": {
            "mean_cell_accuracy": mean("cell_accuracy", v2_rows),
            "mean_structure_f1":  mean("structure_f1", v2_rows),
            "mean_calibration_mae": mean("calibration_mae", v2_rows),
            "mean_latency_ms":    mean("latency_ms", v2_rows),
        },
        "lift_v2_over_v1_pct": (
            (mean("cell_accuracy", v2_rows) - mean("cell_accuracy", v1_rows))
            / mean("cell_accuracy", v1_rows) * 100
            if mean("cell_accuracy", v1_rows) else None
        ),
        "agent": {
            "success_rate": sum(1 for r in ag_rows if r["decision"] in {"maneuver", "no_maneuver"}) / len(ag_rows),
            "mean_steps":   mean("steps", ag_rows),
            "mean_latency_ms": mean("latency_ms", ag_rows),
            "mean_cost_usd":   mean("est_cost_usd", ag_rows),
            "decisions": [r["decision"] for r in ag_rows],
        },
        "targets": {
            "cell_accuracy": 0.90, "structure_f1": 0.85,
            "agent_success": 1.0, "mean_steps": 6,
            "mean_cost_usd": 0.20, "mean_latency_s": 30,
        },
    }

    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    (OUT / "per_event.json").write_text(json.dumps(per_event, indent=2, default=str))

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    labels = ["V1 (zero-shot)", "V2 (few-shot)"]
    colors = ["#c06050", "#3a8050"]

    axes[0].bar(labels, [summary["v1"]["mean_cell_accuracy"], summary["v2"]["mean_cell_accuracy"]],
                color=colors)
    axes[0].set_title("Mean cell accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].axhline(0.9, ls="--", color="grey", lw=0.7)

    axes[1].bar(labels, [summary["v1"]["mean_structure_f1"], summary["v2"]["mean_structure_f1"]],
                color=colors)
    axes[1].set_title("Mean structure F1")
    axes[1].set_ylim(0, 1)
    axes[1].axhline(0.85, ls="--", color="grey", lw=0.7)

    axes[2].bar(labels, [summary["v1"]["mean_calibration_mae"] or 0,
                         summary["v2"]["mean_calibration_mae"] or 0],
                color=colors)
    axes[2].set_title("Calibration MAE (lower better)")
    axes[2].set_ylim(0, 0.5)

    fig.suptitle("Extraction ablation — V1 vs V2")
    fig.tight_layout()
    fig.savefig(OUT / "v1_vs_v2.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nWrote {OUT / 'metrics.json'}")
    print(f"Wrote {OUT / 'per_event.json'}")
    print(f"Wrote {OUT / 'v1_vs_v2.png'}")
    lift = summary["lift_v2_over_v1_pct"]
    if lift is not None:
        print(f"\nV2 cell-accuracy lift over V1: {lift:+.1f}%")


if __name__ == "__main__":
    main()
