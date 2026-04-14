"""Metric computations for extraction and agent performance.

Cell accuracy: fraction of numeric leaf-fields that match the ground truth
within a relative tolerance (default 1%). For |gt| < 1 we fall back to an
absolute tolerance.

Structure F1: precision/recall over the *set* of populated leaf-field paths
— penalises both missing fields and spurious extra fields.

Confidence calibration: for each field that has a confidence entry, compute
|confidence - correct|. Returns the mean absolute calibration error.
"""
from __future__ import annotations
from typing import Any


NUMERIC = (int, float)


def _walk(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dict/list into {path: leaf_value}. Skips the reserved
    `_confidence` subtree."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "_confidence":
                continue
            out.update(_walk(v, f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_walk(v, f"{prefix}{i}."))
    else:
        out[prefix.rstrip(".")] = obj
    return out


def _numeric_close(a: float, b: float, rtol: float = 0.01, atol: float = 1e-3) -> bool:
    if a == b:
        return True
    return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def cell_accuracy(extracted: dict, ground_truth: dict,
                  rtol: float = 0.01) -> dict:
    """Compare numeric leaf fields. Returns {accuracy, n_correct, n_total,
    per_field: {path: {ok, extracted, ground_truth}}}."""
    gt = _walk(ground_truth)
    ex = _walk(extracted)
    per_field = {}
    n_total = n_correct = 0
    for path, g in gt.items():
        if not isinstance(g, NUMERIC) or isinstance(g, bool):
            continue
        n_total += 1
        e = ex.get(path)
        ok = isinstance(e, NUMERIC) and _numeric_close(float(e), float(g), rtol)
        if ok:
            n_correct += 1
        per_field[path] = {"ok": ok, "extracted": e, "ground_truth": g}
    return {"accuracy": (n_correct / n_total) if n_total else 0.0,
            "n_correct": n_correct, "n_total": n_total,
            "per_field": per_field}


def structure_f1(extracted: dict, ground_truth: dict) -> dict:
    """Precision/recall/F1 over the set of populated leaf paths."""
    gt = {p for p, v in _walk(ground_truth).items() if v is not None}
    ex = {p for p, v in _walk(extracted).items() if v is not None}
    tp = len(gt & ex)
    fp = len(ex - gt)
    fn = len(gt - ex)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
            "missing_fields": sorted(gt - ex), "extra_fields": sorted(ex - gt)}


def confidence_calibration(extracted: dict, ground_truth: dict,
                           rtol: float = 0.01) -> dict:
    """For each field where the extractor supplied a confidence, compute
    |confidence - (1 if correct else 0)| and return the mean."""
    conf = extracted.get("_confidence") or {}
    gt = _walk(ground_truth)
    ex = _walk(extracted)
    errs: list[float] = []
    detail: dict[str, dict] = {}
    for path, c in conf.items():
        if not isinstance(c, NUMERIC):
            continue
        # _confidence keys may use dotted paths like "primary.sma_km".
        # Look for a matching gt path.
        key = path
        g = gt.get(key)
        e = ex.get(key)
        if g is None and isinstance(g, NUMERIC) is False:
            # try first matching prefix
            for gk in gt:
                if gk.startswith(key):
                    g = gt[gk]; e = ex.get(gk); break
        if not isinstance(g, NUMERIC) or isinstance(g, bool):
            continue
        correct = int(isinstance(e, NUMERIC) and _numeric_close(float(e), float(g), rtol))
        err = abs(float(c) - correct)
        errs.append(err)
        detail[path] = {"confidence": float(c), "correct": bool(correct), "abs_error": err}
    return {"mean_abs_calibration_error": (sum(errs) / len(errs)) if errs else None,
            "n_fields_with_confidence": len(errs),
            "per_field": detail}


def agent_metrics(events: list[dict]) -> dict:
    """Extract per-run stats from an agent-trace log."""
    tool_uses = [e for e in events if e["kind"] == "tool_use"]
    thoughts = [e for e in events if e["kind"] == "thought"]
    errors = [e for e in events if e["kind"] == "error"]
    final = next((e for e in events if e["kind"] == "final"), {})
    return {
        "steps": len(tool_uses),
        "thoughts": len(thoughts),
        "errors": len(errors),
        "iterations": final.get("payload", {}).get("iterations"),
        "halt_reason": final.get("payload", {}).get("halt_reason"),
        "decision": (final.get("payload", {}).get("decision") or {}).get("summary", {}).get("decision"),
    }


# Session 10 slide 23 approximate pricing, as of 2025:
#   Claude Sonnet 4.5 — input $3/M tok, output $15/M tok
#   image ~ 1000 tokens
PRICE_INPUT_PER_MTOK = 3.00
PRICE_OUTPUT_PER_MTOK = 15.00


def estimate_cost(n_extract_calls: int, n_agent_turns: int,
                  avg_prompt_tokens: int = 2500,
                  avg_output_tokens: int = 500,
                  image_tokens: int = 1000) -> float:
    """USD estimate for one end-to-end run (extract + agent loop).
    Uses the Session 10 slide-23 pricing table."""
    in_tok = n_extract_calls * (avg_prompt_tokens + image_tokens) + n_agent_turns * avg_prompt_tokens
    out_tok = (n_extract_calls + n_agent_turns) * avg_output_tokens
    return (in_tok / 1e6) * PRICE_INPUT_PER_MTOK + (out_tok / 1e6) * PRICE_OUTPUT_PER_MTOK
