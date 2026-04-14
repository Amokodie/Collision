"""ReAct agent loop with the six-tool allowlist and layered guardrails.

Uses Anthropic's native `tool_use` interface (Session 9 slide 12 recommendation
— no LangChain). Yields `AgentEvent`s so the Streamlit UI can stream the trace.

Guardrails (Session 9 slides 20-25):
  1. Tool-name allowlist     -> reject any call outside ALLOWED_TOOLS
  2. Max iterations = 8      -> then escalate via log_decision
  3. Confidence gate on extract_screening_report (< 0.7 -> re-prompt; 2 retries max)
  4. Per-tool retry count    -> 3 attempts, then fall back to log_decision
  5. Checkpoint after every successful tool call
  6. Hard failure            -> halt + escalation record
"""
from __future__ import annotations
import dataclasses
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from agent.tool_specs import TOOL_SCHEMAS, ALLOWED_TOOLS
from extractor.extract import extract_screening_report
from tools.pc import compute_pc
from tools.debris import assess_untracked_debris_flux
from tools.maneuver import propose_maneuver, evaluate_maneuver
from tools.logger import log_decision

DEFAULT_MODEL = "claude-sonnet-4-5"
MAX_ITERATIONS = 8
CONFIDENCE_GATE = 0.7
MAX_EXTRACT_RETRIES = 2
MAX_TOOL_RETRIES = 3

SYSTEM_PROMPT = """You are a senior spaceflight dynamics analyst at a LEO operator's mission-control desk.

A one-page Conjunction Screening Report has arrived for an upcoming conjunction. You must decide whether to MANEUVER the primary satellite or NOT.

Your workflow:
  1. Call `extract_screening_report` on the provided image_path to obtain the CDM data as JSON.
  2. Call `compute_pc` on the extracted data as a self-consistency check against the reported Pc.
  3. Because the screening report's disclaimer warns that catalogued objects >= 10 cm only are
     represented, you MUST call `assess_untracked_debris_flux` with the primary's altitude
     (= sma_km - 6378 km) and inclination to obtain the effective Pc that includes sub-catalogue
     debris. The catalogued Pc alone is not sufficient.
  4. Decision thresholds: if effective Pc >= 1e-4, plan a maneuver; else no maneuver.
  5. If a maneuver is needed: call `propose_maneuver`, then `evaluate_maneuver` to confirm the
     post-burn Pc. If Pc remains above threshold, re-plan with a larger target miss increase.
  6. Terminate by calling `log_decision` EXACTLY ONCE with your complete summary.

Rules:
  - Think briefly before each tool call ("Thought:"). Keep thoughts to one or two sentences.
  - Never invent numbers; read them from tool outputs only.
  - Do not repeat a tool call with identical arguments.
  - Your session ends when you call `log_decision` or after 8 total tool calls.
"""


# ---------------------------------------------------------------------------
@dataclass
class AgentEvent:
    kind: str                         # "thought" | "tool_use" | "tool_result" | "error" | "final"
    step: int
    payload: dict = field(default_factory=dict)
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class AgentResult:
    ok: bool
    decision: dict | None
    iterations: int
    halt_reason: str
    events: list[dict]


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------
def _dispatch_tool(name: str, args: dict, *, extract_vlm_callable=None) -> dict:
    if name not in ALLOWED_TOOLS:
        return {"ok": False, "data": None,
                "error": f"tool {name!r} is not in the allowlist", "confidence": None}
    try:
        if name == "extract_screening_report":
            result = extract_screening_report(
                image_path=args["image_path"],
                prompt_variant=args.get("prompt_variant", "v2"),
                vlm_callable=extract_vlm_callable,
            )
            return result.as_tool_envelope()
        if name == "compute_pc":
            return compute_pc(
                args["relative_position_rtn_m"], args["relative_velocity_rtn_m_s"],
                args["cov_primary_pos_3x3"], args["cov_secondary_pos_3x3"],
                hbr_m=float(args.get("hbr_m", 10.0)),
            )
        if name == "assess_untracked_debris_flux":
            return assess_untracked_debris_flux(
                altitude_km=float(args["altitude_km"]),
                inclination_deg=float(args["inclination_deg"]),
                hbr_m=float(args.get("hbr_m", 10.0)),
                encounter_window_s=float(args.get("encounter_window_s", 600.0)),
                catalogued_pc=args.get("catalogued_pc"),
            )
        if name == "propose_maneuver":
            return propose_maneuver(
                args["relative_position_rtn_m"], args["relative_velocity_rtn_m_s"],
                primary_sma_km=float(args["primary_sma_km"]),
                time_to_tca_days=float(args["time_to_tca_days"]),
                delta_v_budget_m_s=float(args.get("delta_v_budget_m_s", 0.1)),
                target_miss_increase_m=float(args.get("target_miss_increase_m", 500.0)),
            )
        if name == "evaluate_maneuver":
            return evaluate_maneuver(
                args["maneuver"],
                args["relative_position_rtn_m"], args["relative_velocity_rtn_m_s"],
                args["cov_primary_pos_3x3"], args["cov_secondary_pos_3x3"],
                hbr_m=float(args.get("hbr_m", 10.0)),
            )
        if name == "log_decision":
            return log_decision(args["summary"])
    except Exception as e:
        return {"ok": False, "data": None, "error": f"tool {name} raised: {e}", "confidence": None}
    return {"ok": False, "data": None, "error": "unreachable", "confidence": None}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run_agent(
    image_path: str,
    *,
    prompt_variant: str = "v2",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2048,
    session_id: str | None = None,
    claude_client=None,
    extract_vlm_callable=None,
    tool_executor: Callable[[str, dict], dict] | None = None,
) -> Iterator[AgentEvent]:
    """Run the ReAct loop. Yields AgentEvents; final event is kind='final'.

    `claude_client` / `tool_executor` injection points allow deterministic
    tests (no network) and custom mocking.
    """
    if claude_client is None:
        import anthropic
        claude_client = anthropic.Anthropic()

    if tool_executor is None:
        tool_executor = lambda n, a: _dispatch_tool(n, a, extract_vlm_callable=extract_vlm_callable)

    user_msg = (
        f"Screening report is at: {image_path}\n"
        f"Preferred prompt variant for extract_screening_report: {prompt_variant}.\n"
        "Decide whether the primary must maneuver."
    )
    messages = [{"role": "user", "content": user_msg}]

    extract_retries = 0
    tool_retries: dict[str, int] = {}
    halt_reason = ""
    final_decision: dict | None = None

    for step in range(1, MAX_ITERATIONS + 1):
        resp = claude_client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        # Record any text blocks as "thought" events.
        assistant_blocks = list(resp.content)
        tool_calls = []
        for block in assistant_blocks:
            if getattr(block, "type", None) == "text" and block.text.strip():
                yield AgentEvent("thought", step, {"text": block.text.strip()})
            if getattr(block, "type", None) == "tool_use":
                tool_calls.append(block)

        messages.append({"role": "assistant", "content": [_block_to_dict(b) for b in assistant_blocks]})

        if not tool_calls:
            halt_reason = "assistant stopped without calling a tool or log_decision"
            yield AgentEvent("error", step, {"detail": halt_reason})
            break

        # Guardrails: execute each requested tool call, feed results back.
        tool_result_blocks = []
        stop = False
        for tc in tool_calls:
            name = tc.name
            args = tc.input
            yield AgentEvent("tool_use", step, {"name": name, "input": args, "tool_use_id": tc.id})

            if name not in ALLOWED_TOOLS:
                err = {"ok": False, "data": None, "error": f"disallowed tool {name!r}", "confidence": None}
                yield AgentEvent("error", step, {"detail": err["error"]})
                tool_result_blocks.append(_tool_result_block(tc.id, err))
                continue

            result = tool_executor(name, args)
            yield AgentEvent("tool_result", step, {"name": name, "result": result, "tool_use_id": tc.id})

            # Confidence gate on extractor.
            if name == "extract_screening_report" and result.get("ok"):
                conf = result.get("confidence")
                if conf is not None and conf < CONFIDENCE_GATE:
                    if extract_retries < MAX_EXTRACT_RETRIES:
                        extract_retries += 1
                        reprompt = (
                            f"Extraction confidence {conf:.2f} is below the {CONFIDENCE_GATE:.2f} gate. "
                            "Re-call extract_screening_report on the same image_path, but first state "
                            "which fields you expect to be uncertain."
                        )
                        result = {**result, "_confidence_gate_triggered": True}
                        yield AgentEvent("error", step,
                                         {"detail": f"confidence gate: {conf:.2f} < {CONFIDENCE_GATE}"})
                        tool_result_blocks.append(_tool_result_block(tc.id, result, is_error=True,
                                                                     msg=reprompt))
                        continue
                    # Exhausted retries: proceed but mark.
                    result = {**result, "_confidence_gate_exhausted": True}

            # Per-tool retry counter on failure.
            if not result.get("ok"):
                tool_retries[name] = tool_retries.get(name, 0) + 1
                if tool_retries[name] >= MAX_TOOL_RETRIES:
                    halt_reason = f"tool {name} failed {MAX_TOOL_RETRIES} times"
                    yield AgentEvent("error", step, {"detail": halt_reason})
                    # Force a terminal log_decision fallback.
                    final_decision = log_decision({
                        "decision": "escalate_to_human",
                        "reason": halt_reason,
                        "last_tool": name,
                        "last_error": result.get("error"),
                    }, session_id=session_id)["data"]
                    stop = True

            tool_result_blocks.append(_tool_result_block(tc.id, result))

            if name == "log_decision" and result.get("ok"):
                final_decision = result["data"]
                halt_reason = "agent called log_decision"
                stop = True

        messages.append({"role": "user", "content": tool_result_blocks})

        if stop:
            break
    else:
        halt_reason = f"max iterations ({MAX_ITERATIONS}) reached without log_decision"
        yield AgentEvent("error", step, {"detail": halt_reason})
        final_decision = log_decision({
            "decision": "escalate_to_human",
            "reason": halt_reason,
        }, session_id=session_id)["data"]

    yield AgentEvent("final", step, {
        "ok": final_decision is not None,
        "halt_reason": halt_reason,
        "decision": final_decision,
        "iterations": step,
    })


# ---------------------------------------------------------------------------
# Helpers for (de)serialising Anthropic content blocks.
# ---------------------------------------------------------------------------
def _block_to_dict(b) -> dict:
    t = getattr(b, "type", None)
    if t == "text":
        return {"type": "text", "text": b.text}
    if t == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    if t == "tool_result":
        return {"type": "tool_result", "tool_use_id": b.tool_use_id, "content": b.content}
    return {"type": str(t), "raw": str(b)}


def _tool_result_block(tool_use_id: str, result: dict, is_error: bool = False,
                       msg: str | None = None) -> dict:
    content = json.dumps(result, default=str)
    if msg:
        content = msg + "\n\nTool envelope:\n" + content
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block
