"""Offline unit tests for the ReAct agent loop.

We stub the Anthropic client with a scripted responder that plays back a
pre-programmed sequence of tool calls. Each scenario exercises a different
guardrail: happy path, disallowed-tool, low-confidence re-prompt, max-iter
escalation, and failing-tool escalation.
"""
from __future__ import annotations
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from agent.loop import run_agent, MAX_ITERATIONS


# ---------------------------------------------------------------------------
# Fake Anthropic client
# ---------------------------------------------------------------------------
class _Block(types.SimpleNamespace):
    pass


class _Resp(types.SimpleNamespace):
    pass


class FakeClient:
    def __init__(self, scripted_turns):
        """scripted_turns: list of list-of-blocks. Each element is one assistant
        turn's output. Each block is a dict; we convert to SimpleNamespace."""
        self.turns = scripted_turns
        self.i = 0
        self.messages_seen = []
        self.messages = self                                                 # mimic client.messages.create

    def create(self, *, model, max_tokens, system, tools, messages):
        self.messages_seen.append(messages)
        if self.i >= len(self.turns):
            # default no-op turn
            blocks = [_Block(type="text", text="(no more scripted turns)")]
        else:
            blocks = [self._mk_block(b) for b in self.turns[self.i]]
        self.i += 1
        return _Resp(content=blocks, stop_reason="tool_use")

    @staticmethod
    def _mk_block(d):
        if d["type"] == "text":
            return _Block(type="text", text=d["text"])
        if d["type"] == "tool_use":
            return _Block(type="tool_use", id=d["id"], name=d["name"], input=d["input"])
        raise ValueError(d)


def _check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if (detail and not cond) else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")


# ---------------------------------------------------------------------------
def test_happy_path():
    """Extract (high-confidence) -> log_decision. Two turns. Loop should stop."""
    # Stub extractor to return high confidence.
    fake_extract = {"ok": True, "data": {"event_id": 1951, "_confidence": {"event_id": 0.99}},
                    "error": None, "confidence": 0.95}

    def exec_tool(name, args):
        if name == "extract_screening_report":
            return fake_extract
        if name == "log_decision":
            return {"ok": True, "data": {"checkpoint_path": "x.json",
                                         "summary": args["summary"]}, "error": None, "confidence": 1.0}
        raise RuntimeError(f"unexpected tool {name}")

    scripted = [
        [{"type": "text", "text": "Thought: extract first."},
         {"type": "tool_use", "id": "t1", "name": "extract_screening_report",
          "input": {"image_path": "x.pdf", "prompt_variant": "v2"}}],
        [{"type": "text", "text": "Thought: catalogued looks ok; skipping flux for this unit test."},
         {"type": "tool_use", "id": "t2", "name": "log_decision",
          "input": {"summary": {"event_id": 1951, "decision": "no_maneuver",
                                "rationale": "unit test happy path"}}}],
    ]

    events = list(run_agent("x.pdf", claude_client=FakeClient(scripted),
                            tool_executor=exec_tool))
    final = events[-1]
    _check("happy path final event", final.kind == "final")
    _check("happy path ok", final.payload["ok"])
    _check("halt reason is log_decision", "log_decision" in final.payload["halt_reason"])
    _check("iterations == 2", final.payload["iterations"] == 2, str(final.payload["iterations"]))


def test_disallowed_tool_is_rejected():
    scripted = [
        [{"type": "tool_use", "id": "t1", "name": "format_hard_drive", "input": {}}],
        [{"type": "tool_use", "id": "t2", "name": "log_decision",
          "input": {"summary": {"decision": "no_maneuver", "reason": "lol"}}}],
    ]
    events = list(run_agent("x.pdf", claude_client=FakeClient(scripted),
                            tool_executor=lambda n, a: {"ok": True, "data": {}, "error": None, "confidence": 1.0}))
    errors = [e for e in events if e.kind == "error"]
    _check("disallowed tool produced error event", any("disallowed" in e.payload["detail"] for e in errors))


def test_low_confidence_triggers_reprompt():
    """First extract returns conf 0.4 -> agent must see a re-prompt; then a
    re-extract with conf 0.9 -> proceed."""
    calls = []

    def exec_tool(name, args):
        calls.append(name)
        if name == "extract_screening_report":
            if calls.count("extract_screening_report") == 1:
                return {"ok": True, "data": {}, "error": None, "confidence": 0.4}
            return {"ok": True, "data": {}, "error": None, "confidence": 0.9}
        if name == "log_decision":
            return {"ok": True, "data": {"summary": args["summary"]}, "error": None, "confidence": 1.0}
        raise RuntimeError(name)

    scripted = [
        [{"type": "tool_use", "id": "t1", "name": "extract_screening_report",
          "input": {"image_path": "x.pdf"}}],
        [{"type": "tool_use", "id": "t2", "name": "extract_screening_report",
          "input": {"image_path": "x.pdf"}}],
        [{"type": "tool_use", "id": "t3", "name": "log_decision",
          "input": {"summary": {"decision": "no_maneuver"}}}],
    ]
    events = list(run_agent("x.pdf", claude_client=FakeClient(scripted),
                            tool_executor=exec_tool))
    gate_hits = [e for e in events if e.kind == "error" and "confidence gate" in e.payload.get("detail", "")]
    _check("confidence gate fired on first extract", len(gate_hits) == 1)
    _check("final ok",              events[-1].kind == "final" and events[-1].payload["ok"])


def test_max_iterations_escalates():
    # Scripted assistant keeps calling compute_pc forever, never log_decision.
    loop_turn = [
        {"type": "tool_use", "id": "t", "name": "compute_pc",
         "input": {
             "relative_position_rtn_m": [0, 100, 0], "relative_velocity_rtn_m_s": [0, -1000, 0],
             "cov_primary_pos_3x3": [[1,0,0],[0,1,0],[0,0,1]],
             "cov_secondary_pos_3x3": [[1,0,0],[0,1,0],[0,0,1]],
         }},
    ]
    scripted = [loop_turn for _ in range(MAX_ITERATIONS + 2)]
    # Replace id in each scripted turn so they are distinct (not required, but tidy).
    for i, turn in enumerate(scripted):
        turn[0] = {**turn[0], "id": f"t{i}"}

    events = list(run_agent("x.pdf", claude_client=FakeClient(scripted),
                            tool_executor=lambda n, a: {"ok": True, "data": {"pc": 1e-6},
                                                        "error": None, "confidence": 0.9}))
    final = events[-1]
    _check("escalates on max iterations",
           "max iterations" in final.payload["halt_reason"])
    _check("decision payload is escalation",
           final.payload["decision"]["summary"]["decision"] == "escalate_to_human")


def test_repeated_tool_failure_escalates():
    def exec_tool(name, args):
        return {"ok": False, "data": None, "error": "synthetic", "confidence": None}

    scripted = [[{"type": "tool_use", "id": f"t{i}", "name": "compute_pc",
                  "input": {"relative_position_rtn_m": [0,0,0], "relative_velocity_rtn_m_s": [0,-1,0],
                            "cov_primary_pos_3x3":[[1,0,0],[0,1,0],[0,0,1]],
                            "cov_secondary_pos_3x3":[[1,0,0],[0,1,0],[0,0,1]]}}]
                for i in range(5)]
    events = list(run_agent("x.pdf", claude_client=FakeClient(scripted), tool_executor=exec_tool))
    final = events[-1]
    _check("escalates on repeated tool failure",
           "failed" in final.payload["halt_reason"])


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"Running {len(tests)} agent tests")
    for t in tests:
        print(f"- {t.__name__}")
        t()
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
