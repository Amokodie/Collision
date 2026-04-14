from .loop import run_agent, AgentEvent

# Keep package import resilient across deploy caches / partial upgrades where
# AgentResult may be missing or moved.
try:
    from .loop import AgentResult
except Exception:  # pragma: no cover - defensive export fallback
    AgentResult = None

__all__ = ["run_agent", "AgentEvent", "AgentResult"]
