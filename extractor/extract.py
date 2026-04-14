"""`extract_screening_report` — Tool #1 of the six-tool agent layer.

Wraps a Claude Sonnet 4.5 vision call, validates the returned JSON against the
canonical schema, and returns the standard tool envelope
`{ok, data, error, confidence}` used by every tool in this project.

Supports two prompt variants ("v1" zero-shot, "v2" few-shot) for the Session 10
ablation. Accepts either a PDF (first page is rasterised) or a PNG/JPG path.

Offline-safe: if `ANTHROPIC_API_KEY` is unset, the caller must supply a
`vlm_callable` so unit tests and the guardrail harness can run without real API
access.
"""
from __future__ import annotations
import base64
import dataclasses
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import jsonschema

from extractor.prompts import PROMPTS

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "screening_report.schema.json"
_SCHEMA = json.loads(SCHEMA_PATH.read_text())
_VALIDATOR = jsonschema.Draft202012Validator(_SCHEMA)

DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_MAX_TOKENS = 4096


@dataclass
class ExtractionResult:
    ok: bool
    data: dict | None
    error: str | None
    confidence: float | None           # overall = min over per-field confidences
    prompt_variant: str
    raw_text: str | None = None

    def as_tool_envelope(self) -> dict:
        """Canonical {ok, data, error, confidence} envelope."""
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "confidence": self.confidence,
        }


# ---------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------
def _prepare_image_bytes(image_path: str | Path, dpi: int = 200) -> tuple[bytes, str]:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(p)
    suf = p.suffix.lower()
    if suf == ".pdf":
        try:
            import pypdfium2 as pdfium
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "PDF support requires pypdfium2. Install dependencies from requirements.txt "
                "or provide PNG/JPG input."
            ) from e
        doc = pdfium.PdfDocument(str(p))
        page = doc[0]
        img = page.render(scale=dpi / 72.0).to_pil()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img.save(tmp.name, format="PNG")
            return Path(tmp.name).read_bytes(), "image/png"
    if suf in (".png",):
        return p.read_bytes(), "image/png"
    if suf in (".jpg", ".jpeg"):
        return p.read_bytes(), "image/jpeg"
    raise ValueError(f"Unsupported image type: {suf}")


# ---------------------------------------------------------------------------
# VLM call
# ---------------------------------------------------------------------------
def _call_claude(image_bytes: bytes, mime: str, system: str, user: str,
                 model: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": mime,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }},
                {"type": "text", "text": user},
            ],
        }],
    )
    parts = [b.text for b in msg.content if b.type == "text"]
    return "\n".join(parts).strip()


# ---------------------------------------------------------------------------
# JSON extraction / validation
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

def _parse_json(text: str) -> dict:
    """Parse a JSON object out of the model's reply. Tolerates one code fence."""
    text = text.strip()
    if text.startswith("```"):
        m = _FENCE_RE.search(text)
        if m:
            text = m.group(1)
    if not text.startswith("{"):
        # Grab the first {...} block anywhere in the text.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in response")
        text = text[start:end + 1]
    return json.loads(text)


def _validate(obj: dict) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in _VALIDATOR.iter_errors(obj)]


def _overall_confidence(obj: dict) -> float | None:
    conf = obj.get("_confidence") or {}
    vals = [v for v in conf.values() if isinstance(v, (int, float))]
    return min(vals) if vals else None


# ---------------------------------------------------------------------------
# Public tool
# ---------------------------------------------------------------------------
def extract_screening_report(
    image_path: str | Path,
    prompt_variant: Literal["v1", "v2"] = "v2",
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    vlm_callable: Callable[[bytes, str, str, str], str] | None = None,
) -> ExtractionResult:
    """Extract structured JSON from a screening-report image.

    Parameters
    ----------
    image_path : PDF / PNG / JPG path of the report.
    prompt_variant : "v1" (zero-shot) or "v2" (few-shot). Default v2.
    vlm_callable : optional (image_bytes, mime, system, user) -> str. If
        supplied, used instead of the real Claude client. Used for tests.
    """
    if prompt_variant not in PROMPTS:
        return ExtractionResult(False, None, f"unknown prompt variant {prompt_variant!r}",
                                None, prompt_variant)

    try:
        image_bytes, mime = _prepare_image_bytes(image_path)
    except Exception as e:
        return ExtractionResult(False, None, f"image prep failed: {e}", None, prompt_variant)

    cfg = PROMPTS[prompt_variant]
    system = cfg["system"]
    user = cfg["user"]()

    try:
        if vlm_callable is not None:
            raw = vlm_callable(image_bytes, mime, system, user)
        else:
            raw = _call_claude(image_bytes, mime, system, user, model, max_tokens)
    except Exception as e:
        return ExtractionResult(False, None, f"VLM call failed: {e}", None, prompt_variant)

    try:
        obj = _parse_json(raw)
    except Exception as e:
        return ExtractionResult(False, None, f"JSON parse failed: {e}",
                                None, prompt_variant, raw_text=raw)

    errors = _validate(obj)
    if errors:
        return ExtractionResult(False, None, "schema validation failed: " + "; ".join(errors),
                                None, prompt_variant, raw_text=raw)

    return ExtractionResult(True, obj, None, _overall_confidence(obj),
                            prompt_variant, raw_text=raw)


if __name__ == "__main__":
    # Smoke test: needs ANTHROPIC_API_KEY.
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "reports/screening_report_event_1951.pdf"
    variant = sys.argv[2] if len(sys.argv) > 2 else "v2"
    res = extract_screening_report(path, prompt_variant=variant)
    print(json.dumps(dataclasses.asdict(res), indent=2, default=str)[:2000])
