"""Unit tests for the extractor. No network calls — the VLM is stubbed via
the `vlm_callable` hook so these run offline in CI.

Run:
    py -3.11 -m pytest tests/test_extractor.py -q
or  py -3.11 tests/test_extractor.py
"""
from __future__ import annotations
import copy
import json
import sys
from pathlib import Path

# Support running as plain script or under pytest.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from extractor.extract import (
    extract_screening_report, _parse_json, _validate, _overall_confidence,
)
from extractor.prompts import PROMPTS, v1_user, v2_user


# A minimal, valid payload matching schemas/screening_report.schema.json.
GOOD = {
    "event_id": 1951,
    "mission_id": "4",
    "time_to_tca_days": 0.175,
    "miss_distance_m": 24.0,
    "pc": 4.45e-4,
    "risk_log10": -3.352,
    "relative_speed_m_s": 11980.0,
    "secondary_object_type": "DEBRIS",
    "relative_position_rtn_m": [-24.50, -3.07, 2.20],
    "relative_velocity_rtn_m_s": [-9.80, -9649.40, -7101.50],
    "primary": {
        "sma_km": 7194.046, "ecc": 0.00264, "inc_deg": 98.620,
        "sigma_r_m": 3.98, "sigma_t_m": 19.28, "sigma_n_m": 5.40,
        "sigma_rdot_m_s": 0.02, "sigma_tdot_m_s": 0.0, "sigma_ndot_m_s": 0.01,
        "obs_used": 195, "weighted_rms": 1.244,
    },
    "secondary": {
        "sma_km": 7229.138, "ecc": 0.00256, "inc_deg": 98.887,
        "sigma_r_m": 60.72, "sigma_t_m": 306.68, "sigma_n_m": 191.83,
        "sigma_rdot_m_s": 0.31, "sigma_tdot_m_s": 0.06, "sigma_ndot_m_s": 0.30,
        "obs_used": 36, "weighted_rms": 2.460,
    },
    "geometry": {
        "bplane_miss_magnitude_m": 24.6,
        "combined_sigma_major_m": 174.0,
        "combined_sigma_minor_m": 10.0,
        "hbr_m": 10.0,
    },
    "disclaimer_present": True,
    "_confidence": {
        "event_id": 0.99, "time_to_tca_days": 0.98,
        "miss_distance_m": 0.97, "pc": 0.96, "risk_log10": 0.96,
        "relative_speed_m_s": 0.95, "secondary_object_type": 0.99,
        "relative_position_rtn_m": 0.93, "relative_velocity_rtn_m_s": 0.92,
        "geometry.bplane_miss_magnitude_m": 0.90,
        "disclaimer_present": 0.99,
    },
}


def _check(name: str, cond: bool, detail: str = "") -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  — {detail}" if (detail and not cond) else ""))
    if not cond:
        raise AssertionError(name + ": " + detail)


def test_schema_accepts_good_payload():
    errs = _validate(GOOD)
    _check("schema accepts good payload", errs == [], "; ".join(errs))


def test_schema_rejects_missing_field():
    bad = copy.deepcopy(GOOD)
    del bad["miss_distance_m"]
    errs = _validate(bad)
    _check("schema rejects missing miss_distance_m", len(errs) >= 1)


def test_schema_rejects_bad_enum():
    bad = copy.deepcopy(GOOD)
    bad["secondary_object_type"] = "ALIEN"
    errs = _validate(bad)
    _check("schema rejects bad secondary_object_type", any("secondary_object_type" in e for e in errs))


def test_schema_rejects_out_of_range_pc():
    bad = copy.deepcopy(GOOD)
    bad["pc"] = 2.5
    errs = _validate(bad)
    _check("schema rejects pc > 1", any("pc" in e for e in errs))


def test_overall_confidence_is_min():
    c = _overall_confidence(GOOD)
    _check("overall confidence is the min over per-field", abs(c - 0.90) < 1e-9, f"got {c}")


def test_parse_json_handles_code_fence():
    wrapped = "```json\n" + json.dumps({"x": 1}) + "\n```"
    _check("_parse_json strips ```json fences", _parse_json(wrapped) == {"x": 1})


def test_parse_json_handles_surrounding_prose():
    payload = "Here is the extraction:\n" + json.dumps({"y": 2}) + "\nDone."
    _check("_parse_json tolerates surrounding prose", _parse_json(payload) == {"y": 2})


def test_prompts_mention_schema_and_confidence():
    for variant, builder in (("v1", v1_user), ("v2", v2_user)):
        txt = builder()
        _check(f"{variant}: references JSON Schema", "json-schema.org" in txt or "JSON Schema" in txt)
        _check(f"{variant}: demands _confidence",   "_confidence" in txt)
        _check(f"{variant}: demands strict JSON",   "JSON" in txt)


def test_prompts_distinct():
    _check("v1 and v2 differ", PROMPTS["v1"]["user"]() != PROMPTS["v2"]["user"]())
    _check("v2 contains worked example", "Worked example" in PROMPTS["v2"]["user"]())


def test_extract_with_stubbed_vlm_returns_validated_data():
    """End-to-end extractor call using a stub VLM. Uses a real rendered PDF as
    input so the image-prep path is also exercised."""
    pdf = ROOT / "reports" / "screening_report_event_1951.pdf"
    _check("test-input PDF exists", pdf.exists(), str(pdf))

    captured = {}

    def stub(image_bytes, mime, system, user):
        captured["bytes_len"] = len(image_bytes)
        captured["mime"] = mime
        captured["system_prefix"] = system[:40]
        return json.dumps(GOOD)

    res = extract_screening_report(pdf, prompt_variant="v2", vlm_callable=stub)
    _check("extract ok", res.ok, res.error or "")
    _check("extract has data", res.data is not None)
    _check("extract data validates", _validate(res.data) == [])
    _check("mime is image/png",  captured["mime"] == "image/png")
    _check("image bytes non-empty", captured["bytes_len"] > 0)
    _check("prompt variant recorded", res.prompt_variant == "v2")


def test_extract_rejects_bad_model_output():
    pdf = ROOT / "reports" / "screening_report_event_1951.pdf"
    bad = copy.deepcopy(GOOD)
    bad["pc"] = 99.0
    res = extract_screening_report(
        pdf, prompt_variant="v2",
        vlm_callable=lambda *_: json.dumps(bad),
    )
    _check("bad output rejected by schema", not res.ok)
    _check("error mentions schema",        res.error and "schema" in res.error.lower())


def test_extract_rejects_non_json():
    pdf = ROOT / "reports" / "screening_report_event_1951.pdf"
    res = extract_screening_report(
        pdf, prompt_variant="v1",
        vlm_callable=lambda *_: "I'm sorry, I cannot extract this.",
    )
    _check("non-JSON reply rejected", not res.ok)


def test_extract_handles_image_missing():
    res = extract_screening_report("does_not_exist.pdf", prompt_variant="v2",
                                   vlm_callable=lambda *_: json.dumps(GOOD))
    _check("missing image surfaces error", not res.ok)
    _check("error mentions image prep",    res.error and "image prep" in res.error.lower())


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"Running {len(tests)} extractor tests")
    for t in tests:
        print(f"- {t.__name__}")
        t()
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
