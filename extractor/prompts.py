"""V1 (zero-shot) and V2 (few-shot) prompts for the screening-report VLM extractor.

Both prompts target the JSON schema in schemas/screening_report.schema.json and
require per-field confidence. Session 10 slide 18 pattern: measure V1 vs V2 on
the three test events. The V2 prompt includes one complete worked example
sourced from a synthetic CDM so no real test event is leaked.
"""
from __future__ import annotations
import json
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "screening_report.schema.json"


def _schema_text() -> str:
    return json.dumps(json.loads(SCHEMA_PATH.read_text()), indent=2)


# ---------------------------------------------------------------------------
# V1 — Zero-shot
# ---------------------------------------------------------------------------
V1_SYSTEM = (
    "You are a precise engineering-document extractor. You read one-page "
    "Conjunction Screening Reports issued for LEO satellite conjunctions "
    "with catalogued debris or unknown objects, and you return the data as "
    "strict JSON that conforms to a given schema. You never invent numbers: "
    "if a value is unreadable, set its confidence below 0.8 and copy the "
    "on-page value as faithfully as you can."
)

V1_USER_TEMPLATE = """Extract every data field visible in the attached Conjunction Screening Report.

Return ONE JSON object and nothing else — no prose, no code fences.

The JSON must validate against this JSON Schema:

```json
{schema}
```

Rules:
1. Use the exact units and signs printed on the page (metres, seconds, degrees, m/s, km, days).
2. `pc` is a probability in [0, 1]. If the page shows a value like "4.45e-04",
   return `4.45e-4` — not the log10.
3. `risk_log10 = log10(pc)`; both must be present.
4. `relative_position_rtn_m` and `relative_velocity_rtn_m_s` are [R, T, N] arrays.
5. Sigmas are standard deviations (not variances). Use the diagonal values only.
6. `secondary_object_type` must be one of: DEBRIS, UNKNOWN, PAYLOAD, ROCKET_BODY.
7. `disclaimer_present`: true if the footer contains the phrase
   "Catalogued objects >= 10 cm only" (or a Unicode-equivalent).
8. Include a `_confidence` object with a value in [0,1] for every numeric top-level field.
   If any digit is blurred or ambiguous, drop the confidence below 0.8.
"""


def v1_user() -> str:
    return V1_USER_TEMPLATE.format(schema=_schema_text())


# ---------------------------------------------------------------------------
# V2 — Few-shot (one worked example)
# ---------------------------------------------------------------------------
V2_SYSTEM = V1_SYSTEM

# Synthetic example (NOT one of the three real test events). Realistic LEO
# values — 550 km sun-sync primary, DEBRIS secondary — so the model sees the
# target output shape and the confidence convention clearly.
_EXAMPLE_JSON = {
    "event_id": 9001,
    "mission_id": "E001",
    "time_to_tca_days": 3.250,
    "miss_distance_m": 212.0,
    "pc": 5.01e-5,
    "risk_log10": -4.300,
    "relative_speed_m_s": 14120.0,
    "secondary_object_type": "DEBRIS",
    "relative_position_rtn_m": [-18.4, 205.2, 52.7],
    "relative_velocity_rtn_m_s": [3.2, -14100.1, 710.5],
    "primary": {
        "sma_km": 6921.14, "ecc": 0.00112, "inc_deg": 97.782,
        "sigma_r_m": 5.4, "sigma_t_m": 27.1, "sigma_n_m": 4.8,
        "sigma_rdot_m_s": 0.018, "sigma_tdot_m_s": 0.005, "sigma_ndot_m_s": 0.006,
        "obs_used": 172, "weighted_rms": 1.214
    },
    "secondary": {
        "sma_km": 6920.87, "ecc": 0.00304, "inc_deg": 98.011,
        "sigma_r_m": 58.2, "sigma_t_m": 411.6, "sigma_n_m": 72.4,
        "sigma_rdot_m_s": 0.29, "sigma_tdot_m_s": 0.062, "sigma_ndot_m_s": 0.28,
        "obs_used": 42, "weighted_rms": 2.38
    },
    "geometry": {
        "bplane_miss_magnitude_m": 211.6,
        "combined_sigma_major_m": 414.5,
        "combined_sigma_minor_m": 58.7,
        "hbr_m": 10.0
    },
    "disclaimer_present": True,
    "_confidence": {
        "event_id": 0.99, "time_to_tca_days": 0.99,
        "miss_distance_m": 0.97, "pc": 0.96, "risk_log10": 0.96,
        "relative_speed_m_s": 0.95, "secondary_object_type": 0.99,
        "relative_position_rtn_m": 0.93, "relative_velocity_rtn_m_s": 0.92,
        "primary.sma_km": 0.97, "secondary.sma_km": 0.95,
        "geometry.bplane_miss_magnitude_m": 0.90,
        "disclaimer_present": 0.99
    }
}

V2_USER_TEMPLATE = """You will extract data from a Conjunction Screening Report image.

Below is ONE worked example showing the exact output shape and the confidence
convention. Then I will give you the real report to extract.

Schema (strict):
```json
{schema}
```

Worked example output (synthetic, do NOT copy these values):
```json
{example}
```

Notes on the example:
- Every numeric top-level field has a `_confidence` entry in [0,1].
- Values that are small / blurry / derived from a plot legend (e.g. the
  `geometry.*` fields, which are read off the small caption under the
  B-plane plot) receive lower confidence (~0.9) than values read from the
  large header table (~0.97+).
- If any value is genuinely unreadable, set confidence < 0.8 so downstream
  guardrails can flag it.

Now extract the attached real Conjunction Screening Report. Return ONE JSON
object, matching the schema, with no surrounding prose or code fences.
"""


def v2_user() -> str:
    return V2_USER_TEMPLATE.format(
        schema=_schema_text(),
        example=json.dumps(_EXAMPLE_JSON, indent=2),
    )


PROMPTS = {
    "v1": {"system": V1_SYSTEM, "user": v1_user},
    "v2": {"system": V2_SYSTEM, "user": v2_user},
}
