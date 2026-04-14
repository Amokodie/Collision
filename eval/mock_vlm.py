"""Deterministic mock VLMs for V1 and V2.

V2 returns the exact ground truth (what a strong few-shot prompt approaches).
V1 simulates zero-shot degradation — specifically the Session-10 failure modes
listed on slide 25: rounded numerics, dropped fields, noisy unit conversion,
weaker confidence calibration.
"""
from __future__ import annotations
import copy
import json
import random


def v2_payload(ground_truth: dict, conf_base: float = 0.95) -> str:
    """Few-shot: well-formed extraction matching ground truth."""
    payload = copy.deepcopy(ground_truth)
    payload["_confidence"] = {
        "event_id": 0.99, "time_to_tca_days": 0.98,
        "miss_distance_m": 0.97, "pc": 0.96, "risk_log10": 0.96,
        "relative_speed_m_s": 0.95, "secondary_object_type": 0.99,
        "relative_position_rtn_m": 0.93, "relative_velocity_rtn_m_s": 0.92,
        "primary.sma_km": 0.95, "secondary.sma_km": 0.94,
        "geometry.bplane_miss_magnitude_m": 0.90,
        "disclaimer_present": 0.99,
    }
    return json.dumps(payload)


def v1_payload(ground_truth: dict, seed: int = 0) -> str:
    """Zero-shot: realistic degradation.

      - miss_distance rounded to nearest 10 m
      - pc truncated to 2 sig figs (rounding error)
      - primary SMA rounded to 1 km
      - OD weighted_rms dropped (set None)
      - relative_position components nudged 5% (reading error)
      - confidence values overconfident and poorly calibrated
    """
    rng = random.Random(seed)
    p = copy.deepcopy(ground_truth)

    p["miss_distance_m"] = round(p["miss_distance_m"] / 10.0) * 10.0
    pc = p["pc"]
    p["pc"] = float(f"{pc:.2g}")
    p["primary"]["sma_km"] = round(p["primary"]["sma_km"])
    p["primary"]["weighted_rms"] = None
    p["relative_position_rtn_m"] = [x * (1 + rng.uniform(-0.05, 0.05))
                                     for x in p["relative_position_rtn_m"]]

    # Flat, overconfident — miscalibrated.
    p["_confidence"] = {
        "event_id": 0.99, "time_to_tca_days": 0.90,
        "miss_distance_m": 0.95,   # claims 0.95 but rounded -> wrong
        "pc": 0.93,
        "risk_log10": 0.90,
        "relative_speed_m_s": 0.92, "secondary_object_type": 0.97,
        "relative_position_rtn_m": 0.90,  # claims 0.90 but 5% error
        "relative_velocity_rtn_m_s": 0.88,
        "primary.sma_km": 0.88,
        "geometry.bplane_miss_magnitude_m": 0.85,
        "disclaimer_present": 0.95,
    }
    return json.dumps(p)


def make_vlm_callable(variant: str, ground_truth: dict, seed: int = 0):
    """Return a (image_bytes, mime, system, user) -> str callable."""
    if variant == "v2":
        return lambda *_: v2_payload(ground_truth)
    if variant == "v1":
        return lambda *_: v1_payload(ground_truth, seed=seed)
    raise ValueError(variant)
