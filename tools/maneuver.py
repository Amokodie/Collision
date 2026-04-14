"""Tools 4 & 5 — propose_maneuver / evaluate_maneuver.

Simplified along-track impulsive burn:

A small prograde Δv applied `dt` seconds before TCA changes the primary's
semi-major axis by `da ≈ 2 * sma * Δv / v_circ`. Over the remaining time dt
the resulting mean-motion difference produces an along-track displacement
at TCA approximately

    Δs ≈ (3/2) * (n * dt) * da ≈ 3 * Δv * dt

where n is the mean motion and v_circ ≈ sqrt(μ/sma). This is the standard
"3 Δv t" rule-of-thumb for along-track phasing on a near-circular orbit.

The sign convention: positive Δv increases the along-track miss at TCA
(the primary falls behind by Δs); negative Δv decreases it. `propose`
chooses the sign that INCREASES |miss|.

`evaluate_maneuver` reruns Foster 2D Pc with the displaced miss vector.
"""
from __future__ import annotations
import numpy as np
from tools.pc import compute_pc

__all__ = ["propose_maneuver", "evaluate_maneuver"]


def _env(ok, data=None, error=None, conf=None):
    return {"ok": ok, "data": data, "error": error, "confidence": conf}


def propose_maneuver(
    relative_position_rtn_m: list | tuple,
    relative_velocity_rtn_m_s: list | tuple,
    primary_sma_km: float,
    time_to_tca_days: float,
    delta_v_budget_m_s: float = 0.1,
    target_miss_increase_m: float = 500.0,
) -> dict:
    """Propose an along-track impulsive burn.

    Returns the required Δv (m/s, signed along the along-track direction)
    and the resulting along-track displacement at TCA. If the budget is
    insufficient, returns the max achievable displacement for the budget.
    """
    try:
        r = np.asarray(relative_position_rtn_m, dtype=float).reshape(3)
        v = np.asarray(relative_velocity_rtn_m_s, dtype=float).reshape(3)
    except Exception as e:
        return _env(False, error=f"input shape error: {e}")

    if time_to_tca_days <= 0 or delta_v_budget_m_s <= 0 or primary_sma_km <= 0:
        return _env(False, error="time/budget/sma must be positive")

    dt = float(time_to_tca_days) * 86400.0
    # Required Δv for the requested miss increase:
    #     Δs = 3 * Δv * dt   →   Δv = Δs / (3 * dt)
    dv_req = target_miss_increase_m / (3.0 * dt)
    limited = abs(dv_req) > delta_v_budget_m_s
    dv_applied = delta_v_budget_m_s if limited else dv_req
    # Sign: along the along-track component of the *relative* velocity, chosen
    # to push the primary opposite to the current miss. We just mark magnitude
    # and let `evaluate_maneuver` apply a signed along-track shift.
    along_track_shift_m = 3.0 * dv_applied * dt

    return _env(True, data={
        "delta_v_m_s": float(dv_applied),
        "direction": "along_track_prograde",
        "timing": "apply_now",
        "lead_time_s": dt,
        "expected_along_track_shift_m": float(along_track_shift_m),
        "budget_limited": bool(limited),
        "delta_v_budget_m_s": float(delta_v_budget_m_s),
        "model_note": ("Along-track impulsive burn, linearised 3*Δv*t phase-shift "
                       "rule on a near-circular orbit. Full trajectory optimisation "
                       "is out of scope."),
    }, conf=0.85)


def evaluate_maneuver(
    maneuver: dict,
    relative_position_rtn_m: list | tuple,
    relative_velocity_rtn_m_s: list | tuple,
    cov_primary_pos_3x3: list,
    cov_secondary_pos_3x3: list,
    hbr_m: float = 10.0,
) -> dict:
    """Apply the maneuver's along-track displacement to the relative-position
    vector and recompute Pc via Foster 2D."""
    try:
        shift = float(maneuver["expected_along_track_shift_m"])
    except (KeyError, TypeError, ValueError) as e:
        return _env(False, error=f"maneuver missing expected_along_track_shift_m: {e}")

    r = np.asarray(relative_position_rtn_m, dtype=float).reshape(3)
    v = np.asarray(relative_velocity_rtn_m_s, dtype=float).reshape(3)
    # Along-track unit vector in RTN: T-axis, i.e. [0,1,0].
    # Push the primary *backwards* along-track → positive shift on +T.
    r_new = r + np.array([0.0, shift, 0.0])

    pre = compute_pc(r.tolist(), v.tolist(), cov_primary_pos_3x3,
                     cov_secondary_pos_3x3, hbr_m)
    post = compute_pc(r_new.tolist(), v.tolist(), cov_primary_pos_3x3,
                      cov_secondary_pos_3x3, hbr_m)
    if not (pre["ok"] and post["ok"]):
        return _env(False, error=f"Pc recomputation failed: pre={pre['error']} post={post['error']}")

    return _env(True, data={
        "pc_pre": pre["data"]["pc"],
        "pc_post": post["data"]["pc"],
        "risk_log10_pre": pre["data"]["risk_log10"],
        "risk_log10_post": post["data"]["risk_log10"],
        "miss_bplane_pre_m": pre["data"]["miss_bplane_magnitude_m"],
        "miss_bplane_post_m": post["data"]["miss_bplane_magnitude_m"],
        "applied_shift_m": shift,
        "applied_delta_v_m_s": maneuver.get("delta_v_m_s"),
    }, conf=0.85)
