"""Load a single CDM row for a given event_id from the Kelvins CSVs.

Picks the *last* CDM (smallest time_to_tca) by default — that's the most
up-to-date screening snapshot for the event.

Also reconstructs the 6x6 RTN covariance matrix for each object from the
sigma + correlation-coefficient columns in the CSV, and verifies the result
by back-computing miss distance from the relative position vector.
"""
from __future__ import annotations
import csv
from pathlib import Path
import math
import numpy as np

BASE = Path(__file__).resolve().parent.parent / "kelvins_competition_data"
CSV_PATHS = [BASE / "test_data.csv", BASE / "test_data_private.csv"]

# Covariance layout in the CSV.
# Sigmas (diagonal of covariance): sigma_r, sigma_t, sigma_n, sigma_rdot, sigma_tdot, sigma_ndot
# Off-diagonal correlation coefficients (dimensionless), naming convention from Kelvins:
#   ct_r      = corr(t, r)
#   cn_r      = corr(n, r)
#   cn_t      = corr(n, t)
#   crdot_r   = corr(rdot, r)
#   crdot_t   = corr(rdot, t)
#   crdot_n   = corr(rdot, n)
#   ctdot_r   = corr(tdot, r)
#   ctdot_t   = corr(tdot, t)
#   ctdot_n   = corr(tdot, n)
#   ctdot_rdot= corr(tdot, rdot)
#   cndot_r   = corr(ndot, r)
#   cndot_t   = corr(ndot, t)
#   cndot_n   = corr(ndot, n)
#   cndot_rdot= corr(ndot, rdot)
#   cndot_tdot= corr(ndot, tdot)
SIGMA_COLS = ["sigma_r", "sigma_t", "sigma_n", "sigma_rdot", "sigma_tdot", "sigma_ndot"]
# Order matches SIGMA_COLS indices [r=0, t=1, n=2, rdot=3, tdot=4, ndot=5]
CORR_PAIRS = {
    "ct_r": (1, 0),
    "cn_r": (2, 0), "cn_t": (2, 1),
    "crdot_r": (3, 0), "crdot_t": (3, 1), "crdot_n": (3, 2),
    "ctdot_r": (4, 0), "ctdot_t": (4, 1), "ctdot_n": (4, 2), "ctdot_rdot": (4, 3),
    "cndot_r": (5, 0), "cndot_t": (5, 1), "cndot_n": (5, 2),
    "cndot_rdot": (5, 3), "cndot_tdot": (5, 4),
}


def _f(x):
    try:
        return float(x) if x not in ("", None) else None
    except ValueError:
        return None


def load_event(event_id: int, which: str = "last") -> dict:
    """Return a dict of parsed fields for the chosen CDM of this event."""
    rows = []
    for p in CSV_PATHS:
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                if int(row["event_id"]) == event_id:
                    rows.append(row)
    if not rows:
        raise ValueError(f"Event {event_id} not found in CSVs")
    rows.sort(key=lambda r: float(r["time_to_tca"]))
    chosen = rows[0] if which == "last" else rows[-1]

    # Normalise risk column: test_data uses `risk`, private uses `true_risk`.
    risk = _f(chosen.get("risk")) if chosen.get("risk") not in (None, "") else _f(chosen.get("true_risk"))

    cdm = {
        "event_id": event_id,
        "n_cdm_in_event": len(rows),
        "time_to_tca_days": _f(chosen["time_to_tca"]),
        "mission_id": chosen["mission_id"],
        "risk_log10": risk,
        "pc": 10 ** risk if risk is not None else None,
        "miss_distance_m": _f(chosen["miss_distance"]),
        "relative_speed_m_s": _f(chosen["relative_speed"]),
        "rel_pos_rtn_m": (
            _f(chosen["relative_position_r"]),
            _f(chosen["relative_position_t"]),
            _f(chosen["relative_position_n"]),
        ),
        "rel_vel_rtn_m_s": (
            _f(chosen["relative_velocity_r"]),
            _f(chosen["relative_velocity_t"]),
            _f(chosen["relative_velocity_n"]),
        ),
        "primary": _parse_object(chosen, "t"),
        "secondary": _parse_object(chosen, "c"),
        "c_object_type": chosen["c_object_type"],
        "_all_cdms": rows,  # for trajectory plots later
    }
    _verify_miss(cdm)
    return cdm


def _parse_object(row: dict, prefix: str) -> dict:
    sig = [_f(row[f"{prefix}_{c}"]) for c in SIGMA_COLS]
    corr = {k: _f(row[f"{prefix}_{k}"]) for k in CORR_PAIRS}
    cov6 = _rebuild_cov(sig, corr)
    cov3 = _rebuild_pos_cov(sig, corr)
    return {
        "sma_km": _f(row[f"{prefix}_j2k_sma"]),
        "ecc": _f(row[f"{prefix}_j2k_ecc"]),
        "inc_deg": _f(row[f"{prefix}_j2k_inc"]),
        "rcs_m2": _f(row[f"{prefix}_rcs_estimate"]),
        "cd_a_over_m": _f(row[f"{prefix}_cd_area_over_mass"]),
        "cr_a_over_m": _f(row[f"{prefix}_cr_area_over_mass"]),
        "obs_used": _f(row[f"{prefix}_obs_used"]),
        "weighted_rms": _f(row[f"{prefix}_weighted_rms"]),
        "actual_od_span_days": _f(row[f"{prefix}_actual_od_span"]),
        "sigmas_rtn": sig,
        "cov_rtn_6x6": cov6,
        "cov_pos_rtn_3x3": cov3,
    }


def _rebuild_pos_cov(sig: list, corr: dict) -> np.ndarray | None:
    """3x3 RTN position covariance. Needs only sigma_r, sigma_t, sigma_n + ct_r, cn_r, cn_t."""
    sr, st, sn = sig[0], sig[1], sig[2]
    if None in (sr, st, sn):
        return None
    C = np.diag([sr * sr, st * st, sn * sn])
    for name, (i, j) in CORR_PAIRS.items():
        if i >= 3 or j >= 3:
            continue
        rho = corr.get(name)
        if rho is None:
            continue
        C[i, j] = C[j, i] = rho * sig[i] * sig[j]
    return C


def _rebuild_cov(sig: list, corr: dict) -> np.ndarray | None:
    if any(s is None for s in sig):
        return None
    C = np.zeros((6, 6))
    for i in range(6):
        C[i, i] = sig[i] ** 2
    for name, (i, j) in CORR_PAIRS.items():
        rho = corr.get(name)
        if rho is None:
            continue
        C[i, j] = C[j, i] = rho * sig[i] * sig[j]
    return C


def _verify_miss(cdm: dict) -> None:
    """Back-compute miss distance from RTN position; must match CSV to ~1 m."""
    r, t, n = cdm["rel_pos_rtn_m"]
    if None in (r, t, n):
        return
    recomputed = math.sqrt(r * r + t * t + n * n)
    claimed = cdm["miss_distance_m"]
    diff = abs(recomputed - claimed)
    # CSV miss_distance is rounded to 1 m, so allow ~1.5 m tolerance.
    if diff > 2.0:
        raise RuntimeError(
            f"Event {cdm['event_id']}: reconstructed miss {recomputed:.2f} m "
            f"differs from CSV {claimed:.2f} m by {diff:.2f} m"
        )
    cdm["miss_reconstruction_residual_m"] = diff


if __name__ == "__main__":
    for eid in (1719, 1951, 1796):
        cdm = load_event(eid)
        print(f"event {eid}: miss={cdm['miss_distance_m']:.1f} m, "
              f"residual={cdm['miss_reconstruction_residual_m']:.3f} m, "
              f"risk={cdm['risk_log10']:.2f}, pc={cdm['pc']:.2e}, "
              f"secondary={cdm['c_object_type']}")
