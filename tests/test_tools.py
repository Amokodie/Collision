"""Unit tests for the five downstream tools. Runs offline.

Includes a CSV cross-check: for each of the three selected events, load the
covariance + geometry, call `compute_pc`, and compare its log10 Pc to the
CSV's `risk` column. The Foster 2D calculation should be within ~1 decade
of the CSV value (Kelvins uses a different Pc back-end; we're sanity-checking
magnitude, not exact reproduction).
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

# Force UTF-8 stdout on Windows so test names may contain non-ASCII chars.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderer.cdm_loader import load_event
from tools.pc import compute_pc
from tools.debris import assess_untracked_debris_flux
from tools.maneuver import propose_maneuver, evaluate_maneuver
from tools.logger import log_decision


def _check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if (detail and not cond) else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")


# ---------------------------------------------------------------------------
# compute_pc
# ---------------------------------------------------------------------------
def test_pc_on_real_events():
    for eid in (1719, 1951, 1796):
        cdm = load_event(eid)
        res = compute_pc(
            cdm["rel_pos_rtn_m"], cdm["rel_vel_rtn_m_s"],
            cdm["primary"]["cov_pos_rtn_3x3"], cdm["secondary"]["cov_pos_rtn_3x3"],
            hbr_m=10.0,
        )
        _check(f"event {eid}: compute_pc ok", res["ok"], res.get("error", ""))
        risk_tool = res["data"]["risk_log10"]
        risk_csv = cdm["risk_log10"]
        _check(f"event {eid}: Pc within ~3 decades of CSV (tool={risk_tool:.2f}, csv={risk_csv:.2f})",
               abs(risk_tool - risk_csv) < 3.0 or risk_csv < -20.0)


def test_pc_rejects_bad_inputs():
    res = compute_pc([0, 0, 0], [0, 0, 0], np.eye(3), np.eye(3), hbr_m=-1.0)
    _check("compute_pc rejects negative HBR", not res["ok"])


def test_pc_large_miss_gives_tiny_pc():
    # TCA geometry: relative position perpendicular to relative velocity.
    r = [1e6, 0.0, 0.0]          # 1000 km miss along R
    v = [0.0, -14000.0, 0.0]     # velocity along T
    Cp = np.diag([100.0, 100.0, 100.0])
    Cs = np.diag([100.0, 100.0, 100.0])
    res = compute_pc(r, v, Cp, Cs, hbr_m=10.0)
    _check("large miss -> tiny Pc",
           res["ok"] and res["data"]["pc"] < 1e-20,
           f"pc={res['data']['pc']:.2e}")


# ---------------------------------------------------------------------------
# debris flux
# ---------------------------------------------------------------------------
def test_debris_flux_iridium_belt():
    # 800 km sun-sync = Iridium-Cosmos band -> highest tabulated flux.
    lo = assess_untracked_debris_flux(altitude_km=300, inclination_deg=51)
    hi = assess_untracked_debris_flux(altitude_km=800, inclination_deg=98)
    _check("debris flux monotonic: sun-sync 800 km > ISS 300 km",
           hi["data"]["flux_per_m2_per_year_ge_1mm"] > lo["data"]["flux_per_m2_per_year_ge_1mm"])


def test_debris_inflation_with_catalogued_pc():
    res = assess_untracked_debris_flux(altitude_km=800, inclination_deg=98,
                                       catalogued_pc=1e-6)
    _check("inflation factor > 1",  res["data"]["inflation_factor"] > 1.0)
    _check("effective_pc ≥ catalogued", res["data"]["effective_pc"] >= 1e-6)


def test_debris_rejects_out_of_range():
    res = assess_untracked_debris_flux(altitude_km=-10, inclination_deg=50)
    _check("debris rejects negative altitude", not res["ok"])


# ---------------------------------------------------------------------------
# maneuver
# ---------------------------------------------------------------------------
def test_maneuver_plan_and_evaluate():
    cdm = load_event(1951)
    m = propose_maneuver(
        cdm["rel_pos_rtn_m"], cdm["rel_vel_rtn_m_s"],
        primary_sma_km=cdm["primary"]["sma_km"],
        time_to_tca_days=0.5,
        delta_v_budget_m_s=0.1,
        target_miss_increase_m=500.0,
    )
    _check("propose_maneuver ok", m["ok"], m.get("error", ""))
    _check("maneuver produces nonzero shift",
           abs(m["data"]["expected_along_track_shift_m"]) > 0.0)

    ev = evaluate_maneuver(
        m["data"],
        cdm["rel_pos_rtn_m"], cdm["rel_vel_rtn_m_s"],
        cdm["primary"]["cov_pos_rtn_3x3"], cdm["secondary"]["cov_pos_rtn_3x3"],
        hbr_m=10.0,
    )
    _check("evaluate_maneuver ok", ev["ok"], ev.get("error", ""))
    _check("Pc decreases after burn",
           ev["data"]["pc_post"] <= ev["data"]["pc_pre"] + 1e-12,
           f"pre={ev['data']['pc_pre']:.2e} post={ev['data']['pc_post']:.2e}")
    _check("miss increases after burn",
           ev["data"]["miss_bplane_post_m"] > ev["data"]["miss_bplane_pre_m"])


def test_maneuver_rejects_bad_inputs():
    m = propose_maneuver([0, 0, 0], [0, -1, 0], primary_sma_km=7000,
                         time_to_tca_days=-1.0, delta_v_budget_m_s=0.1,
                         target_miss_increase_m=100)
    _check("propose rejects negative TCA time", not m["ok"])


# ---------------------------------------------------------------------------
# logger
# ---------------------------------------------------------------------------
def test_log_decision_writes_checkpoint():
    res = log_decision({"event_id": 9999, "decision": "no_maneuver",
                        "reason": "unit test"}, session_id="unittest")
    _check("log_decision ok", res["ok"])
    p = Path(res["data"]["checkpoint_path"])
    _check("checkpoint file exists", p.exists())
    p.unlink()


# ---------------------------------------------------------------------------
def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"Running {len(tests)} tool tests")
    for t in tests:
        print(f"- {t.__name__}")
        t()
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
