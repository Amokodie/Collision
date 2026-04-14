"""Tool 3 — assess_untracked_debris_flux.

Static lookup table of representative sub-catalogue debris flux (>= 1 mm,
< 10 cm) by LEO altitude band and inclination regime. Values are
order-of-magnitude reproductions of figures published by NASA ORDEM 3.x and
ESA MASTER-8. They are NOT live-queried and NOT authoritative — see the
`source_note` field in every response.

Returns an inflation factor the agent should add to the catalogued Pc:

    Pc_effective = Pc_catalogued + P_hit_untracked
    P_hit_untracked  ≈ flux * A_HBR * dt_encounter

For a short LEO flyby this term is tiny in absolute terms, but it dominates
the total Pc when the catalogued conjunction is itself very unlikely, and
it motivates "buffer" maneuvers in dense debris belts.
"""
from __future__ import annotations
import math

__all__ = ["assess_untracked_debris_flux"]


# flux ~ impacts per square metre per year of objects >= 1 mm.
# Keys: (altitude_band_low_km, altitude_band_high_km, inclination_band_low_deg, inclination_band_high_deg)
_FLUX_TABLE_1MM = [
    # low LEO (< 400 km) — atmospheric drag clears debris; low flux
    (0,    400, 0,    180, 1.2e-5, "low LEO, drag-cleared"),
    # ISS belt (400-550 km) — moderate
    (400,  550, 0,    180, 6.5e-5, "ISS band"),
    # Sun-sync / polar 700-900 km — highest due to Iridium-Cosmos + Fengyun-1C
    (550,  700, 0,    70,  1.1e-4, "mid LEO, mid-inc"),
    (550,  700, 70,   110, 1.8e-4, "mid LEO, sun-sync"),
    (700,  900, 0,    70,  2.0e-4, "upper LEO, mid-inc"),
    (700,  900, 70,   110, 4.5e-4, "Iridium-Cosmos / Fengyun-1C debris belt"),
    (700,  900, 110,  180, 2.3e-4, "upper LEO, retrograde"),
    # 900-1500 km — elevated, slow decay
    (900,  1500, 0,   70,  1.5e-4, "upper LEO/LEO-MEO transition"),
    (900,  1500, 70,  110, 3.2e-4, "upper LEO sun-sync"),
    # > 1500 km — negligible (effectively out of LEO debris environment)
    (1500, 36000, 0,  180, 2.0e-5, "above LEO belt"),
]


def _lookup(alt_km: float, inc_deg: float):
    for lo_a, hi_a, lo_i, hi_i, flux, note in _FLUX_TABLE_1MM:
        if lo_a <= alt_km < hi_a and lo_i <= inc_deg < hi_i:
            return flux, note
    # Fallback: lowest bucket.
    return 1.0e-5, "out of tabulated range — minimum fallback"


def assess_untracked_debris_flux(
    altitude_km: float,
    inclination_deg: float,
    hbr_m: float = 10.0,
    encounter_window_s: float = 600.0,
    catalogued_pc: float | None = None,
) -> dict:
    """Return representative sub-10 cm flux and the inflation factor.

    Parameters
    ----------
    altitude_km : primary's altitude above Earth mean radius (6378 km).
    inclination_deg : primary's inclination.
    hbr_m : hard-body radius used for cross-section.
    encounter_window_s : seconds in which a single flyby could occur.
        Default 600 s (±5 min around TCA) is conservative for a screening.
    catalogued_pc : if supplied, also return the inflated Pc estimate.
    """
    if altitude_km < 0 or inclination_deg < 0 or inclination_deg > 180:
        return {"ok": False, "data": None, "error": "altitude/inclination out of physical range",
                "confidence": None}

    flux, note = _lookup(altitude_km, inclination_deg)
    area = math.pi * hbr_m * hbr_m                         # m^2
    years = encounter_window_s / (365.25 * 86400.0)
    p_hit = flux * area * years                            # dimensionless

    result = {
        "altitude_km": float(altitude_km),
        "inclination_deg": float(inclination_deg),
        "flux_per_m2_per_year_ge_1mm": flux,
        "regime_note": note,
        "hbr_m": float(hbr_m),
        "encounter_window_s": float(encounter_window_s),
        "p_hit_untracked": p_hit,
        "source_note": ("Representative values adapted from published ORDEM 3.x / "
                        "MASTER-8 plots. Not live-queried, not authoritative. "
                        "Use for screening only."),
    }

    if catalogued_pc is not None:
        pc_eff = min(1.0, float(catalogued_pc) + p_hit)
        # Inflation factor ratio, capped to avoid div-by-zero on Pc~0.
        ratio = pc_eff / max(catalogued_pc, 1e-30)
        result.update({
            "catalogued_pc": float(catalogued_pc),
            "effective_pc": pc_eff,
            "inflation_factor": ratio,
        })

    return {"ok": True, "data": result, "error": None, "confidence": 0.6}
