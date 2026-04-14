"""Build ground-truth extraction payloads from the CSV. These are what a
perfect VLM would emit for each screening report; the harness compares
actual V1/V2 outputs against these."""
from __future__ import annotations
from renderer.cdm_loader import load_event


def ground_truth(event_id: int) -> dict:
    cdm = load_event(event_id)
    p, s = cdm["primary"], cdm["secondary"]

    def ob(d):
        return {
            "sma_km": d["sma_km"], "ecc": d["ecc"], "inc_deg": d["inc_deg"],
            "sigma_r_m": d["sigmas_rtn"][0], "sigma_t_m": d["sigmas_rtn"][1],
            "sigma_n_m": d["sigmas_rtn"][2],
            "sigma_rdot_m_s": d["sigmas_rtn"][3], "sigma_tdot_m_s": d["sigmas_rtn"][4],
            "sigma_ndot_m_s": d["sigmas_rtn"][5],
            "obs_used": int(d["obs_used"]) if d["obs_used"] else None,
            "weighted_rms": d["weighted_rms"],
        }
    return {
        "event_id": cdm["event_id"],
        "mission_id": str(cdm["mission_id"]),
        "time_to_tca_days": cdm["time_to_tca_days"],
        "miss_distance_m": cdm["miss_distance_m"],
        "pc": max(cdm["pc"], 1e-30),
        "risk_log10": cdm["risk_log10"],
        "relative_speed_m_s": cdm["relative_speed_m_s"],
        "secondary_object_type": cdm["c_object_type"],
        "relative_position_rtn_m": list(cdm["rel_pos_rtn_m"]),
        "relative_velocity_rtn_m_s": list(cdm["rel_vel_rtn_m_s"]),
        "primary": ob(p), "secondary": ob(s),
        "geometry": {"bplane_miss_magnitude_m": cdm["miss_distance_m"],
                     "combined_sigma_major_m": 200.0, "combined_sigma_minor_m": 20.0,
                     "hbr_m": 10.0},
        "disclaimer_present": True,
    }
