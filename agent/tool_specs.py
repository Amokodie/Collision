"""Anthropic tool_use schemas for the six agent tools."""

TOOL_SCHEMAS = [
    {
        "name": "extract_screening_report",
        "description": (
            "Extract structured conjunction data from the one-page screening-report "
            "image. Call this FIRST to obtain event_id, time_to_tca, miss_distance, "
            "Pc, relative state, covariance diagonals, and orbital elements. "
            "Returns JSON conforming to schemas/screening_report.schema.json."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Absolute path to the screening-report PDF/PNG."},
                "prompt_variant": {"type": "string", "enum": ["v1", "v2"],
                                   "description": "Zero-shot (v1) or few-shot (v2). Prefer v2."},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "compute_pc",
        "description": (
            "Foster 2D short-encounter collision probability from RTN relative "
            "position/velocity and 3x3 position covariances (primary + secondary)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "relative_position_rtn_m":   {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "relative_velocity_rtn_m_s": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "cov_primary_pos_3x3":   {"type": "array"},
                "cov_secondary_pos_3x3": {"type": "array"},
                "hbr_m": {"type": "number", "description": "Hard-body radius in metres. Default 10."},
            },
            "required": ["relative_position_rtn_m", "relative_velocity_rtn_m_s",
                         "cov_primary_pos_3x3", "cov_secondary_pos_3x3"],
        },
    },
    {
        "name": "assess_untracked_debris_flux",
        "description": (
            "Representative ORDEM/MASTER-style lookup of sub-10 cm debris flux for "
            "the given LEO altitude & inclination. Use this to inflate the "
            "catalogued Pc before making a maneuver decision."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "altitude_km": {"type": "number"},
                "inclination_deg": {"type": "number"},
                "hbr_m": {"type": "number"},
                "encounter_window_s": {"type": "number"},
                "catalogued_pc": {"type": "number"},
            },
            "required": ["altitude_km", "inclination_deg"],
        },
    },
    {
        "name": "propose_maneuver",
        "description": (
            "Plan an along-track impulsive burn to increase miss distance at TCA. "
            "Returns delta_v_m_s and expected_along_track_shift_m."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "relative_position_rtn_m":   {"type": "array"},
                "relative_velocity_rtn_m_s": {"type": "array"},
                "primary_sma_km": {"type": "number"},
                "time_to_tca_days": {"type": "number"},
                "delta_v_budget_m_s": {"type": "number"},
                "target_miss_increase_m": {"type": "number"},
            },
            "required": ["relative_position_rtn_m", "relative_velocity_rtn_m_s",
                         "primary_sma_km", "time_to_tca_days"],
        },
    },
    {
        "name": "evaluate_maneuver",
        "description": (
            "Apply a proposed maneuver's along-track shift and recompute Pc with "
            "Foster 2D. Returns pc_pre, pc_post, and miss distances."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "maneuver": {"type": "object"},
                "relative_position_rtn_m":   {"type": "array"},
                "relative_velocity_rtn_m_s": {"type": "array"},
                "cov_primary_pos_3x3":   {"type": "array"},
                "cov_secondary_pos_3x3": {"type": "array"},
                "hbr_m": {"type": "number"},
            },
            "required": ["maneuver", "relative_position_rtn_m", "relative_velocity_rtn_m_s",
                         "cov_primary_pos_3x3", "cov_secondary_pos_3x3"],
        },
    },
    {
        "name": "log_decision",
        "description": (
            "Terminal action: write a decision checkpoint to disk and return. Call "
            "this once with the full summary after you have made the maneuver / "
            "no-maneuver decision. This ENDS the agent session."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "object",
                    "description": "Final decision payload: event_id, decision ('maneuver' or 'no_maneuver'), rationale, "
                                   "catalogued_pc, effective_pc, maneuver_delta_v_m_s (if any), resulting_pc, references.",
                },
            },
            "required": ["summary"],
        },
    },
]

ALLOWED_TOOLS = {spec["name"] for spec in TOOL_SCHEMAS}
