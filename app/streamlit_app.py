"""Streamlit UI for the LEO Conjunction Multimodal Agent.

Assignment-aligned flow:
- Stage A: feed a complex engineering diagram/table image to the extractor.
- Stage B: run a ReAct tool loop over six allowlisted tools.

This UI intentionally avoids PDF as the primary user input. It supports:
1) locked events rendered into engineering-table PNGs, or
2) direct upload of engineering image files (PNG/JPG/JPEG).
"""
from __future__ import annotations
import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderer.cdm_loader import load_event, CSV_PATHS
from agent.loop import run_agent, AgentEvent
from tools.pc import compute_pc
from tools.debris import assess_untracked_debris_flux
from tools.maneuver import propose_maneuver, evaluate_maneuver
from app.branding import render_authors_banner

# ---------------------------------------------------------------------------
LOCKED_EVENTS = {
    1719: "R1 — high-risk escalation (risk -7.06 -> -3.91)",
    1951: "R2 — 24 m miss, stable high risk (must maneuver)",
    1796: "R3 — alarming -> benign (covariance collapses)",
}

st.set_page_config(page_title="LEO Conjunction Multimodal Agent",
                   page_icon="🛰️", layout="wide")


# ---------------------------------------------------------------------------
def _api_key() -> str | None:
    if "ANTHROPIC_API_KEY" in os.environ:
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def _to_float(x) -> float | None:
    try:
        return float(x) if x not in ("", None) else None
    except Exception:
        return None


def _series_for_event(event_id: int) -> dict[str, list[float]]:
    cdm = load_event(event_id)
    rows = cdm.get("_all_cdms", [])
    rows = sorted(rows, key=lambda r: float(r["time_to_tca"]), reverse=True)

    tca = []
    risk = []
    miss = []
    speed = []
    for r in rows:
        tt = _to_float(r.get("time_to_tca"))
        rk = _to_float(r.get("risk"))
        if rk is None:
            rk = _to_float(r.get("true_risk"))
        md = _to_float(r.get("miss_distance"))
        rs = _to_float(r.get("relative_speed"))
        if tt is None:
            continue
        tca.append(tt)
        risk.append(rk if rk is not None else float("nan"))
        miss.append(md if md is not None else float("nan"))
        speed.append(rs if rs is not None else float("nan"))

    return {"time_to_tca_days": tca, "risk_log10": risk, "miss_distance_m": miss, "relative_speed_m_s": speed}


def _build_engineering_image(event_id: int) -> Path:
    """Create a diagram/table PNG from the locked event CDM data."""
    cdm = load_event(event_id)
    s = _series_for_event(event_id)

    fig = plt.figure(figsize=(11, 8.2), dpi=140)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], wspace=0.22, hspace=0.28)

    # Panel A: engineered summary table (multimodal extraction target).
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    pc = cdm["pc"] if cdm["pc"] is not None else 0.0
    table_data = [
        ["Event ID", f"{cdm['event_id']}"],
        ["Mission ID", str(cdm["mission_id"])],
        ["Time to TCA (days)", f"{cdm['time_to_tca_days']:.3f}"],
        ["Miss distance (m)", f"{cdm['miss_distance_m']:.1f}"],
        ["Catalogued Pc", f"{pc:.3e}"],
        ["risk = log10(Pc)", f"{cdm['risk_log10']:.3f}"],
        ["Relative speed (m/s)", f"{cdm['relative_speed_m_s']:.1f}"],
        ["Secondary object", str(cdm["c_object_type"])],
    ]
    tbl = ax0.table(cellText=table_data, colLabels=["Field", "Value"], cellLoc="left", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.1, 1.45)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E8EEF7")
            cell.set_text_props(weight="bold")
    ax0.set_title("Engineering Table (Extraction Input)", fontsize=12, pad=8, weight="bold")

    # Panel B: risk trajectory.
    ax1 = fig.add_subplot(gs[0, 1])
    x = np.array(s["time_to_tca_days"], dtype=float)
    y = np.array(s["risk_log10"], dtype=float)
    ax1.plot(x, y, marker="o", linewidth=2, color="#1f77b4")
    ax1.set_title("Risk Trajectory Across CDMs")
    ax1.set_xlabel("Time to TCA (days)")
    ax1.set_ylabel("risk = log10(Pc)")
    ax1.invert_xaxis()
    ax1.grid(alpha=0.25)

    # Panel C: miss distance trend.
    ax2 = fig.add_subplot(gs[1, 0])
    y2 = np.array(s["miss_distance_m"], dtype=float)
    ax2.plot(x, y2, marker="s", linewidth=2, color="#d62728")
    ax2.set_title("Miss Distance Trend")
    ax2.set_xlabel("Time to TCA (days)")
    ax2.set_ylabel("Miss distance (m)")
    ax2.invert_xaxis()
    ax2.grid(alpha=0.25)

    # Panel D: RTN relative position magnitude comparison.
    ax3 = fig.add_subplot(gs[1, 1])
    rp = cdm["rel_pos_rtn_m"]
    names = ["R", "T", "N"]
    vals = [abs(rp[0] or 0.0), abs(rp[1] or 0.0), abs(rp[2] or 0.0)]
    ax3.bar(names, vals, color=["#9467bd", "#2ca02c", "#ff7f0e"])
    ax3.set_title("|Relative Position| Components at Selected CDM")
    ax3.set_ylabel("Meters")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "LEO Conjunction Engineering Snapshot (Table + Visual Context)",
        fontsize=14,
        weight="bold",
        y=0.99,
    )

    out = tempfile.NamedTemporaryFile(suffix=f"_event_{event_id}.png", delete=False)
    fig.savefig(out.name, bbox_inches="tight")
    plt.close(fig)
    return Path(out.name)


@st.cache_data(show_spinner=False)
def _reference_population() -> dict:
    """Build final-CDM benchmark arrays from both Kelvins sources."""
    by_event: dict[int, dict] = {}
    for p in CSV_PATHS:
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    eid = int(row["event_id"])
                    tt = float(row["time_to_tca"])
                except Exception:
                    continue
                prev = by_event.get(eid)
                if prev is None or tt < prev["time_to_tca"]:
                    rk = _to_float(row.get("risk"))
                    if rk is None:
                        rk = _to_float(row.get("true_risk"))
                    by_event[eid] = {
                        "time_to_tca": tt,
                        "risk_log10": rk,
                        "miss_distance_m": _to_float(row.get("miss_distance")),
                        "relative_speed_m_s": _to_float(row.get("relative_speed")),
                    }

    def arr(key: str) -> np.ndarray:
        vals = [v[key] for v in by_event.values() if isinstance(v.get(key), (float, int))]
        return np.array(vals, dtype=float) if vals else np.array([], dtype=float)

    return {
        "n_events": len(by_event),
        "risk_log10": arr("risk_log10"),
        "miss_distance_m": arr("miss_distance_m"),
        "relative_speed_m_s": arr("relative_speed_m_s"),
    }


def _percentile_rank(value: float, population: np.ndarray) -> float:
    if population.size == 0 or not math.isfinite(value):
        return float("nan")
    return float(100.0 * np.mean(population <= value))


def _advanced_calculations(event_id: int) -> dict:
    cdm = load_event(event_id)
    s = _series_for_event(event_id)

    covp = cdm["primary"]["cov_pos_rtn_3x3"].tolist()
    covs = cdm["secondary"]["cov_pos_rtn_3x3"].tolist()
    rel_pos = list(cdm["rel_pos_rtn_m"])
    rel_vel = list(cdm["rel_vel_rtn_m_s"])

    foster = compute_pc(rel_pos, rel_vel, covp, covs, hbr_m=10.0)
    foster_pc = foster["data"]["pc"] if foster.get("ok") else float("nan")
    cat_pc = float(max(cdm["pc"], 1e-30))
    ratio = foster_pc / cat_pc if cat_pc > 0 and math.isfinite(foster_pc) else float("nan")

    altitude = float(cdm["primary"]["sma_km"] - 6378.0)
    inc = float(cdm["primary"]["inc_deg"])
    debris = assess_untracked_debris_flux(
        altitude_km=altitude,
        inclination_deg=inc,
        hbr_m=10.0,
        encounter_window_s=600.0,
        catalogued_pc=cat_pc,
    )
    debris_data = debris.get("data") or {}

    targets = [250.0, 500.0, 1000.0, 2000.0]
    maneuvers = []
    for target in targets:
        prop = propose_maneuver(
            rel_pos,
            rel_vel,
            primary_sma_km=float(cdm["primary"]["sma_km"]),
            time_to_tca_days=float(max(cdm["time_to_tca_days"], 0.2)),
            delta_v_budget_m_s=0.1,
            target_miss_increase_m=target,
        )
        if not prop.get("ok"):
            continue
        ev = evaluate_maneuver(
            maneuver=prop["data"],
            relative_position_rtn_m=rel_pos,
            relative_velocity_rtn_m_s=rel_vel,
            cov_primary_pos_3x3=covp,
            cov_secondary_pos_3x3=covs,
            hbr_m=10.0,
        )
        if not ev.get("ok"):
            continue
        maneuvers.append({
            "target_miss_increase_m": target,
            "delta_v_m_s": prop["data"]["delta_v_m_s"],
            "expected_shift_m": prop["data"]["expected_along_track_shift_m"],
            "budget_limited": prop["data"]["budget_limited"],
            "pc_pre": ev["data"]["pc_pre"],
            "pc_post": ev["data"]["pc_post"],
            "risk_pre": ev["data"]["risk_log10_pre"],
            "risk_post": ev["data"]["risk_log10_post"],
            "risk_improvement_dex": ev["data"]["risk_log10_post"] - ev["data"]["risk_log10_pre"],
        })

    x = np.array(s["time_to_tca_days"], dtype=float)
    y = np.array(s["risk_log10"], dtype=float)
    slope = float("nan")
    if x.size >= 2 and y.size >= 2:
        m, _ = np.polyfit(x, y, 1)
        slope = float(m)

    pop = _reference_population()
    benchmarks = {
        "risk_pct": _percentile_rank(float(cdm["risk_log10"]), pop["risk_log10"]),
        "miss_pct": _percentile_rank(float(cdm["miss_distance_m"]), pop["miss_distance_m"]),
        "speed_pct": _percentile_rank(float(cdm["relative_speed_m_s"]), pop["relative_speed_m_s"]),
        "n_events": pop["n_events"],
    }

    return {
        "cdm": cdm,
        "series": s,
        "foster": foster,
        "foster_to_catalogued_ratio": ratio,
        "debris": debris_data,
        "maneuvers": maneuvers,
        "risk_slope_per_day": slope,
        "benchmarks": benchmarks,
    }


def _render_event_analytics(event_id: int) -> None:
    calc = _advanced_calculations(event_id)
    cdm = calc["cdm"]
    s = calc["series"]

    st.markdown("### Detailed event analytics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Event ID", f"{cdm['event_id']}")
    m2.metric("Final risk log10(Pc)", f"{cdm['risk_log10']:.3f}")
    m3.metric("Final miss distance", f"{cdm['miss_distance_m']:.1f} m")
    m4.metric("CDM count", f"{cdm['n_cdm_in_event']}")

    tabs = st.tabs(["Trend Visuals", "Risk Decomposition", "Maneuver Trade Space", "Benchmark vs Multi-Source Data"])

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Risk over time**")
            fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=130)
            x = np.array(s["time_to_tca_days"], dtype=float)
            y = np.array(s["risk_log10"], dtype=float)
            ax.plot(x, y, marker="o", color="#1f77b4")
            ax.set_xlabel("Time to TCA (days)")
            ax.set_ylabel("risk = log10(Pc)")
            ax.invert_xaxis()
            ax.grid(alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with c2:
            st.markdown("**Miss distance over time**")
            fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=130)
            x = np.array(s["time_to_tca_days"], dtype=float)
            y = np.array(s["miss_distance_m"], dtype=float)
            ax.plot(x, y, marker="s", color="#d62728")
            ax.set_xlabel("Time to TCA (days)")
            ax.set_ylabel("Miss distance (m)")
            ax.invert_xaxis()
            ax.grid(alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Relative velocity components (RTN)**")
            rv = cdm["rel_vel_rtn_m_s"]
            fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=130)
            ax.bar(["Vr", "Vt", "Vn"], [rv[0], rv[1], rv[2]], color=["#8c564b", "#17becf", "#bcbd22"])
            ax.set_ylabel("m/s")
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with c4:
            st.markdown("**Primary vs Secondary position sigma (1σ)**")
            ps = cdm["primary"]["sigmas_rtn"][:3]
            ss = cdm["secondary"]["sigmas_rtn"][:3]
            xx = np.arange(3)
            w = 0.35
            fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=130)
            ax.bar(xx - w / 2, ps, width=w, label="Primary", color="#4c78a8")
            ax.bar(xx + w / 2, ss, width=w, label="Secondary", color="#f58518")
            ax.set_xticks(xx, ["R", "T", "N"])
            ax.set_ylabel("sigma (m)")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with tabs[1]:
        foster = calc["foster"].get("data") if calc["foster"].get("ok") else {}
        debris = calc["debris"]
        risk_table = [
            {"metric": "Catalogued Pc (from risk)", "value": f"{max(cdm['pc'], 1e-30):.3e}"},
            {"metric": "Foster 2D Pc (recomputed)", "value": f"{foster.get('pc', float('nan')):.3e}"},
            {"metric": "Foster/Catalogued ratio", "value": f"{calc['foster_to_catalogued_ratio']:.3f}"},
            {"metric": "Untracked debris P_hit", "value": f"{debris.get('p_hit_untracked', float('nan')):.3e}"},
            {"metric": "Effective Pc (catalogued + untracked)", "value": f"{debris.get('effective_pc', float('nan')):.3e}"},
            {"metric": "Inflation factor", "value": f"{debris.get('inflation_factor', float('nan')):.3f}"},
            {"metric": "Risk trend slope (dex/day)", "value": f"{calc['risk_slope_per_day']:.3f}"},
            {"metric": "Debris regime note", "value": debris.get("regime_note", "n/a")},
        ]
        st.dataframe(risk_table, width="stretch", hide_index=True)
        st.markdown(
            "#### Interpretation\n"
            f"- **Physics consistency:** Foster recompute ratio vs catalogued is `{calc['foster_to_catalogued_ratio']:.3f}`; values far from 1 suggest modeling assumptions worth reviewing.\n"
            f"- **Debris-augmented risk:** Effective Pc rises to `{debris.get('effective_pc', float('nan')):.3e}` under representative ORDEM/MASTER-style lookup assumptions.\n"
            f"- **Trajectory behavior:** Risk slope `{calc['risk_slope_per_day']:.3f} dex/day` indicates how quickly the conjunction is worsening (positive) or resolving (negative) as TCA approaches."
        )

    with tabs[2]:
        st.markdown("**Delta-v constrained maneuver scenarios**")
        maneuvers = calc["maneuvers"]
        if maneuvers:
            st.dataframe(maneuvers, width="stretch", hide_index=True)
            fig, ax = plt.subplots(figsize=(8, 3.0), dpi=130)
            tgt = [m["target_miss_increase_m"] for m in maneuvers]
            post = [m["risk_post"] for m in maneuvers]
            pre = [m["risk_pre"] for m in maneuvers]
            ax.plot(tgt, pre, marker="o", linestyle="--", label="Pre-maneuver risk")
            ax.plot(tgt, post, marker="s", linewidth=2, label="Post-maneuver risk")
            ax.set_xlabel("Target miss increase (m)")
            ax.set_ylabel("risk = log10(Pc)")
            ax.grid(alpha=0.25)
            ax.legend()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.info("No maneuver scenarios available for this event.")

    with tabs[3]:
        b = calc["benchmarks"]
        bench_table = [
            {"metric": "Population size (final CDM per event)", "value": b["n_events"]},
            {"metric": "Risk percentile (higher is worse)", "value": f"{b['risk_pct']:.1f}%"},
            {"metric": "Miss-distance percentile (higher is safer)", "value": f"{b['miss_pct']:.1f}%"},
            {"metric": "Relative-speed percentile", "value": f"{b['speed_pct']:.1f}%"},
        ]
        st.dataframe(bench_table, width="stretch", hide_index=True)
        st.caption(
            "Benchmark distribution is computed from both `test_data.csv` and "
            "`test_data_private.csv`, using each event's final CDM snapshot."
        )


def _mock_vlm_from_csv(event_id: int):
    """Build a deterministic VLM stub that returns the schema-valid JSON for
    the chosen event, sourced straight from the CSV. Used when no API key is
    present (the extractor still exercises schema validation)."""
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
    payload = {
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
        "_confidence": {k: 0.95 for k in (
            "event_id", "time_to_tca_days", "miss_distance_m", "pc", "risk_log10",
            "relative_speed_m_s", "secondary_object_type",
            "relative_position_rtn_m", "relative_velocity_rtn_m_s",
            "geometry.bplane_miss_magnitude_m", "disclaimer_present",
        )},
    }
    return lambda *_: json.dumps(payload)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🛰️ Conjunction Agent")
st.sidebar.caption("Assignment 4 — multimodal extraction + ReAct agent loop on "
                   "ESA Kelvins CDMs.")

src = st.sidebar.radio("Engineering input source",
                       ["Locked event (auto table image)", "Upload image (PNG/JPG)"],
                       index=0)

chosen_event = None
uploaded_img_path: Path | None = None
if src.startswith("Locked"):
    chosen_event = st.sidebar.selectbox("Event", list(LOCKED_EVENTS),
                                        format_func=lambda e: f"{e} — {LOCKED_EVENTS[e]}")
else:
    up = st.sidebar.file_uploader("Upload engineering diagram/table image", type=["png", "jpg", "jpeg"])
    if up is not None:
        suffix = Path(up.name).suffix if Path(up.name).suffix else ".png"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(up.read()); tmp.close()
        uploaded_img_path = Path(tmp.name)

variant = st.sidebar.selectbox("Extraction prompt", ["v2 (few-shot)", "v1 (zero-shot)"])
prompt_variant = "v2" if variant.startswith("v2") else "v1"

api_key = _api_key()
mock_mode = st.sidebar.toggle("Mock mode (no API calls)", value=(api_key is None))
if api_key is None and not mock_mode:
    st.sidebar.warning("No ANTHROPIC_API_KEY found; enable Mock mode or set a key.")

run_button = st.sidebar.button("▶️ Run agent", type="primary",
                               disabled=(src.startswith("Upload") and uploaded_img_path is None))

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Guardrails:** allowlist of 6 tools · max 8 iterations · "
    "confidence gate 0.7 · per-tool retry 3 · checkpoint after every tool call."
)

# Video slot
video_candidates = [
    ROOT / "app" / "static" / "overview.mp4",
    ROOT / "An_AI_Guardian_for_Orbit.mp4",
]
video_path = next((p for p in video_candidates if p.exists()), None)
with st.sidebar.expander("🎥 Video overview", expanded=False):
    if video_path is not None:
        st.video(str(video_path))
    else:
        st.info("Drop an MP4 at `app/static/overview.mp4` to display it here.")
        st.caption("The file will be picked up automatically on the next reload.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("LEO Conjunction Multimodal Agent")
st.caption(
    "Stage A — VLM extracts structured JSON from an engineering diagram/table image. "
    "Stage B — a ReAct agent plans tool calls over six native Claude tools to decide "
    "whether the primary satellite must maneuver."
)
render_authors_banner()
if video_path is not None:
    with st.expander("🎬 Project overview video", expanded=True):
        st.video(str(video_path))
        st.caption("This video is bundled with the app so viewers can quickly understand the pipeline.")

col_left, col_right = st.columns([1.1, 1.0])

# Resolve the input image path the agent will consume.
image_path: Path | None = None
if src.startswith("Locked") and chosen_event is not None:
    image_path = _build_engineering_image(chosen_event)
elif uploaded_img_path is not None:
    image_path = uploaded_img_path

with col_left:
    st.subheader("Engineering input image")
    if image_path and image_path.exists():
        st.image(str(image_path), caption=image_path.name, width="stretch")
        with open(image_path, "rb") as fh:
            st.download_button("⬇ Download input image", fh.read(),
                               file_name=image_path.name, mime="image/png")
    else:
        st.info("Select a locked event or upload an engineering image in the sidebar.")

with col_right:
    st.subheader("Reasoning trace")
    trace_box = st.container(height=520, border=True)

if chosen_event is not None:
    _render_event_analytics(chosen_event)

st.subheader("Agent output")
output_cols = st.columns(3)
extract_slot = output_cols[0].empty()
physics_slot = output_cols[1].empty()
decision_slot = output_cols[2].empty()


# ---------------------------------------------------------------------------
def _render_event(ev: AgentEvent, trace_box) -> None:
    with trace_box:
        if ev.kind == "thought":
            st.markdown(f"**Step {ev.step} · Thought**\n\n{ev.payload['text']}")
        elif ev.kind == "tool_use":
            st.markdown(f"**Step {ev.step} · Action** — `{ev.payload['name']}`")
            with st.expander("tool input", expanded=False):
                st.json(ev.payload["input"])
        elif ev.kind == "tool_result":
            res = ev.payload["result"]
            ok = "✅" if res.get("ok") else "❌"
            conf = res.get("confidence")
            conf_str = f"  conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
            st.markdown(f"**Step {ev.step} · Observation** {ok} `{ev.payload['name']}`{conf_str}")
            with st.expander("tool result", expanded=False):
                st.json(res)
        elif ev.kind == "error":
            st.warning(f"Step {ev.step}: {ev.payload.get('detail', '')}")
        elif ev.kind == "final":
            st.markdown("---")
            st.markdown(f"**Halt:** {ev.payload['halt_reason']}")


def _render_extraction_panel(slot, data: dict) -> None:
    with slot.container():
        st.markdown("**Extraction visuals**")
        c1, c2 = st.columns(2)
        c1.metric("Event", f"{data.get('event_id', '-')}")
        c2.metric("Catalogued Pc", f"{float(data.get('pc', float('nan'))):.3e}")

        rp = data.get("relative_position_rtn_m") or [0.0, 0.0, 0.0]
        rv = data.get("relative_velocity_rtn_m_s") or [0.0, 0.0, 0.0]
        fig, ax = plt.subplots(figsize=(4.6, 2.8), dpi=120)
        xx = np.arange(3)
        ax.bar(xx - 0.2, [abs(float(v)) for v in rp], width=0.4, label="|Rel pos| (m)", color="#4c78a8")
        ax.bar(xx + 0.2, [abs(float(v)) for v in rv], width=0.4, label="|Rel vel| (m/s)", color="#f58518")
        ax.set_xticks(xx, ["R", "T", "N"])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.caption(
            "Interpretation: large T-axis relative velocity indicates a short-encounter geometry "
            "where along-track phasing maneuvers are often most effective."
        )
        with st.expander("Extraction JSON", expanded=False):
            st.json(data)


def _render_physics_panel(slot, tool_name: str, data: dict) -> None:
    with slot.container():
        st.markdown(f"**Physics visuals - {tool_name}**")

        if "pc_post" in data:
            pre = float(data.get("pc_pre", float("nan")))
            post = float(data.get("pc_post", float("nan")))
            c1, c2 = st.columns(2)
            c1.metric("Pc pre", f"{pre:.3e}")
            c2.metric("Pc post", f"{post:.3e}", delta=f"{post-pre:.3e}")

            fig, ax = plt.subplots(figsize=(4.6, 2.8), dpi=120)
            ax.bar(["Pre", "Post"], [pre, post], color=["#d62728", "#2ca02c"])
            ax.set_yscale("log")
            ax.set_ylabel("Collision probability (log scale)")
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Interpretation: post-maneuver bar should drop below mission risk threshold to justify burn.")
        else:
            pc = float(data.get("pc", float("nan")))
            miss = float(data.get("miss_bplane_magnitude_m", float("nan")))
            c1, c2 = st.columns(2)
            c1.metric("Foster Pc", f"{pc:.3e}")
            c2.metric("B-plane miss", f"{miss:.1f} m")

            major = float(data.get("combined_sigma_major_m", float("nan")))
            minor = float(data.get("combined_sigma_minor_m", float("nan")))
            fig, ax = plt.subplots(figsize=(4.6, 2.8), dpi=120)
            ax.bar(["Sigma major", "Sigma minor"], [major, minor], color=["#9467bd", "#17becf"])
            ax.set_ylabel("meters")
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Interpretation: anisotropic uncertainty (major >> minor) can dominate risk even for moderate miss.")

        with st.expander("Physics JSON", expanded=False):
            st.json(data)


def _render_decision_panel(slot, summary: dict) -> None:
    with slot.container():
        decision = summary.get("decision", "?")
        emoji = {"maneuver": "🔥", "no_maneuver": "✅", "escalate_to_human": "⚠️"}.get(decision, "•")
        st.markdown(f"### {emoji} Decision: **{decision}**")

        pc = summary.get("catalogued_pc")
        if isinstance(pc, (int, float)) and math.isfinite(pc):
            # Visual risk intensity proxy for fast scanning.
            intensity = max(0.0, min(1.0, (math.log10(max(pc, 1e-30)) + 8.0) / 4.0))
            st.progress(intensity, text=f"Risk intensity proxy from catalogued Pc: {pc:.3e}")

        rationale = summary.get("rationale") or summary.get("reason") or "No rationale provided."
        st.markdown(f"**Interpretation:** {rationale}")

        table = [{"field": k, "value": v} for k, v in summary.items()]
        st.dataframe(table, width="stretch", hide_index=True)
        with st.expander("Decision JSON", expanded=False):
            st.json(summary)


def _build_client(mock: bool, api_key: str | None):
    if mock or not api_key:
        return None, True
    import anthropic
    return anthropic.Anthropic(api_key=api_key), False


def _mock_client(event_id: int):
    """Scripted responder that emulates a well-behaved agent on the three
    locked events. Uses the CSV-sourced payload for extraction and chooses the
    decision based on the catalogued risk."""
    import types

    class _B(types.SimpleNamespace): pass
    class _R(types.SimpleNamespace): pass

    cdm = load_event(event_id)
    high_risk = cdm["risk_log10"] > -4.0
    alt = cdm["primary"]["sma_km"] - 6378.0
    inc = cdm["primary"]["inc_deg"]

    turns = [
        [_B(type="text", text=f"Thought: extract the screening report for event {event_id}."),
         _B(type="tool_use", id="t1", name="extract_screening_report",
            input={"image_path": "PLACEHOLDER", "prompt_variant": "v2"})],
        [_B(type="text", text="Thought: cross-check Pc against our own Foster calculation."),
         _B(type="tool_use", id="t2", name="compute_pc",
            input={
                "relative_position_rtn_m": list(cdm["rel_pos_rtn_m"]),
                "relative_velocity_rtn_m_s": list(cdm["rel_vel_rtn_m_s"]),
                "cov_primary_pos_3x3": cdm["primary"]["cov_pos_rtn_3x3"].tolist(),
                "cov_secondary_pos_3x3": cdm["secondary"]["cov_pos_rtn_3x3"].tolist(),
                "hbr_m": 10.0,
            })],
        [_B(type="text", text="Thought: disclaimer warns about sub-catalogue debris - inflate Pc."),
         _B(type="tool_use", id="t3", name="assess_untracked_debris_flux",
            input={"altitude_km": alt, "inclination_deg": inc,
                   "catalogued_pc": max(cdm["pc"], 1e-30)})],
    ]
    if high_risk:
        turns += [
            [_B(type="text", text="Thought: effective Pc above threshold; plan a burn."),
             _B(type="tool_use", id="t4", name="propose_maneuver",
                input={
                    "relative_position_rtn_m": list(cdm["rel_pos_rtn_m"]),
                    "relative_velocity_rtn_m_s": list(cdm["rel_vel_rtn_m_s"]),
                    "primary_sma_km": cdm["primary"]["sma_km"],
                    "time_to_tca_days": max(cdm["time_to_tca_days"], 0.2),
                    "delta_v_budget_m_s": 0.1, "target_miss_increase_m": 500.0,
                })],
            [_B(type="text", text="Thought: evaluate post-burn Pc."),
             _B(type="tool_use", id="t5", name="evaluate_maneuver",
                input={
                    "maneuver": {"expected_along_track_shift_m": 500.0, "delta_v_m_s": 0.02},
                    "relative_position_rtn_m": list(cdm["rel_pos_rtn_m"]),
                    "relative_velocity_rtn_m_s": list(cdm["rel_vel_rtn_m_s"]),
                    "cov_primary_pos_3x3": cdm["primary"]["cov_pos_rtn_3x3"].tolist(),
                    "cov_secondary_pos_3x3": cdm["secondary"]["cov_pos_rtn_3x3"].tolist(),
                    "hbr_m": 10.0,
                })],
            [_B(type="text", text="Thought: burn reduces Pc below threshold; log decision."),
             _B(type="tool_use", id="t6", name="log_decision",
                input={"summary": {
                    "event_id": event_id, "decision": "maneuver",
                    "rationale": "Catalogued risk elevated; untracked debris inflation confirms action.",
                    "catalogued_pc": max(cdm["pc"], 1e-30),
                }})],
        ]
    else:
        turns += [
            [_B(type="text", text="Thought: effective Pc still below threshold; no maneuver."),
             _B(type="tool_use", id="t4", name="log_decision",
                input={"summary": {
                    "event_id": event_id, "decision": "no_maneuver",
                    "rationale": "Catalogued Pc low; inflation does not cross threshold.",
                    "catalogued_pc": max(cdm["pc"], 1e-30),
                }})],
        ]

    class FakeCreate:
        def __init__(self, turns):
            self.turns = turns; self.i = 0
        def create(self, **_):
            blocks = self.turns[self.i] if self.i < len(self.turns) else \
                     [_B(type="text", text="(no more turns)")]
            self.i += 1
            return _R(content=blocks, stop_reason="tool_use")

    class FakeClient:
        def __init__(self, turns):
            self.messages = FakeCreate(turns)

    return FakeClient(turns)


def run_session(image_path: Path, *, mock: bool, api_key: str | None,
                event_id: int | None, prompt_variant: str):
    # Patch scripted client's image_path placeholder:
    client, forced_mock = _build_client(mock, api_key)
    extract_cb = None
    if forced_mock:
        if event_id is None:
            st.error("Mock mode currently supports only the three locked events.")
            return
        client = _mock_client(event_id)
        # Swap the scripted t1 input path:
        for turn in client.messages.turns:
            for b in turn:
                if getattr(b, "name", None) == "extract_screening_report":
                    b.input = {**b.input, "image_path": str(image_path)}
        extract_cb = _mock_vlm_from_csv(event_id)

    last_extract = None
    last_pc = None
    final = None
    for ev in run_agent(str(image_path), prompt_variant=prompt_variant,
                        claude_client=client, extract_vlm_callable=extract_cb):
        _render_event(ev, trace_box)
        if ev.kind == "tool_result":
            name = ev.payload["name"]
            if name == "extract_screening_report" and ev.payload["result"].get("ok"):
                last_extract = ev.payload["result"]["data"]
                _render_extraction_panel(extract_slot, last_extract)
            elif name in ("compute_pc", "evaluate_maneuver") and ev.payload["result"].get("ok"):
                last_pc = ev.payload["result"]["data"]
                _render_physics_panel(physics_slot, name, last_pc)
        elif ev.kind == "final":
            final = ev.payload

    if final and final.get("decision"):
        summary = final["decision"].get("summary", {})
        _render_decision_panel(decision_slot, summary)
        # Download
        dec_bytes = json.dumps(final["decision"], indent=2, default=str).encode("utf-8")
        st.download_button("⬇ Download decision JSON", dec_bytes,
                           file_name=f"decision_{event_id or 'upload'}.json",
                           mime="application/json")


# ---------------------------------------------------------------------------
if run_button and image_path and image_path.exists():
    with st.spinner("Running agent..."):
        run_session(image_path, mock=mock_mode, api_key=api_key,
                    event_id=chosen_event, prompt_variant=prompt_variant)
elif not run_button:
    trace_box.info("Click **Run agent** in the sidebar to begin.")
