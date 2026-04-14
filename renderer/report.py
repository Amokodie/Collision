"""Render a one-page Conjunction Screening Report PDF for a Kelvins event.

Layout (portrait A4):
  1. Title + event header table          (event_id, TCA, miss, Pc, rel speed)
  2. Orbital-elements table              (primary + secondary: sma, ecc, inc)
  3. State & covariance-diagonal table   (RTN rel pos/vel, per-object sigmas)
  4. B-plane encounter plot              (matplotlib PNG)
  5. Footer disclaimer: "Catalogued objects >= 10 cm only"
"""
from __future__ import annotations
from pathlib import Path
import tempfile

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
)
from reportlab.lib.enums import TA_LEFT

from renderer.cdm_loader import load_event
from renderer.bplane import make_bplane_figure


STYLES = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=STYLES["Heading1"], fontSize=14, leading=16, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=STYLES["Heading2"], fontSize=10, leading=12,
                    textColor=colors.HexColor("#1f4e8c"), spaceBefore=6, spaceAfter=2)
BODY = ParagraphStyle("body", parent=STYLES["BodyText"], fontSize=8, leading=10, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=STYLES["BodyText"], fontSize=7, leading=9,
                       textColor=colors.grey)
CELL = ParagraphStyle("cell", parent=STYLES["BodyText"], fontSize=8, leading=10)


def _P(text: str, style=CELL) -> Paragraph:
    return Paragraph(str(text), style)


def _header_table(cdm: dict) -> Table:
    pc = cdm["pc"]
    pc_str = f"{pc:.2e}" if pc and pc > 1e-20 else "< 1e-20"
    data = [
        [_P("<b>Event ID</b>"), _P(cdm["event_id"]),
         _P("<b>Time to TCA</b>"), _P(f"{cdm['time_to_tca_days']:.3f} days")],
        [_P("<b>Mission ID</b>"), _P(cdm["mission_id"]),
         _P("<b>Secondary object</b>"), _P(cdm["c_object_type"])],
        [_P("<b>Miss distance</b>"), _P(f"{cdm['miss_distance_m']:.1f} m"),
         _P("<b>Relative speed</b>"), _P(f"{cdm['relative_speed_m_s']:.1f} m/s")],
        [_P("<b>Pc (catalogued)</b>"), _P(pc_str),
         _P("<b>risk = log10 Pc</b>"), _P(f"{cdm['risk_log10']:.3f}")],
    ]
    t = Table(data, colWidths=[32 * mm, 45 * mm, 35 * mm, 45 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def _elements_table(cdm: dict) -> Table:
    p, s = cdm["primary"], cdm["secondary"]
    rows = [
        [_P("<b>Object</b>"), _P("<b>SMA (km)</b>"), _P("<b>Eccentricity</b>"),
         _P("<b>Inclination (deg)</b>"), _P("<b>OD obs used</b>"),
         _P("<b>Weighted RMS</b>"), _P("<b>OD span (days)</b>")],
        [_P("Primary (target)"),
         _P(f"{p['sma_km']:.3f}" if p['sma_km'] else "-"),
         _P(f"{p['ecc']:.5f}" if p['ecc'] else "-"),
         _P(f"{p['inc_deg']:.3f}" if p['inc_deg'] else "-"),
         _P(f"{int(p['obs_used'])}" if p['obs_used'] else "-"),
         _P(f"{p['weighted_rms']:.3f}" if p['weighted_rms'] else "-"),
         _P(f"{p['actual_od_span_days']:.2f}" if p['actual_od_span_days'] else "-")],
        [_P(f"Secondary ({cdm['c_object_type'].lower()})"),
         _P(f"{s['sma_km']:.3f}" if s['sma_km'] else "-"),
         _P(f"{s['ecc']:.5f}" if s['ecc'] else "-"),
         _P(f"{s['inc_deg']:.3f}" if s['inc_deg'] else "-"),
         _P(f"{int(s['obs_used'])}" if s['obs_used'] else "-"),
         _P(f"{s['weighted_rms']:.3f}" if s['weighted_rms'] else "-"),
         _P(f"{s['actual_od_span_days']:.2f}" if s['actual_od_span_days'] else "-")],
    ]
    t = Table(rows, colWidths=[30 * mm, 22 * mm, 22 * mm, 27 * mm, 20 * mm, 22 * mm, 22 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def _state_table(cdm: dict) -> Table:
    rp = cdm["rel_pos_rtn_m"]
    rv = cdm["rel_vel_rtn_m_s"]
    ps = cdm["primary"]["sigmas_rtn"]
    ss = cdm["secondary"]["sigmas_rtn"]
    fmt = lambda x: (f"{x:.2f}" if x is not None else "-")
    rows = [
        [_P("<b>Quantity</b>"), _P("<b>R</b>"), _P("<b>T</b>"), _P("<b>N</b>"),
         _P("<b>Vr</b>"), _P("<b>Vt</b>"), _P("<b>Vn</b>")],
        [_P("Rel. position (m)"),
         _P(fmt(rp[0])), _P(fmt(rp[1])), _P(fmt(rp[2])),
         _P(""), _P(""), _P("")],
        [_P("Rel. velocity (m/s)"),
         _P(""), _P(""), _P(""),
         _P(fmt(rv[0])), _P(fmt(rv[1])), _P(fmt(rv[2]))],
        [_P("Primary σ (pos, m / vel, m/s)"),
         _P(fmt(ps[0])), _P(fmt(ps[1])), _P(fmt(ps[2])),
         _P(fmt(ps[3])), _P(fmt(ps[4])), _P(fmt(ps[5]))],
        [_P("Secondary σ (pos, m / vel, m/s)"),
         _P(fmt(ss[0])), _P(fmt(ss[1])), _P(fmt(ss[2])),
         _P(fmt(ss[3])), _P(fmt(ss[4])), _P(fmt(ss[5]))],
    ]
    t = Table(rows, colWidths=[52 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def render_report(event_id: int, out_pdf: Path, hbr_m: float = 10.0) -> dict:
    cdm = load_event(event_id)

    # Build B-plane figure as a PNG first.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        png_path = fh.name
    bplane_meta = make_bplane_figure(
        rel_pos_rtn=cdm["rel_pos_rtn_m"],
        rel_vel_rtn=cdm["rel_vel_rtn_m_s"],
        cov_primary_pos_rtn=cdm["primary"]["cov_pos_rtn_3x3"],
        cov_secondary_pos_rtn=cdm["secondary"]["cov_pos_rtn_3x3"],
        hbr_m=hbr_m,
        out_path=png_path,
    )

    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf), pagesize=A4,
        leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=12 * mm, bottomMargin=12 * mm,
        title=f"Conjunction Screening Report — Event {event_id}",
    )

    story = []
    story.append(Paragraph("CONJUNCTION SCREENING REPORT", H1))
    story.append(Paragraph(
        f"Event {cdm['event_id']} &nbsp;·&nbsp; "
        f"CDM #{cdm['n_cdm_in_event']} of sequence &nbsp;·&nbsp; "
        f"T − {cdm['time_to_tca_days']:.3f} d to closest approach",
        SMALL))
    story.append(Spacer(1, 4))

    story.append(Paragraph("Event summary", H2))
    story.append(_header_table(cdm))

    story.append(Paragraph("Orbital elements &amp; orbit-determination quality", H2))
    story.append(_elements_table(cdm))

    story.append(Paragraph("Relative state (RTN frame) and 1σ covariance diagonals", H2))
    story.append(_state_table(cdm))

    story.append(Paragraph("B-plane encounter geometry", H2))
    story.append(Image(png_path, width=110 * mm, height=110 * mm))
    story.append(Paragraph(
        f"Combined 3σ ellipse: major = {3*bplane_meta['sigma_major_m']:.1f} m, "
        f"minor = {3*bplane_meta['sigma_minor_m']:.1f} m; "
        f"HBR = {bplane_meta['hbr_m']:.0f} m; "
        f"projected miss magnitude = {bplane_meta['miss_bplane_magnitude_m']:.1f} m.",
        SMALL))

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Disclaimer.</b> Catalogued objects ≥ 10 cm only. Sub-catalogue debris "
        "(≳1 mm, &lt; 10 cm) is not represented in this Pc. Operators must "
        "consult an orbital debris environment model (ORDEM / MASTER) to "
        "inflate the effective Pc for the relevant orbit regime before "
        "deciding on a maneuver.",
        SMALL))

    doc.build(story)
    Path(png_path).unlink(missing_ok=True)

    return {
        "event_id": event_id,
        "out_pdf": str(out_pdf),
        "miss_residual_m": cdm["miss_reconstruction_residual_m"],
        "bplane": bplane_meta,
    }


def render_all(event_ids: list[int], out_dir: Path) -> list[dict]:
    out_dir = Path(out_dir)
    results = []
    for eid in event_ids:
        meta = render_report(eid, out_dir / f"screening_report_event_{eid}.pdf")
        results.append(meta)
        print(f"  wrote {meta['out_pdf']}  (miss residual {meta['miss_residual_m']:.3f} m)")
    return results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    render_all([1719, 1951, 1796], base / "reports")
