---
noteId: "11d9719037d911f1ac13b5fadf56819f"
tags: []

---

# Video screen-recording storyboard

Duration: ~4 minutes. Record using the Streamlit UI (`py -3.11 -m streamlit
run app/streamlit_app.py`). Mock mode is fine for reproducibility; run the
live mode once for the voice-over note.

## Shot list

| # | Duration | Shot                                                      | Narration |
|---|----------|-----------------------------------------------------------|-----------|
| 1 | 0:00–0:25 | Sidebar overview: event selector, prompt variant, mock toggle, video slot | "The agent ingests a rendered Conjunction Screening Report for a LEO satellite and decides whether to burn." |
| 2 | 0:25–0:55 | Select **Event 1951** (R2, 24 m miss). Show the rendered PDF in the left panel. | "Event 1951 is a 15-CDM sequence where the tracked miss distance is 24 metres with catalogued Pc ≈ 10⁻³·⁴." |
| 3 | 0:55–1:30 | Click **Run agent**. Watch the trace: extract → compute_pc → assess_flux → propose_maneuver → evaluate_maneuver → log_decision. | "Stage A extracts JSON from the PDF. Stage B cross-checks Pc with our own Foster 2D integration, then inflates it with an ORDEM-style debris lookup because the footer disclaimer flags sub-catalogue debris." |
| 4 | 1:30–2:00 | Open the `tool_result` expanders and highlight confidence numbers + guardrail banners. | "Every tool returns `{ok, data, error, confidence}`. The 0.7 confidence gate, tool allowlist, and max-8-iteration cap are the layered guardrails from the Session 9 slides." |
| 5 | 2:00–2:30 | Decision card: 🔥 maneuver. Show the downloaded JSON. | "Agent recommends a 500-metre along-track phase shift via a ~0.02 m/s prograde burn, applied now." |
| 6 | 2:30–3:00 | Back to sidebar — select **Event 1796** (R3, alarming-but-benign). Run. | "A different regime: first CDM reads Pc ≈ 10⁻³·⁷ but by the final CDM, tracking has shrunk the covariance 228× and the conjunction evaporates." |
| 7 | 3:00–3:25 | Decision card: ✅ no_maneuver. | "The agent correctly declines to burn. Avoiding an unnecessary fuel expenditure matters as much as a correct burn." |
| 8 | 3:25–4:00 | Live-mode note (off-screen voice or static caption): switch to real Claude API for one extraction round; point at the JSON schema in `schemas/`. | "Under `ANTHROPIC_API_KEY`, the same pipeline drives Claude Sonnet 4.5 with native tool_use — no LangChain — over the six-tool allowlist." |

## Recording checklist

- Set window to 1920×1080.
- Close other tabs; mute notifications.
- Narration via offline notes (no AI voice-over required).
- Start with `reports/` and `checkpoints/` empty to show they populate.
- If mock mode, state so at the top of the narration.

## Post-production

- Export MP4 H.264, 1080p, 24 fps.
- Drop at `app/static/overview.mp4` for the Streamlit sidebar video slot.
