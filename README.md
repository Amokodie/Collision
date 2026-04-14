---
noteId: "f11561d037d811f1ac13b5fadf56819f"
tags: []

---

# LEO Conjunction Multimodal Agent — Assignment 4

A two-stage pipeline that consumes a complex **engineering diagram/table image**
(generated from real ESA Kelvins CDM data or uploaded by the user), extracts it with a vision-language
model, then runs a **ReAct** agent over six native Claude tools to decide
whether the primary satellite must maneuver.

- **Stage A — VLM extraction.** Claude Sonnet 4.5 reads the engineering image and
  returns schema-validated JSON. V1 (zero-shot) and V2 (few-shot) prompts are
  both implemented for A/B measurement (Session 10 slide 18 pattern).
- **Stage B — ReAct agent loop.** Six-tool allowlist, max 8 iterations,
  per-field confidence gate, tool retry limits, checkpoints after every tool
  call, and forced escalation via `log_decision` on any hard failure.

## Run it

```bash
# install
py -3.11 -m pip install -r requirements.txt

# headless end-to-end demo (mock mode, no API calls)
py -3.11 demo.py

# live run (requires ANTHROPIC_API_KEY)
py -3.11 demo.py --live

# Streamlit UI
py -3.11 -m streamlit run app/streamlit_app.py
```

Set `ANTHROPIC_API_KEY` via environment variable or Streamlit secrets (for
cloud deployment). If absent, the app runs in **Mock mode** with a scripted
agent that drives all six tools against CSV ground truth — useful for the
video recording and for offline grading.

## Deploy to Streamlit Community Cloud

1. Push this directory to a GitHub repo.
2. On share.streamlit.io, point a new app at `app/streamlit_app.py`.
3. Add `ANTHROPIC_API_KEY` under **Advanced settings → Secrets**.
4. (Optional) Drop a demo recording at `app/static/overview.mp4` — the
   sidebar "🎥 Video overview" panel picks it up automatically.

## Locked test events

| Event | Regime                                    | Final Pc        | Miss     | Secondary |
|-------|-------------------------------------------|-----------------|----------|-----------|
| 1719  | High-risk escalation                      | ~10^-3.9         | 1,733 m  | DEBRIS    |
| 1951  | Stable high risk, maneuver required       | ~10^-3.4         | **24 m** | DEBRIS    |
| 1796  | Alarming → resolves benign                | ~10^-30 (≈ 0)    | 4,333 m  | DEBRIS    |

The app auto-generates engineering-table images for all three locked events and
also includes detailed visual analytics (risk trajectory, miss-distance trend,
RTN component charts) before the agent execution trace.

## Repository layout

```
renderer/    CDM loader (103-col CSV -> dict), RTN covariance rebuild,
             B-plane projection, reportlab one-page PDF.
extractor/   extract_screening_report tool, V1/V2 prompts, JSON schema.
schemas/     screening_report.schema.json (Draft 2020-12).
tools/       compute_pc (Foster 2D), assess_untracked_debris_flux,
             propose_maneuver, evaluate_maneuver, log_decision.
agent/       ReAct loop, tool specs, guardrails, streaming event generator.
app/         Streamlit UI (streamlit_app.py) + static assets for video.
tests/       27 unit tests across extractor / tools / agent. All offline.
reports/     Screening-report PDFs + preview PNGs.
checkpoints/ log_decision outputs.
logs/        demo.py agent traces per event.
```

## Tests

```bash
py -3.11 tests/test_extractor.py        # 13 tests — schema + prompts + stub VLM
py -3.11 tests/test_tools.py            #  9 tests — Foster Pc vs CSV, debris, maneuver
py -3.11 tests/test_agent.py            #  5 tests — happy path + all guardrails
```

## Assignment mapping

- **Multimodal extraction** (Session 10): `extractor/`, V1/V2 prompts,
  JSON-schema validation, confidence-gated retry.
- **Agent tool use** (Session 9): `agent/loop.py`, native Claude `tool_use`,
  allowlist, iteration cap, retry counters, checkpointing.
- **Deliverables:** screening-report PDFs × 3 (the multimodal inputs),
  agent decision JSON per event in `checkpoints/` and `logs/`, Streamlit UI
  for the screen recording.
