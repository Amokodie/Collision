---
noteId: "8168447037d211f1ac13b5fadf56819f"
tags: []

---

# HANDOFF — Assignment 4: Multimodal Agent Execution

**Purpose of this file.** You (Claude, in a new chat) are continuing a project that was planned in a previous conversation. This brief contains every decision that was locked and the exact next action. Read this file and `Assignment4_Project_Plan.pdf` before doing anything else. Do not re-litigate decisions; do not start from scratch.

---

## 1. One-paragraph context

This is **Assignment 4** for the course "Artificial Intelligence and Advanced Large Models" (Sessions 9 and 10). The assignment requires a multimodal agent workflow: feed a complex engineering diagram or table to a VLM, extract structured data, and run an agent execution loop that plans tool calls based on the extracted data. Deliverables are a screen-recording video and a dynamic PDF report.

The chosen domain is **orbital mechanics — predicting collision probability and avoidance for LEO satellites with untracked space debris**. The source data is real: the ESA Kelvins Collision Avoidance Challenge CDM dataset (2019). The multimodal artifact is a rendered one-page Conjunction Screening Report built from selected CDM rows; the agent consumes this, reasons about both catalogued and untracked debris risk, and decides whether to maneuver.

## 2. Locked decisions (do not re-open)

| Question | Decision |
|---|---|
| Engineering domain | Orbital mechanics — LEO collision probability and avoidance with untracked debris reasoning |
| Source data | ESA Kelvins Collision Avoidance Challenge CSVs (`test_data.csv`, `test_data_private.csv`) |
| Multimodal artifact | One-page Conjunction Screening Report PDF rendered per event: header table, orbital-elements table, state/covariance table, B-plane plot, disclaimer footer |
| Tool framework | Native Claude `tool_use` (Anthropic SDK). No LangChain. |
| Collision probability method | Foster 2D short-encounter formula |
| Untracked debris model | Lookup table derived from published ORDEM / MASTER representative values. Documented as representative, not live-queried. |
| Maneuver model | Along-track impulsive burn (phase shift) |
| Video | Storyboard / script produced by Claude; recording done by the user on their own machine |
| Model | Claude Sonnet 4.5 for both VLM extraction and agent reasoning (single-model, unless multi-model ablation is later requested as a stretch goal) |
| Extraction prompt approach | Build two prompts (V1 zero-shot, V2 few-shot) and A/B-test them — Session 10 slide 18 pattern |
| Number of test events | Three: one high-risk escalation sequence (e.g. event 538), one low-miss-distance stable-high-risk, one initially-alarming-but-resolves-benign |

## 3. Source data summary (already inspected)

- **`test_data.csv`** — 24,484 rows, 103 columns, 2,167 unique `event_id` values, up to 17 CDMs per event.
- **`test_data_private.csv`** — 2,168 rows, same schema.
- Key columns: `event_id`, `time_to_tca` (days), `miss_distance` (m), `risk` = log10(Pc), `relative_position_{r,t,n}`, `relative_velocity_{r,t,n}`, `relative_speed`, covariance blocks `t_c*_*` (target = primary) and `c_c*_*` (chaser = secondary), orbital elements `t_j2k_{sma,ecc,inc}` and `c_j2k_{sma,ecc,inc}`.
- Risk range: -30 to -1.53 (log10 scale). Miss distances 17 m to 65 km. Time-to-TCA 2–7 days.
- Covariance fields in the CSV are a mix of sigmas and correlation coefficients; reconstruct full 6×6 covariance matrices from both before any Pc computation. **Verify the reconstruction by recomputing `miss_distance` from `relative_position_{r,t,n}` — it must match the CSV value.**

## 4. Architecture (locked)

Two-stage pipeline:

**Stage A — Multimodal extraction (Session 10 pattern):** screening-report PDF → preprocess (deskew, normalize) → Claude Sonnet 4.5 vision call with few-shot structured prompt → JSON output → schema validation → confidence-gated retry or escalation.

**Stage B — ReAct agent loop (Session 9 pattern):** extracted JSON becomes the initial observation. Agent plans tool calls (Thought → Action → Observation) to answer: *Given this conjunction and the presence of untracked debris in this orbit regime, is a maneuver required, and if so, what maneuver?*

The extraction stage is itself exposed as a tool (`extract_screening_report`) so the agent can re-invoke it mid-loop.

## 5. Tool layer (six tools)

1. `extract_screening_report(image_path)` — wraps the VLM call; returns JSON with per-field confidence.
2. `compute_pc(state_p, state_s, cov_p, cov_s, hbr)` — Foster 2D Pc. Cross-check against the `risk` column.
3. `assess_untracked_debris_flux(altitude, inclination)` — ORDEM/MASTER-style lookup; returns an inflation factor for effective Pc.
4. `propose_maneuver(state, delta_v_budget, target_miss_increase)` — along-track impulsive burn.
5. `evaluate_maneuver(maneuver, geometry)` — recomputes Pc post-burn.
6. `log_decision(summary)` — checkpoint + stop-and-report.

Every tool returns `{ok, data, error, confidence}`. The agent never consumes raw model text downstream — only validated JSON.

## 6. Guardrails (Session 9 slides 20–25)

- Schema check on extracted JSON (jsonschema + type checks)
- Tool allowlist: exactly the six above; reject any other tool name
- Max 8 agent iterations, then escalate
- Per-field extraction confidence < 0.7 triggers re-prompt; max 2 retries
- Per-tool retry count: 3, then fall back to `log_decision` with partial data
- Checkpoint JSON saved after every successful tool call (resumable)
- Any hard failure → halt + write escalation record

## 7. What has already been produced

- Project plan as `Assignment4_Project_Plan.pdf` (6 pages, 12 sections) — **reviewed and approved by the user**. Read this first.
- Dataset inspected and confirmed as the Kelvins 2019 release.
- Event 538 identified as a candidate high-risk escalation event. Final three events still to be selected in Build Order Step 1.

No code has been written yet.

## 8. Files the user will upload to the new chat

Expected (match filenames exactly when referencing):
- `HANDOFF.md` (this file)
- `Assignment4_Project_Plan.pdf`
- `test_data.csv`
- `test_data_private.csv`
- `session_9.pdf` — lecture on Agents and Tool Use
- `Session_10.pdf` — lecture on Multimodal AI & Structured Extraction
- `Assignment_4.pdf` — the assignment brief
- `CLAUDE.md` — repository conventions

If any file is missing, ask the user for it before proceeding.

## 9. Build order (resume here)

Estimated total: one focused working day.

1. **Select three events; build screening-report renderer** (~2.5 h) → Python module + three PDF artifacts. **← START HERE.**
2. Define JSON schema; implement extractor tool (V1 + V2 prompts) (~1.5 h) → `extractor/` with passing unit tests.
3. Implement five downstream physics / logic tools (~2 h) → `tools/` with unit tests.
4. Implement ReAct agent loop with guardrails (~1.5 h) → `agent/` module.
5. Wire end-to-end demo; structured logging (~0.5 h) → `demo.py` + log files per event.
6. Build evaluation harness; compute metrics; ablations (~1 h) → `eval/` module + metrics JSON.
7. Generate dynamic PDF report from logs (~1.5 h) → final report PDF.
8. Write video script / storyboard; README (~0.5 h) → `video_script.md`, `README.md`.

## 10. Immediate next action

Begin **Build Order Step 1**:

1. Read `Assignment4_Project_Plan.pdf` in full.
2. Load both CSVs. Verify row counts (24,484 and 2,168) and the 103-column schema.
3. For each of the 2,167 events, compute: final-CDM `risk`, minimum `miss_distance` across the sequence, number of CDMs, and risk trajectory.
4. Propose three concrete `event_id` values matching the three regimes listed in Section 2 of this handoff. Show the user the candidate events with their trajectories before rendering any PDFs.
5. Once the user confirms the three events, build the screening-report renderer (Python module using matplotlib for the B-plane plot and reportlab for the page). Emphasise: reconstruct covariances correctly and verify by back-computing miss distance.

## 11. Style and process notes

- Use the `pdf` skill for any PDF generation; read `/mnt/skills/public/pdf/SKILL.md` before producing PDFs.
- Verify every PDF by rasterising a page and visually inspecting it before handing back to the user. Do not assume reportlab output is correct — the previous chat had layout bugs that were caught only by visual inspection.
- Any table in a reportlab PDF must use `Paragraph` objects inside cells so text wraps within column widths.
- Keep responses focused and concise. Write prose in paragraphs, not bullet lists, unless the information is genuinely enumerable.
- The user is comfortable with orbital-mechanics vocabulary; do not over-explain standard concepts (TCA, Pc, covariance, RTN frame, etc.).
- Physics tools must be real but simplified — every simplification must be stated explicitly in the final report.

## 12. Do not

- Do not re-open the locked decisions in Section 2.
- Do not use LangChain; use the Anthropic SDK directly.
- Do not consume raw model text as downstream input — validate JSON first.
- Do not fabricate ESA data or debris-flux values — use the CSV and the documented lookup table.
- Do not silently modify the CSVs or any user-uploaded file.

---

*End of handoff. Proceed to Section 10.*
