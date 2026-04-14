---
noteId: "043bdeb037ca11f1ac13b5fadf56819f"
tags: []

---

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Context

This directory contains course materials and a dataset — no source code yet.

**Course materials:**
- `Assignment 4.pdf` — Assignment brief: "Multimodal Agent Execution (Covers Sessions 9-10)"
- `session 9.pdf` — Lecture: Agents and Tool Use (ReAct, tool calling, guardrails)
- `Session 10.pdf` — Lecture: Multimodal AI & Structured Extraction (VLMs, extraction pipelines)

**Data files** (ESA Kelvins "Collision Avoidance Challenge" — satellite Conjunction Data Messages / CDMs):
- `kelvins_competition_data/test_data.csv` — 24,485 rows, competition test set
- `kelvins_competition_data/test_data_private.csv` — 2,168 rows, private test set
- `raw_data_2015-2019/cleanup_cdm_history_2015-2019.csv` — 199,083 rows, raw historical CDM history

All three CSVs share the same 103-column schema. Each row is one CDM for a conjunction `event_id` at a given `time_to_tca` (days to time-of-closest-approach). Key columns:
- **Target/label:** `risk` (log10 collision probability), `mission_id`, `max_risk_estimate`, `max_risk_scaling`
- **Geometry:** `miss_distance`, `relative_speed`, `relative_position_{r,t,n}`, `relative_velocity_{r,t,n}` (RTN frame)
- **Target object (`t_*`) and chaser object (`c_*`) blocks** — orbit determination quality (`*_obs_used`, `*_weighted_rms`, `*_residuals_accepted`), physical properties (`*_rcs_estimate`, `*_cd_area_over_mass`, `*_cr_area_over_mass`), Keplerian elements (`*_j2k_sma/ecc/inc`), and RTN covariance entries (`*_sigma_*`, `*_ct_r`, `*_cn_r`, …). `c_object_type` is categorical (e.g., `UNKNOWN`).
- **Space weather:** `F10`, `F3M`, `SSN`, `AP`

Events have multiple CDMs over time as `time_to_tca` decreases; the competition task is to predict final `risk` from early CDMs. Missing values appear as empty cells (load with pandas `na_values` default behavior).

There is no build, lint, or test tooling yet — the assignment implementation has not been started.

## The Assignment (what future work in this repo should deliver)

Design an **Agentic Workflow** that:
1. Feeds a complex engineering diagram or table to a multimodal AI and prompts it to extract structured data.
2. Runs an execution loop where the agent plans a sequence of **tool calls** based on the extracted data.

Deliverables: a video screen-recording + a dynamic PDF report documenting the prompt engineering, the planning/execution loop, and the extraction pipeline.

## Expected Architecture (when code is added)

The assignment combines both sessions, so an implementation should include:

- **Multimodal extraction stage** (Session 10 pattern): preprocess image → call VLM (GPT-4V / Claude 3.5 / Gemini) with few-shot structured prompt → validate JSON against a schema → retry/escalate on low confidence.
- **ReAct agent loop** (Session 9 pattern): `Thought → Action (tool_call JSON) → Observation`, iterating until a stop condition (success, max iterations, or human escalation). Keep short-term memory in the context window; persist checkpoints after each successful tool call.
- **Tool layer**: each tool defined by a JSON schema (`name`, `description`, `parameters`, `returns`). Expected tools given the engineering-extraction task: an extractor tool wrapping the VLM call, plus downstream tools chosen per the chosen diagram (e.g., `run_simulation`, `lookup_component`, `calculator`, `log_result`).
- **Guardrails**: max retry count, tool allowlist, confidence threshold for human review, max-iteration cap on the agent loop.

## Course-Specific Conventions

- The lectures recommend starting with **native API tool calling** (OpenAI functions / Claude `tool_use` blocks) for production-style code, and LangChain only for rapid prototyping.
- For extraction prompts, few-shot with domain-specific examples is the documented best practice (cited as +15–25% accuracy on engineering docs vs. zero-shot).
- Output should always be **structured JSON** validated against a schema before being passed to the next tool — do not consume raw model text downstream.
