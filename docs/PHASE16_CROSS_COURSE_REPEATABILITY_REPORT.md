# Phase 16 — Cross-Course Repeatability and Regression Acceptance Report

**Date:** 2026-12-05  
**Scope:** Controlled sequential live repeatability across `BEC714A` (ECE), `BAD601` (AI&ML), and `BAD402` (CSE), full `pytest` regression suite, and cross-course invariant verification.  
**Constraints Observed:** No blueprint changes, no evidence fabrication, no validation weakening, `QuestionNormalizer` kept in shadow-only mode (`_enable_rewrite = False`), `42` pending human labels untouched, and original `AION` repository untouched at `HEAD` `207e3278` (clean).

---

## 1. Per-Course Verdicts

| Course | Subject / Dept | Run ID (`paper_id`) | Source PDF SHA-256 Prefix | Status | Planned / Generated / Validated / Assessed | Unresolved Slots | PDF Export | DOCX Export | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `BEC714A` | ECE | `paper_4719d07d4138` | `68c9fe0be752695b` | `OK` | `10 / 10 / 10 / 10` | `0` | `HTTP 200` (`250,329` bytes, `8` pages, `28,177` chars) | `HTTP 200` (`122,188` bytes, `1` table, `1` paragraph) | **`GENERATION_PASS`** |
| `BAD601` | AI&ML | `paper_0499e5e72640` | `5be5862a18b72b6a` | `BLOCKED` | `10 / 8 / 8 / 8` | `2` (`module_2_Q4`, `module_3_Q5`) | `SKIPPED_BLOCKED` (`export_eligible=False`) | `SKIPPED_BLOCKED` (`export_eligible=False`) | **`GENERATION_BLOCKED_BY_SOURCE`** |
| `BAD402` | CSE | `paper_56f70c7eb22b` | `5f3d7a3bd561c674` | `BLOCKED` | `10 / 9 / 9 / 9` | `1` (`module_2_Q4`) | `SKIPPED_BLOCKED` (`export_eligible=False`) | `SKIPPED_BLOCKED` (`export_eligible=False`) | **`GENERATION_BLOCKED_BY_SOURCE`** |

---

## 2. Course-by-Course Execution & Telemetry Details

### 2.1 `BEC714A` (`paper_4719d07d4138`) — `GENERATION_PASS`
- **Wall / Pipeline Time:** `80.5s` wall (`80.406s` total elapsed; writing `57.504s`)
- **Questions SHA-256:** `8eea60e6693a1cd294228b432b7be79af619f144b49ba610e32ac54af8e23a87`
- **Planning Telemetry:** `plans_count=10`, `visual_count=5`, `fallback_modules=[]`, `insufficient_l3_evidence_slots=[]`
- **Writing / Evaluation / Refinement:** `questions_generated=10`, `writing_failures=[]`, `evaluated=10`, `evaluation_failures=4`, `refinement_flagged=4`, `refinement_resolved=10`, `refinement_unresolved=0`
- **Normalizer (Shadow):** `mode="shadow"`, `planned=10`, `assessed=10`, `by_accounting_status={"ASSESSED": 10}`, `by_status={"ACCEPT_UNCHANGED": 10}`, `by_original_difficulty={"D1": 1, "D2": 4, "D3": 5}`, `llm_calls=0`, `elapsed_seconds=0.004`
- **Artifacts:**
  - `workspace/runs/paper_4719d07d4138.json`
  - `workspace/generated_papers/Phase16_BEC714A_paper_4719d07d4138.pdf`
  - `workspace/generated_papers/Phase16_BEC714A_paper_4719d07d4138.docx`
- **Topic Observation:** `module_5_Q10` (`CO5`, `L6`) cleanly received `Effect of Altitude` (`(a)`) and `Effect of Latitude` (`(b)`). Sentence-fragment topics still appeared in `module_2_Q3` (`If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore` / `Refer to Problem 2.15 for the derivation of this expression`), `module_2_Q4(b)` (`Please note: In Problems 2`), `module_3_Q5`, `module_3_Q6`, and `module_5_Q9`, but all 10 slots were supported by evidence and passed evaluation/refinement cleanly.

### 2.2 `BAD601` (`paper_0499e5e72640`) — `GENERATION_BLOCKED_BY_SOURCE`
- **Wall / Pipeline Time:** `47.0s` wall (`46.885s` total elapsed; writing `42.623s`)
- **Questions SHA-256:** `b844976f9f462948ab50b66919e562f96c20357af74dac56fc8901999ba0f18c`
- **Planning Telemetry:** `plans_count=10`, `visual_count=4`, `fallback_modules=[]`, `insufficient_l3_evidence_slots=["module_2_Q4(a)", "module_2_Q4(b)", "module_3_Q5(a)", "module_3_Q5(b)"]`
- **Writing / Evaluation / Refinement:** `questions_generated=8`, `writing_failures=2` (`module_2_Q4`: `INSUFFICIENT_L3_EVIDENCE`, `module_3_Q5`: `INSUFFICIENT_L3_EVIDENCE`), `evaluated=8`, `evaluation_failures=0`, `refinement_resolved=8`, `refinement_unresolved=0`
- **QA Gate:** `status="BLOCKED"`, `blocked_reasons=["WRITING_FAILURES", "MISSING_EXPECTED_SLOT:module_2_Q4", "MISSING_EXPECTED_SLOT:module_3_Q5"]`, `export_eligible=False`
- **Normalizer (Shadow):** `mode="shadow"`, `planned=10`, `assessed=8`, `by_accounting_status={"ASSESSED": 8, "GENERATION_FAILED": 2}`, `by_status={"ACCEPT_UNCHANGED": 8}`, `by_original_difficulty={"D1": 1, "D2": 2, "D3": 5}`, `llm_calls=1`, `elapsed_seconds=1.125`
- **Blocked L3 Slots Analysis:** Under the Phase 15C/15D `_supports_l3_application` gate:
  - `module_2_Q4` (`CO2`, `L3`) selected `Here, the value of 29 should have been predicted at 79, then` (`(a)`) and `K folds cross-validation` (`(b)`), and failed closed with `INSUFFICIENT_L3_EVIDENCE`.
  - `module_3_Q5` (`CO3`, `L3`) selected `Shallow Learning` (`(a)`) and `Deep Learning` (`(b)`), and failed closed with `INSUFFICIENT_L3_EVIDENCE`.
- **Artifact:** `workspace/runs/paper_0499e5e72640.json`

### 2.3 `BAD402` (`paper_56f70c7eb22b`) — `GENERATION_BLOCKED_BY_SOURCE`
- **Wall / Pipeline Time:** `50.03s` wall (`49.885s` total elapsed; writing `46.053s`)
- **Questions SHA-256:** `e5623fd48b7bc212a15764769694c9c951c9e9da86cf45ed91f38138fe8ee209`
- **Planning Telemetry:** `plans_count=10`, `visual_count=4`, `fallback_modules=[]`, `insufficient_l3_evidence_slots=["module_2_Q4(a)", "module_2_Q4(b)"]`
- **Writing / Evaluation / Refinement:** `questions_generated=9`, `writing_failures=1` (`module_2_Q4`: `INSUFFICIENT_L3_EVIDENCE`), `evaluated=9`, `evaluation_failures=0`, `refinement_resolved=9`, `refinement_unresolved=0`
- **Module 3 Recovery Confirmed:** `module_3_Q5` (`CO3`, `L3`, topics `Intelligent Agents` / `Agents and environment`) generated, validated, and was `ASSESSED` in `normalization_telemetry`.
- **QA Gate:** `status="BLOCKED"`, `blocked_reasons=["WRITING_FAILURES", "MISSING_EXPECTED_SLOT:module_2_Q4"]`, `export_eligible=False`
- **Normalizer (Shadow):** `mode="shadow"`, `planned=10`, `assessed=9`, `by_accounting_status={"ASSESSED": 9, "GENERATION_FAILED": 1}`, `by_status={"ACCEPT_UNCHANGED": 9}`, `by_original_difficulty={"D1": 1, "D2": 3, "D3": 5}`, `llm_calls=0`, `elapsed_seconds=0.004`
- **`/api/regenerate-slot` Fail-Closed Verification:** Calling `POST /api/regenerate-slot` for `module_2_Q4` on `paper_56f70c7eb22b` resolved the canonical stored plan from `_PAPER_STORE[paper_id]["context"].plans` (`backend/app.py` lines 197–212) and returned **HTTP 422**:
  - `{"error": "Slot module_2_Q4 cannot be regenerated: Module 2 lacks sufficient L3 procedural or quantitative evidence for module_2_Q4.", "failure_code": "INSUFFICIENT_L3_EVIDENCE", "success": False}`
- **Artifact:** `workspace/runs/paper_56f70c7eb22b.json`

---

## 3. Regression Test Results

| Suite / Command | Result |
|---|---|
| `python -m pytest tests -q` | **`111 passed`** (`0` failed, `0` skipped, `1` pytest cache permission warning) |
| `python -m pytest tests/test_phase15b_planning_suitability.py tests/test_phase15c_l3_sufficiency.py tests/test_phase15d_audit.py tests/test_evaluation_subpart_topics.py -q` | **`28 passed`** (`0` failed, `0` skipped) |

---

## 4. Invariant Verification

| Invariant | Verified Value |
|---|---|
| `QuestionNormalizer()._enable_rewrite` | `False` (shadow-only across all 3 runs) |
| `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv` | `42` rows, `42` `HUMAN_DECISION=PENDING` (unchanged) |
| Original `AION` repository (`c:\Users\Tarun J\OneDrive\Desktop\AION`) | `HEAD` = `207e3278`, `git status --short` clean (unchanged) |
