# Phase 17B — Baseline Instrumentation Audit

**Date:** 2026-12-05  
**Mode:** Strictly **READ-ONLY** audit against [PHASE17A_MEASUREMENT_SPECIFICATION.md](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/docs/PHASE17A_MEASUREMENT_SPECIFICATION.md).  
**Frozen Reference Runs (Phase 16F):** `BEC714A` (`paper_df2b532ad935`), `BAD601` (`paper_b6265effd6ab`), `BAD402` (`paper_2f2189ff8729`).

---

## 1. Frozen Baseline Verification

| Check | Verified Value |
|---|---|
| Side-app (`AION_API_SIDE_APP`) Git status | Not a Git repository (`fatal: not a git repository`) |
| Full `pytest` suite (`python -m pytest tests -q`) | **`131 passed`** (`0` failed, `0` skipped) |
| `QuestionNormalizer()._enable_rewrite` | `False` (shadow-only) |
| `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv` | `42` rows, **`42/42` `HUMAN_DECISION=PENDING`** |
| Original `AION` repository | `HEAD` = **`207e3278`**, `git status --short` clean |

---

## 2. Metric-by-Metric Instrumentation Matrix

Status definitions: **`Available`** (reliably calculable from persisted evidence), **`Partial`** (calculable with limitations/incomplete coverage), **`Unavailable`** (required information not persisted).

### 2.1 Generation Quality Metrics

| Metric | Status | Source File & Field(s) | Persisted? | Missing Info / Limitations & Bias |
|---|---|---|---|---|
| `G_score` | **`Partial`** | `workspace/runs/<id>.json`: `questions[].sub_questions[].text`, `plans[].sub_parts[].evidence_refs[]`, PDF `TextBlock`s | Yes (texts & refs) | `evidence_refs[].preview` is truncated to `160` chars in trace; full `TextBlock`s require reading PDF/cache. `BAD601 M3 Q5` & `BAD402 M2 Q4` have no generated text (blocked). |
| `B_align` | **`Partial`** | `questions[].sub_questions[].text` & `bloom`; `normalization_report.records[].subpart_assessments[].verified_bloom` | Yes | Automated `verified_bloom` is a shadow-normalizer output (heuristic when `llm_calls=0`, e.g., `BEC714A`), not independent ground truth. True `B_align` requires independent rubric/human review. |
| `D_shadow` | **`Available`** (for generated) | `normalization_report.records[].subpart_assessments[].original_difficulty`, `telemetry.normalization.by_original_difficulty` | Yes | Covers all `56` generated subparts (`20+18+18`); unavailable for blocked slots (`2` slots / `4` subparts). |
| `C_score` | **`Available`** (for generated) | `questions[].sub_questions[].text`, `text_truncated` | Yes | `0/56` subparts had `text_truncated=True` in Phase 16F; requires independent rubric scoring. |
| `Sol_score` | **`Partial`** | `questions[].sub_questions[].solution`, `solution_truncated` | Truncated >1200 chars | **`6/56` (`10.7%`) solutions truncated** (`BEC714A`: `1/20`, `BAD601`: `1/18`, `BAD402`: `4/18`) due to `DEFAULT_MAX_STR_LEN=1200` in `run_diagnostics.py`. Truncated solutions cannot be fully verified for end-to-end correctness. |
| `MS_valid` | **`Available`** (for generated) | `questions[].sub_questions[].marking_scheme`, `marks` | Yes | Sum-to-marks check is `100%` calculable (`56/56`); rubric specificity requires qualitative review. |

### 2.2 Repeatability Metrics

| Metric | Status | Source File & Field(s) | Persisted? | Missing Info / Limitations & Bias |
|---|---|---|---|---|
| Planned-slot completion | **`Available`** | `qa_report.validated_slots`, `qa_report.planned_slots` | Yes | Exact (`10/10`, `9/10`, `9/10`). |
| Feasible-slot completion | **`Available`** | `qa_report.validated_slots`, `planned_slots - len(insufficient_l3_evidence_slots_unique)` | Yes | Requires independent Phase 16A/16D feasibility justification (`10/10`, `9/9`, `9/9`). |
| Planning stability | **`Available`** (multi-run) | `plans[].slot_id`, `topic`, `sub_parts[].evidence_refs[].constituent_block_ids` | Yes | Calculable once $N \ge 3$ runs exist; Phase 16F has $N=1$ per course. |
| Topic/evidence stability | **`Available`** (multi-run) | `plans[].sub_parts[].topic`, `evidence_refs[]` | Yes | Calculable once $N \ge 3$ runs exist. |
| Duplicate rate | **`Unavailable`** (retry-level) / **`Available`** (terminal) | `writing_failures[].failure_code == "DUPLICATE_QUESTION"` | Terminal only | `WritingAgent` retries (`attempts 1..3`) that later succeed or fail are **not** persisted (`attempt` count & rejected candidates absent). |
| Refinement rate | **`Available`** | `telemetry.evaluation.failures`, `telemetry.evaluation.evaluated`, `telemetry.refinement.resolved` | Yes | Slot-level only (not subpart-level). |
| Latency | **`Available`** | `telemetry.total_elapsed_seconds`, `telemetry.writing.elapsed_seconds`, `audit_report.elapsed_seconds`, `refinement_report.elapsed_seconds`, `normalization_report.elapsed_seconds` | Yes | `PlanningAgent` elapsed seconds is not separately recorded (can be inferred only as residual). |
| API call efficiency | **`Partial`** | `audit_report.api_calls`, `refinement_report.llm_repairs`, `normalization_report.llm_calls` | Partial | **`WritingAgent` `api_calls` and `provider`/`model_name` are NOT persisted** anywhere in `workspace/runs/<id>.json`. |
| Export eligibility | **`Available`** | `export_gate.export_eligible`, `qa_report.status` | Yes | PDF/DOCX byte sizes and page counts are only recorded by the external test runner, not inside `workspace/runs/<id>.json`. |

### 2.3 Failure Attribution Metrics

| Category | Status | Source File & Field(s) | Limitations |
|---|---|---|---|
| `SOURCE_FEASIBILITY` | **`Available`** | `writing_failures[].failure_code == "INSUFFICIENT_L3_EVIDENCE"` + PDF source audit | Must be paired with source-inspection proof (Phase 16A) so false negatives are not misattributed. |
| `PLANNING_EXTRACTION` | **`Partial`** | `telemetry.planning.fallback_modules`, `plans[]` | Requires cross-referencing source PDF `TextBlock`s. |
| `EVIDENCE_SELECTION` | **`Partial`** | `plans[].sub_parts[].evidence_refs[]` | Requires comparing selected `block_id`s against module `TextBlock`s. |
| `WRITING_GENERATION` | **`Partial`** | `writing_failures[]` | Terminal failure code/detail persisted; intermediate failed attempts & rejected candidate texts are **not** persisted. |
| `EVALUATION_FALSE_POSITIVE` / `NEGATIVE` | **`Partial`** | `audit_report.verdicts[]`, `questions[]` | Calculable only via independent audit of `EvaluationAgent` pass/fail against `questions[]` & `evidence_refs[]`. |
| `REFINEMENT_FAILURE` | **`Available`** | `refinement_report.outcomes[]`, `refinement_report.unresolved_slots` | Terminal outcomes persisted; intermediate repair prompts/attempts not persisted. |
| `PROVIDER_INFRASTRUCTURE` | **`Unavailable`** | `writing_failures[]` (`CALLER_TIMEOUT`/`CALLER_ERROR`), `audit_report.degraded_mode` | Provider name, model ID, HTTP status, and transient retry errors that succeeded on retry are **not** persisted. |

---

## 3. Phase 16F Retrospective Measurement Results ($N=1$ per Course)

*(Descriptive baseline only — statistical repeatability cannot be claimed from $N=1$ run per course.)*

| Metric | `BEC714A` (`paper_df2b532ad935`) | `BAD601` (`paper_b6265effd6ab`) | `BAD402` (`paper_2f2189ff8729`) |
|---|---|---|---|
| `planned_slots` / `feasible_slots` | `10` / `10` | `10` / `9` (`M3 Q5` source-infeasible) | `10` / `9` (`M2 Q4` source-infeasible) |
| Planned-slot completion | `10/10` (`100%`) | `9/10` (`90%`) | `9/10` (`90%`) |
| Feasible-slot completion | `10/10` (`100%`) | `9/9` (`100%`) | `9/9` (`100%`) |
| `generated_subparts` / `assessed_subparts` | `20` / `20` | `18` / `18` | `18` / `18` |
| `text_truncated` / `solution_truncated` | `0/20` / `1/20` | `0/18` / `1/18` | `0/18` / `4/18` |
| `MS_valid` (marks sum == target) | `20/20` (`100%`) | `18/18` (`100%`) | `18/18` (`100%`) |
| `D_shadow` (slot-level `D1/D2/D3/D4`) | `1 / 4 / 5 / 0` | `1 / 3 / 4 / 1` | `1 / 3 / 5 / 0` |
| Refinement rate (`flagged / evaluated`) | `5/10` (`50%`, `5/5` repaired) | `0/9` (`0%`) | `0/9` (`0%`) |
| `eval_api_calls` / `ref_llm_repairs` / `norm_llm_calls` | `1` / `5` / `0` | `1` / `0` / `1` | `1` / `0` / `1` |
| `writing_api_calls` / `provider` | **Unavailable** | **Unavailable** | **Unavailable** |
| `total_elapsed_seconds` (`writing` s) | `89.667s` (`61.037s`) | `46.905s` (`42.394s`) | `52.024s` (`46.056s`) |
| `export_eligible` | `True` | `False` (`M3 Q5` blocked) | `False` (`M2 Q4` blocked) |

---

## 4. Missing Telemetry Inventory

1. **`provider` & `model_name`:** Completely absent from `workspace/runs/<id>.json`.
2. **`WritingAgent` `api_calls`, per-subpart `attempts` (`1..3`), and rejected candidate texts:** Not persisted (`writing_telemetry` only logs `questions_generated`, `failures`, `elapsed_seconds`).
3. **Full untruncated `solution` strings:** `6/56` solutions truncated at `1200` chars (`DEFAULT_MAX_STR_LEN`).
4. **Full `TextBlock` text in `evidence_refs`:** Only `160`-char `preview` is persisted in `plans[]`.
5. **Per-agent timing for `PlanningAgent`:** Not separately timed in `telemetry`.

---

## 5. Denominator Integrity Findings

- **Confirmed Consistent:** `qa_report.planned_slots` (`10`), `telemetry.normalization.planned` (`10`), and `telemetry.checking.planned` (`10`) all include blocked slots; `telemetry.normalization.slot_accounting` accounts for all `10` slots (`ASSESSED` vs `GENERATION_FAILED`).
- **Scope Difference (Not a Bug, Must Be Kept Explicit):** `telemetry.evaluation.evaluated` (`10`, `9`, `9`) and `telemetry.normalization.assessed` (`10`, `9`, `9`) use `generated_slots` as their denominator, whereas `qa_report.validated_slots / planned_slots` uses `planned_slots`. No double counting or omitted failed slots were found.

---

## 6. Measurement Reliability Limitations

1. **$N=1$ Sample Size:** Three single runs cannot establish variance, provider stability, or stochastic failure rates.
2. **Shadow-Normalizer Heuristic Mode:** When `norm_llm_calls == 0` (`BEC714A`), `verified_bloom` and `D_shadow` reflect heuristic rules rather than independent LLM/human judgment.
3. **Solution Truncation Bias:** `4/18` solutions in `BAD402` are truncated, biasing retrospective `Sol_score` completeness downward unless evaluated from live response payloads.

---

## 7. Ranked Minimal Instrumentation Additions (Deferred — Do Not Implement in 17B)

1. **Rank 1 (High):** Persist `provider`, `model_name`, `writing_api_calls`, and per-subpart `attempt_count` in `telemetry.writing` (enables Phase 17D provider & retry-efficiency measurement).
2. **Rank 2 (High):** Persist bounded (`<= 400` chars) `rejected_candidates` (`attempt`, `failure_code`, `matched_prefix`) on failed/retried subparts (enables retry-level `Duplicate rate` and `WRITING_GENERATION` attribution).
3. **Rank 3 (Medium):** Raise `solution` cap in `run_diagnostics.py` (e.g., `2400` chars) or store `solution` hash/length so `Sol_score` is never blind to truncated steps.
4. **Rank 4 (Low):** Add `planning.elapsed_seconds` to `telemetry.planning`.

---

## 8. Confirmed Findings vs. Assumptions

- **Confirmed Facts:** All field names, counts (`131 passed`, `56` generated subparts, `6` truncated solutions, `0` truncated question texts, `56/56` valid marking schemes, absence of `provider`/`model_name`/`writing_api_calls`), and denominator alignments were directly observed in `run_diagnostics.py` and the three Phase 16F JSON traces.
- **Assumptions / Deferred:** True `G_score`, `B_align`, `C_score`, and `Sol_score` values for the `56` generated subparts have not yet been scored (scheduled for **Phase 17C**).
