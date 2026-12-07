# Phase 17G — Cross-Subject Comparison

**Date:** 2026-12-06  
**Cohort:** `BEC714A` (Satellite Communication / ECE), `BAD601` (Deep Learning & Reinforcement Learning / AI&ML), `BAD402` (Artificial Intelligence / CSE)  
**Runs Analyzed:** 12 live generation runs (9 IAT1 + 3 SEE)

---

## 1. Per-Subject Summary

### BEC714A (Satellite Communication / ECE)
- **Feasibility:** 10/10 slots feasible (IAT1 & SEE).
- **IAT1 Repeatability (3 runs):** 3/3 `OK`, 10/10 generated/validated/resolved, 100.0% feasible completion, `export_eligible=True`, `docx_export_ok=True` (`pdf_export_ok=False` due to local LaTeX environment, not generation).
- **SEE Validation (1 run):** `BLOCKED` (8/10 generated; `module_2_Q4` failed `DUPLICATE_QUESTION`, `module_3_Q5` failed `BLOOM_VALIDATION_FAILURE`).
- **Telemetry Profile:** Highest candidate rejection activity across runs (2, 4, 3 in IAT1; 9 in SEE) driven by `DUPLICATE_QUESTION` and `MULTIPLE_DIRECTIVES` / `BLOOM_VALIDATION_FAILURE`, and the only course with live solution truncation (`1` in IAT1 r2, `2` in SEE).
- **Strengths/Weaknesses:** Rich quantitative/visual source material (1,176 blocks) supports all 10 slots, but SEE's 3-subpart-per-question density increases sibling/paper duplicate pressure and exposes noisy topic extraction in `PlanningAgent` (e.g., sentence fragments used as topic strings).

### BAD601 (Deep Learning & Reinforcement Learning / AI&ML)
- **Feasibility:** 9/10 slots feasible (IAT1 & SEE); `module_3_Q5` (L3/CO3) is deterministically infeasible (`INSUFFICIENT_L3_EVIDENCE`).
- **IAT1 Repeatability (3 runs):** 2 runs achieved 9/9 feasible completion (9/10 planned, `BLOCKED` only on infeasible `module_3_Q5`); Run 3 achieved 8/9 feasible (8/10 planned) due to `module_3_Q6` failing `OFF_TOPIC` + `LLM_REPAIR_FAILED`.
- **SEE Validation (1 run):** 9/9 feasible completion (9/10 planned, `BLOCKED` only on infeasible `module_3_Q5`).
- **Telemetry Profile:** Moderate candidate rejections (0, 1, 4 in IAT1; 3 in SEE), primarily `COGNITIVE_DEMAND_MISMATCH` and `SCHEMA_VALIDATION_FAILURE`.

### BAD402 (Artificial Intelligence / CSE)
- **Feasibility:** 9/10 slots feasible (IAT1 & SEE); `module_2_Q4` (L3/CO2) is deterministically infeasible (`INSUFFICIENT_L3_EVIDENCE`).
- **IAT1 Repeatability (3 runs):** 3/3 achieved 9/9 feasible completion (9/10 planned, `BLOCKED` only on infeasible `module_2_Q4`).
- **SEE Validation (1 run):** 8/9 feasible completion (8/10 planned; `module_2_Q4` infeasible, `module_3_Q5` failed `BLOOM_VALIDATION_FAILURE` on opening verb `"consider"`).
- **Telemetry Profile:** High consistency in IAT1; SEE exposed Bloom verb compliance drift (`consider` mapped to `UNKNOWN` for L3).

---

## 2. Cross-Subject Comparison Table (All 12 Live Runs)

| Subject | Blueprint | Runs | Planned Completion | Feasible Completion | Candidate Rejections (Total) | HTTP Retries / Fallbacks | Truncated Solutions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BEC714A | IAT1 | 3 | 30/30 (100.0%) | 30/30 (100.0%) | 9 | 1 / 1 | 1 / 60 |
| BAD601 | IAT1 | 3 | 27/30 (90.0%) | 26/27 (96.3%) | 5 | 6 / 6 | 0 / 54 |
| BAD402 | IAT1 | 3 | 27/30 (90.0%) | 27/27 (100.0%) | 3 | 7 / 7 | 0 / 54 |
| BEC714A | SEE | 1 | 8/10 (80.0%) | 8/10 (80.0%) | 9 | 8 / 8 | 2 / 24 |
| BAD601 | SEE | 1 | 9/10 (90.0%) | 9/9 (100.0%) | 3 | 4 / 4 | 0 / 27 |
| BAD402 | SEE | 1 | 8/10 (80.0%) | 8/9 (88.9%) | 6 | 4 / 4 | 0 / 24 |

## 3. Provider & Infrastructure Observations
- Actual execution rotated across two configured providers/models: `nvidia_nim` (`nvidia/nemotron-3.5-super-vl-120b-a12b`) and `groq` (`openai/gpt-oss-120b`).
- Every HTTP retry recorded in `llm_call_events` corresponded to a `fallback_from_endpoint` rotation under a shared `call_id` / `logical_call_id` with distinct `attempt_record_id`s.
- All 12 diagnostic files remained well below the `512 KiB` limit (`201,146` to `315,332` bytes), with `diag_truncated=False` across all 12 runs and `evaluation_provenance.contract_version="17C-v1-baseline"` recorded on every run.
