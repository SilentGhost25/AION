# Phase 17N — Controlled Cross-Subject Acceptance Report

**Date:** 2026-12-06  
**Run Register:** [PHASE17N_LIVE_RUN_REGISTER.csv](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/docs/PHASE17N_LIVE_RUN_REGISTER.csv)  
**Experiment Scope:** 12 fresh live generation runs (9 IAT1 + 3 SEE) across `BEC714A`, `BAD601`, `BAD402` under the combined Phase 17J–17M codebase. Zero production code changes.  
**Decision:** **PARTIAL**

---

## 1. Per-Subject & Format Summary

| Subject | Blueprint | Runs | `OK` Papers | Planned Completion (Validated/Planned) | Feasible Completion (Validated/Feasible) | `17I-v2-evidence-aware` Provenance |
| --- | --- | --- | --- | --- | --- | --- |
| BEC714A | IAT1 | 3 | 0/3 | 26/30 (86.7%) | 26/30 (86.7%) | 3/3 (`evidence_text_supplied=True`) |
| BAD601 | IAT1 | 3 | 0/3 | 26/30 (86.7%) | 26/27 (96.3%) | 3/3 (`evidence_text_supplied=True`) |
| BAD402 | IAT1 | 3 | 0/3 | 27/30 (90.0%) | 27/27 (100.0%) | 3/3 (`evidence_text_supplied=True`) |
| BEC714A | SEE | 1 | 0/1 | 9/10 (90.0%) | 9/10 (90.0%) | 1/1 (`evidence_text_supplied=True`) |
| BAD601 | SEE | 1 | 0/1 | 9/10 (90.0%) | 9/9 (100.0%) | 1/1 (`evidence_text_supplied=True`) |
| BAD402 | SEE | 1 | 0/1 | 9/10 (90.0%) | 9/9 (100.0%) | 1/1 (`evidence_text_supplied=True`) |

---

## 2. Special Forensic Checks (Phase 17G Targets)

| Target | Phase 17G Failure | Phase 17N Status | Classification | Evidence |
| --- | --- | --- | --- | --- |
| 1. `BEC714A` SEE `module_2_Q4` | `DUPLICATE_QUESTION` + fragment topic | `module_2_Q4` passed; `module_1_Q1` failed `DUPLICATE_QUESTION` | **Improved but unresolved** | `paper_266a1c5bc160` |
| 2. `BEC714A` SEE `module_3_Q5` | `BLOOM_VALIDATION_FAILURE` (`a`) | Passed; 0 Bloom failures in SEE | **Fixed** (within cohort) | `paper_266a1c5bc160` |
| 3. `BAD402` SEE `module_3_Q5` | `BLOOM_VALIDATION_FAILURE` (`consider`) | Passed; `BAD402` SEE hit 9/9 feasible | **Fixed** (within cohort) | `paper_457453f5a0d9` |
| 4. `BAD601` IAT1 `module_3_Q6` | False-positive `OFF_TOPIC` | Passed in 4/4 `BAD601` runs | **Not reproduced / Fixed** | `paper_1cba631f2e3d`, `paper_e0dcccb45d2f`, `paper_e7d9b057e5e0`, `paper_c6cef093447b` |
| 5. `BAD601` `module_3_Q5` | `INSUFFICIENT_L3_EVIDENCE` | Blocked in 4/4 runs | **Preserved (Fail-closed)** | `paper_1cba631f2e3d`, `paper_e0dcccb45d2f`, `paper_e7d9b057e5e0`, `paper_c6cef093447b` |
| 6. `BAD402` `module_2_Q4` | `INSUFFICIENT_L3_EVIDENCE` | Blocked in 4/4 runs | **Preserved (Fail-closed)** | `paper_15c6d747fd81`, `paper_db680d5ae2a5`, `paper_fb42e71142ea`, `paper_457453f5a0d9` |
| 7. Solution-preview truncation | Conflated with `persisted_solution_len` | 3 SEE previews truncated at 1214; `persisted_solution_len == original_solution_len`, `persisted_solution_truncated=False` | **Fixed** | `paper_266a1c5bc160` (`module_4_Q8(b,c)`, `module_5_Q10(a)`) |

---

## 3. Acceptance Criteria Assessment
- **Source-feasibility handling:** No regression (`BAD601` `module_3_Q5` and `BAD402` `module_2_Q4` remained fail-closed).
- **Bloom validation:** Not weakened; scenario-first L3 failures dropped to 0 in SEE.
- **Evidence-aware evaluation provenance:** `17I-v2-evidence-aware` (`evidence_text_supplied=True`) recorded on 12/12 runs.
- **Solution-integrity separation:** Verified live in `paper_266a1c5bc160`.
- **Diagnostic size ceiling:** All 12 artifacts within `512 KiB` (`204,075`–`341,551` bytes, `diag_truncated=False`).
- **Remaining blocker preventing `ACCEPT`:** `BEC714A` IAT1 regressed from `3/3 OK` (17G) to `0/3 OK` (17N) due to `EvaluationAgent` still penalizing `subpart_topic != parent_topic` (`module_1_Q2`, `module_4_Q7`), a malformed topic fragment in `module_2_Q3` (`"orbital period of satellite 2 is 1"`), and `module_1_Q1` duplicate topic assignment.
