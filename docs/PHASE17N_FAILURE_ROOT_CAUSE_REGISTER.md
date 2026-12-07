# Phase 17N — Failure Root-Cause Register

**Date:** 2026-12-06  
**Scope:** All unresolved/blocked slots across the 12 Phase 17N live runs.

---

| ID | Course / Exam | `paper_id` | Slot | Failure / Code | Origin | Root Cause & Forensic Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| N-01 | BAD601 / IAT1 & SEE | `paper_1cba631f2e3d`, `paper_e0dcccb45d2f`, `paper_e7d9b057e5e0`, `paper_c6cef093447b` | `module_3_Q5` | `INSUFFICIENT_L3_EVIDENCE` | PlanningAgent | Expected fail-closed source-feasibility block. |
| N-02 | BAD402 / IAT1 & SEE | `paper_15c6d747fd81`, `paper_db680d5ae2a5`, `paper_fb42e71142ea`, `paper_457453f5a0d9` | `module_2_Q4` | `INSUFFICIENT_L3_EVIDENCE` | PlanningAgent | Expected fail-closed source-feasibility block. |
| N-03 | BEC714A / IAT1 (r1) | `paper_1cb75783e859` | `module_1_Q2` | `OFF_TOPIC` → `LLM_REPAIR_FAILED` | EvaluationAgent + RefinementAgent | Evaluator flagged subpart `(b)` (`Kepler's Third Law`) as `OFF_TOPIC` because `parent_topic` was `Kepler's Second Law`, despite subpart `(b)` having its own `subpart_topic`. Refinement failed `BLOOM_OR_DEMAND_FAILURE`. |
| N-04 | BEC714A / IAT1 (r3) | `paper_4800a6eac0e1` | `module_4_Q7` | `OFF_TOPIC` → `LLM_REPAIR_FAILED` | EvaluationAgent + RefinementAgent | Evaluator explicitly wrote: *"subpart_topic 'Launch from Cape Canaveral' differs from parent [Launch from Kourou] and evidence_texts concern Cape Canaveral, not Kourou"* — still penalizing `subpart_topic != parent_topic` even with `evidence_text_supplied=True`. |
| N-05 | BEC714A / IAT1 (r2) & SEE | `paper_af68a3e25b51`, `paper_266a1c5bc160` | `module_1_Q1` | `DUPLICATE_QUESTION` | PlanningAgent / WritingAgent | Both subparts `(a)` and `(b)` shared `'Kepler’s First Law'`, causing `(b)` to duplicate `(a)` across 3 attempts. |
| N-06 | BEC714A / IAT1 (r2) | `paper_af68a3e25b51` | `module_2_Q3` | `OFF_TOPIC` → `LLM_REPAIR_FAILED` | PlanningAgent (`'orbital period of satellite 2 is 1'`) | Fragmentary topic `'orbital period of satellite 2 is 1'` bypassed `is_valid_topic()`; `EvaluationAgent` rightly caught that the generated derivation lacked evidence support; `RefinementAgent` failed repair. |
| N-07 | BAD601 / IAT1 (r2) | `paper_e0dcccb45d2f` | `module_5_Q10` | `UNSUPPORTED_CLAIM` → `LLM_REPAIR_FAILED` | WritingAgent (caught by Evidence-Aware EvaluationAgent) | Evidence-aware `EvaluationAgent` caught an unsupported convergence guarantee claim in `(a)` and unsupported initialization derivation in `(b)`; `RefinementAgent` failed `BLOOM_OR_DEMAND_FAILURE`. |
