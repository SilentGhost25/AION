# Phase 17N — Final Decision

**Date:** 2026-12-06  
**Decision:** **PARTIAL**

---

## Rationale

Phase 17N demonstrated clear, measurable improvements from **Workstream C** (SEE L3 Bloom failures eliminated in `BEC714A` and `BAD402` `module_3_Q5`), **Workstream D** (live separation of `persisted_solution_len` vs. `diagnostic_preview_len` verified in `paper_266a1c5bc160`), and **Workstream A** (`BAD601` `module_3_Q6` false positive resolved across 4/4 runs, plus genuine `UNSUPPORTED_CLAIM` detection in `BAD601` `module_5_Q10`). Source-feasibility fail-closed behavior (`BAD601` `module_3_Q5`, `BAD402` `module_2_Q4`) and `512 KiB` diagnostic integrity held 100%.

However, **ACCEPT** cannot be granted because:
1. **`BEC714A` IAT1 regressed from `3/3 OK` (17G) to `0/3 OK` (17N):** Even with `evidence_text_supplied=True`, the batch LLM in `EvaluationAgent` still flagged `module_1_Q2` (`paper_1cb75783e859`) and `module_4_Q7` (`paper_4800a6eac0e1`) as `OFF_TOPIC` solely because `subpart_topic != parent_topic`.
2. **Evaluator Verdict/Grounding Consistency:** Several passing slots recorded `verdict="pass"` alongside `grounding_status="UNSUPPORTED_CLAIM"` or `"UNSUPPORTED"` in `evaluation_provenance`.
3. **Remaining Planning Edge Cases:** `BEC714A` `module_2_Q3` produced a fragmentary topic (`"orbital period of satellite 2 is 1"`), and `module_1_Q1` hit `DUPLICATE_QUESTION` when both subparts shared `'Kepler’s First Law'`.
4. **`RefinementAgent` Repair Rate:** Every `EvaluationAgent` flag (`5/5` across the 12 runs) ended in `LLM_REPAIR_FAILED`.

## Recommended Next Step (Upon Explicit Authorization)
- Fix `EvaluationAgent` so `parent_topic` is omitted or neutralized whenever `subpart_topic` is present, and enforce deterministic `verdict`/`grounding_status` consistency.
- Filter numeric-tail fragments (`"... is 1"`) in `PlanningAgent.is_valid_topic()`.
- Keep all Phase 17 invariants intact (`AION` untouched at `207e3278`, `167 passed` test baseline).
