# Phase 17H — Recommended Fix Order

**Date:** 2026-12-06  
**Status:** Read-only recommendations (NO fixes implemented in Phase 17H).

---

## Recommended Engineering Sequence (By Root-Cause Impact)

1. **Priority 1 — Evidence-Aware `EvaluationAgent` (Phase 17C Implementation)**
   - **Why first:** Directly eliminates `EVALUATION_FALSE_POSITIVE` (`BAD601` `module_3_Q6` in `paper_2e1eca48044e`) by supplying retrieved subpart evidence text + subpart topic provenance instead of letting `parent_topic` override a grounded subpart.
   - **Target:** `backend/agents/evaluation_agent.py`.

2. **Priority 2 — `PlanningAgent` Subpart Evidence & Topic Diversification for SEE (3-Subpart Questions)**
   - **Why second:** Fixes the upstream root cause of `BEC714A` SEE `module_2_Q4` (`DUPLICATE_QUESTION`) by preventing `PlanningAgent` from assigning identical evidence blocks (`tb_320`, `tb_328`, `tb_329`) and sentence-fragment topics to all 3 subparts of a 20-mark question.
   - **Target:** `backend/agents/planning_agent.py`.

3. **Priority 3 — `WritingAgent` Scenario-Preamble Guard / Prompt Reinforcement (Without Weakening Bloom Validator)**
   - **Why third:** Addresses `BEC714A` SEE `module_3_Q5` and `BAD402` SEE `module_3_Q5` (`BLOOM_VALIDATION_FAILURE` on `"A satellite..."`, `"Consider..."`, `"Given..."`) by explicitly forbidding scenario preambles before the opening Bloom verb in `WritingAgent` retry feedback, without weakening `backend/bloom/validator.py`.
   - **Target:** `backend/agents/writing_agent.py`.

4. **Priority 4 — `RefinementAgent` Schema Normalization & Retry Feedback**
   - **Why fourth:** Prevents `SCHEMA_VALIDATION_FAILURE` loops (`BAD601` `module_3_Q6` in `paper_2e1eca48044e`) by normalizing `marking_scheme` and passing attempt-1 validation feedback into attempt-2 (mirroring `WritingAgent`).
   - **Target:** `backend/agents/refinement_agent.py`.

5. **Priority 5 (Minor Telemetry Polish) — Pass `slot_id` into `WritingAgent` `telemetry_call_scope`**
   - **Why fifth:** Makes per-slot filtering in `candidate_history` and `llm_call_events` direct (`slot_id` + `question_label`) instead of relying on chronological order.
   - **Target:** `backend/agents/writing_agent.py`.
