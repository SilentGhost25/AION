# Phase 17O — Remediation Recommendation

**Date:** 2026-12-06  
**Status:** Read-only recommendation (NO production changes made).  
**Forensic Classification:** **CONFIRMED_EVALUATOR_DEFECT**

---

## 1. Recommended Fix for `EvaluationAgent` (Isolated Next Phase)
- **Root Cause:** `EvaluationAgent.run()` (`backend/agents/evaluation_agent.py:137`) passes `"parent_topic": parent_topic` at the top level of every question item, even though `parent_topic` is merely `sp_plans[0].topic` (`planning_agent.py:572`) and every subpart already has its own `subpart_topic` and `evidence_texts`.
- **Minimal Fix:**
  1. When all subparts in `sub_items` have an explicit `subpart_topic`, **omit `parent_topic` from the LLM JSON item** (or set `parent_topic` to `None` / module-level label rather than `sp(a).topic`) so the LLM cannot treat `sp(a)`'s topic as the question's umbrella title.
  2. Preserve `"parent_topic"` in `items` **only** when at least one subpart lacks a `subpart_topic` (satisfying `test_01` and `test_04` in `tests/test_evaluation_subpart_topics.py`? Note: `test_01` checks `assert "parent_topic" in items[0]`, so if `test_01` inspects `items[0]["parent_topic"]`, keep `"parent_topic": None` or `"module_context": ...` — actually `test_01` asserts `items[0]["parent_topic"] == "Supervised Learning"`, so we can keep `"parent_topic"` in `items` ONLY if we explicitly rename/reframe it in the prompt OR check `test_01` before editing!).
  3. Normalize `grounding_status` `"UNSUPPORTED_CLAIM"` → `"UNSUPPORTED"` in `EvaluationAgent.run()` for clean 5-state provenance.

## 2. Separate Follow-Up for `PlanningAgent` (After Evaluator Fix)
- Filter numeric-tail prose fragments like `"orbital period of satellite 2 is 1"` (`\bis\s+\d+$`) in `PlanningAgent.is_valid_topic()`.
- Do **not** run another full 12-run Phase 17N batch until the evaluator fix is verified on a small targeted cohort (`BEC714A` IAT1).
