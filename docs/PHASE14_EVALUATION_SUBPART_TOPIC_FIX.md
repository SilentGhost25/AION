# Phase 14 — EvaluationAgent Subpart-Level Topic Alignment Fix

## 1. Root Cause Confirmed (`backend/agents/evaluation_agent.py`)
In `EvaluationAgent.run()`, the batch audit payload sent `"topic": q.topic` (which equals subpart `(a)`'s topic) at the top level of each question object without resolving each subpart's `SubPartPlan.topic` by `label`, and the prompt did not instruct the LLM auditor to evaluate each subpart against its own `sub_questions[i].topic`.

Consequently, multi-topic questions like `BAD601 module_1_Q1` (Parent: `"Supervised Learning"`, Subpart `(b)`: `"Unsupervised Learning"`) were falsely flagged as `OFF_TOPIC`, after which `RefinementAgent` failed (`LLM_REPAIR_FAILED`).

---

## 2. Targeted Fix Applied
**Changed Files**:
- `backend/agents/evaluation_agent.py` (L93–129)
- `tests/test_evaluation_subpart_topics.py` (`6` new focused tests)

**Behavior**:
1. Matches each generated `SubPart` to its `SubPartPlan` by stable `label` (`sp.label.strip().lower()`), independent of list ordering.
2. Uses `SubPartPlan.topic` as the primary topic reference for each subpart (`sp_plan.topic or sp.topic or parent_topic`).
3. Preserves `QuestionPlan.topic` as `"parent_topic"` for contextual reference and fallback when subpart topic is absent.
4. Instructs the batch auditor to evaluate each subpart against its own `sub_questions[i].topic`, keeping `OFF_TOPIC`, `FACTUAL_ERROR`, `TRIVIAL_OR_AMBIGUOUS`, `SIBLING_DEPENDENCE`, and all local checks intact.

---

## 3. Focused & Full Regression Tests
- `tests/test_evaluation_subpart_topics.py`: **6 passed** (different subpart topic not falsely flagged, genuinely off-topic subpart still detected, two distinct subpart topics, missing subpart topic fallback, reordered subparts matched by label, local sibling-duplicate check intact).
- Full regression suite (`python -m pytest tests -q`): **87 passed, 0 failed** in `2.71s`.
