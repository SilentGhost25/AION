# Phase 12 — BAD402 Root Cause & Targeted Fix Report

## 1. Root Cause Summary (From Phase 11 Evidence)
1. **Captured `module_4_Q7` Failure (`paper_1c7f8168570a`)**:
   - `WritingAgent` failed 3 attempts with `COGNITIVE_DEMAND_MISMATCH`: *"Subpart (a) failed after 3 attempts: L4 question lacks comparative dimensions, trade-offs, or structural relationships."*
   - Its `SubPartPlan.topic` was the truncated slide fragment `'A task environment is stochastic if uncertainty about outcomes is quantified in'`, while `(b)` was `'No need to think ahead!'`.
   - `WritingAgent`'s `L4` prompt did not explicitly require comparative/structural phrasing keywords (`compare X and Y`, `relationship between`, `effect of X on Y`) checked by `evaluate_cognitive_demand("L4")`.
2. **Refinement Context Gap**:
   - `RefinementAgent._repair_question` did not receive `SubPartPlan.evidence_texts` when repairing flagged slots.
3. **Normalizer Shadow Accounting Gap**:
   - `QuestionNormalizer.run()` only iterated over `context.questions`, so ungenerated/failed slots (`9/10` in `paper_1c7f8168570a`) were omitted rather than explicitly accounted for.
4. **HTTP 200 Regeneration Trace Gap**:
   - `app.py` logged `404` and `422` regeneration attempts but omitted `append_regeneration_diagnostic` on the `HTTP 200` success path.

---

## 2. Targeted Fixes Implemented (Changed Files)

| File | Change |
| --- | --- |
| `backend/agents/planning_agent.py` | Updated `is_valid_topic()` to reject single generic lowercase words (`'learning'`), exclamatory slide bullets (`'No need to think ahead!'`), and trailing-preposition sentence fragments (`'... quantified in'`); updated `_YEAR_RANGE_RE` to match `(YYYY-present)` and prefer non-historical technical topics when `>= 4` exist. |
| `backend/agents/writing_agent.py` | Clarified `L4` `depth_hint` to require explicit comparative/structural relationship framing (`compare X and Y`, `relationship between`, `effect of X on Y`) without L5 evaluation phrasing. |
| `backend/agents/refinement_agent.py` | Passed `SubPartPlan.evidence_texts` into `_repair_question()` and added explicit L4 comparative/structural guidance. |
| `backend/agents/question_normalizer.py` | Added complete per-slot `slot_accounting` (`ASSESSED`, `GENERATION_FAILED`, `NOT_GENERATED`, `INSUFFICIENT_EVIDENCE`, `ASSESSMENT_FAILED`) and `by_accounting_status` to `NormalizationReport` & `to_telemetry()`. Kept `enable_rewrite=False`. |
| `backend/agents/orchestrator.py` | Invoked `self.normalizer.run(context)` whenever `context.plans` is non-empty so all planned slots are accounted for even when writing failures occur. |
| `backend/app.py` | Added `append_regeneration_diagnostic` on the `HTTP 200` success branch of `/api/regenerate-slot`. |
| `tests/test_question_normalizer.py` | Added `test_25`–`test_28` covering planning topic filtering, technical vs historical preference, complete per-slot accounting, and evidence-aware refinement. |

---

## 3. Before / After Evidence (`BAD402`)

| Slot | Before (Phase 11 `paper_1c7f8168570a`) | After (Phase 12 `paper_150099d702b1`) |
| --- | --- | --- |
| `module_1_Q1(b)` | `'learning'` | `'computer would need to posses the following capabilities'` |
| `module_4_Q7(a)` | `'A task environment is stochastic if uncertainty about outcomes is quantified in'` (**3x `COGNITIVE_DEMAND_MISMATCH`**) | `'static and discrete. Ex: simple vacuum cleaner'` (**PASSED**) |
| `module_4_Q7(b)` | `'No need to think ahead!'` | `'dynamic, and continuous. Ex: taxi driving'` (**PASSED**) |
| Normalizer Telemetry | `assessed: 9` (no `slot_accounting` for missing slot) | `planned: 10`, `assessed: 10`, `by_accounting_status: {"ASSESSED": 10}` |
