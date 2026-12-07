# Phase 15C — L3 Evidence Sufficiency & Fail-Closed Planning Report

## 1. Exact Cause of the Phase 15B False Positive
Inspecting `BAD402` Module 2 (`workspace/derived/5f3d7a3bd561c674/artifact.json`, pages 4–7) revealed why `'A dose of reality (1966–1973)'` and `'AI adopts the scientific method (1987–present)'` passed Phase 15B's `_supports_l3_application()`:
1. `_L3_APPLICATION_CUE_RE` matched bare `"period"` inside `"The period from 1966 to 1973 in the history of artificial intelligence..."` (`tb_82` p.6), even though `"period"` here meant a **historical era**, not an orbital/time period!
2. `_L3_APPLICATION_CUE_RE` matched bare `"method"` inside `"AI adopts the scientific method (1987–present)"` (`tb_88` p.6).
3. All 10 extracted topics in Module 2 of this `BAD402` PDF are AI-history narrative headings (`1943–1955` through `2001–present`), with no worked procedure, algorithm, or calculation parameters.

---

## 2. Structural L3 Sufficiency & Fail-Closed Mechanism Implemented

| File | Change |
| --- | --- |
| `backend/agents/contracts.py` | Added `planning_insufficient: bool = False` and `planning_failure_detail: Optional[str] = None` to `QuestionPlan`. |
| `backend/agents/planning_agent.py` | Replaced isolated keyword matching with structural `_L3_QUANTITATIVE_STRUCT_RE` (math operators, formulas, units, compound `orbital/time period`) and `_L3_PROCEDURAL_STRUCT_RE` (algorithms, pseudocode, `A* search`, `BFS`, `DFS`, `Bellman`, `update rule`, `utility function`, etc.), plus `_HISTORICAL_NARRATIVE_RE` guard. Sets `planning_insufficient=True` on `QuestionPlan` when an `L3` slot has real body text but zero qualifying L3 evidence (without downgrading `L3` or `CO`). Preserves heading-only synthetic test stubs. |
| `backend/agents/writing_agent.py` | Fails closed before calling the LLM when `plan.planning_insufficient` is `True`, emitting `SlotFailure(slot_id, "INSUFFICIENT_L3_EVIDENCE", ...)`. |
| `tests/test_phase15c_l3_sufficiency.py` | Added `8` focused tests exercising `_supports_l3_application`, `PlanningAgent`, `WritingAgent`, `QuestionNormalizer`, `CheckingAgent`, and `AgentOrchestrator`. |

---

## 3. Automated Verification
- `tests/test_phase15c_l3_sufficiency.py`: **8 passed**
- Full regression suite (`python -m pytest tests -q`): **105 passed, 0 failed** in `2.52s` (all `BAD601`, `BEC714A`, normalizer, diagnostic, and API reliability tests green).
