# Phase 17L — Workstream A Implementation Report (Evidence-Aware EvaluationAgent)

**Date:** 2026-12-06  
**Scope:** Workstream A ONLY (`backend/agents/evaluation_agent.py` + `tests/test_phase17i_remediation.py`).  
**Status:** COMPLETED & VERIFIED (`165 passed in 22.05s`).

---

## 1. Before / After Evaluation Input Contract

### Before (`17C-v1-baseline`)
- `EvaluationAgent.run()` passed only `label`, `marks`, `text`, `topic` per subpart and `parent_topic`, `bloom` per question, with `evidence_text_supplied=False` and `solutions_supplied=False`.
- Without evidence text, `BAD601` IAT1 `module_3_Q6` (`paper_2e1eca48044e`) suffered a false-positive `OFF_TOPIC` verdict on subpart `(b)` (`Deep Learning`) because `parent_topic` was `Shallow Learning`.

### After (`17I-v2-evidence-aware`)
- Each subpart in `items` now receives isolated, bounded context from its own `SubPartPlan`:
  - `topic` & `subpart_topic` (kept distinct from `parent_topic`)
  - `synthetic_inputs_allowed`: `bool(sp.bloom == "L3")`
  - `evidence_available`: `bool(bounded_ev)`
  - `evidence_refs`: up to 3 `evidence_block_ids` tuples
  - `evidence_texts`: up to 3 snippets × 280 chars (strictly isolated to that subpart; never invented or leaked across subparts)
- When no `evidence_texts` are available in `plans`, `evidence_available=False` and `evaluation_provenance.contract_version` remains `"17C-v1-baseline"` (`evidence_text_supplied=False`), preserving backward compatibility.

---

## 2. Five-State Grounding & Relevance Semantics

The batch prompt and parser now distinguish:
1. `GROUNDED` → `verdict="pass"` (supported by supplied evidence; distinct from independent human factual correctness)
2. `UNSUPPORTED` → `verdict="fail"`, `reason_code` (`OFF_TOPIC` or `UNSUPPORTED_CLAIM`)
3. `CONTRADICTED` → `verdict="fail"`, `reason_code` (`FACTUAL_ERROR`)
4. `INSUFFICIENT_EVIDENCE` → `verdict="unverified"`, `reason_code="INSUFFICIENT_EVIDENCE"`, `degraded_mode=True`
5. `UNVERIFIED` → `verdict="unverified"` (missing batch entry or provider failure), `degraded_mode=True`

---

## 3. Exact Files Modified & Tests Executed
- **Production File:** `backend/agents/evaluation_agent.py` (`EvaluationAgent.run()`)
- **Test File:** `tests/test_phase17i_remediation.py` (`test_a1` through `test_a4`)
- **Command:** `python -B -m pytest tests -p no:cacheprovider -q`
- **Result:** **`165 passed in 22.05s`** (`161` existing including Phase 17J/17K and `test_evaluation_subpart_topics.py` + `4` new Workstream A tests).

---

## 4. Invariant & Scope Confirmations
- **Workstreams B, C & D Untouched:** `planning_agent.py`, `writing_agent.py`, `run_diagnostics.py`, `validator.py`, and `refinement_agent.py` were not modified.
- **Backward Compatibility:** `SlotVerdict`, `AuditReport`, and all `test_evaluation_subpart_topics.py` & `test_phase17f_observability.py` contracts pass unchanged.
- **Original `AION`:** Clean at `207e3278`.
