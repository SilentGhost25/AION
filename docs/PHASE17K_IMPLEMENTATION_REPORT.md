# Phase 17K — Workstream B Implementation Report (Planning & Evidence Allocation)

**Date:** 2026-12-06  
**Scope:** Workstream B ONLY (`backend/agents/planning_agent.py` + `tests/test_phase17i_remediation.py`).  
**Status:** COMPLETED & VERIFIED (`161 passed in 25.58s`).

---

## 1. Confirmed Root Cause (Source & Phase 17H Artifacts)

- In `BEC714A` SEE `module_2_Q4` (`workspace/runs/paper_34fc5f8d2adf.json`), `PlanningAgent` accepted `"If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore"` as the slot/subpart topic via `is_valid_topic()` (`backend/agents/planning_agent.py:231-259`), and `_select_evidence_items_for_topic()` (`backend/agents/planning_agent.py:262-286`) independently selected the exact same top-3 blocks (`tb_320`, `tb_328`, `tb_329`) for all 3 subparts (`a`, `b`, `c`).

---

## 2. Exact Changes Made

- **Production File Modified:** `backend/agents/planning_agent.py`
  1. **Topic Extraction (`_TRAILING_FRAGMENT_RE`, `_LEADING_CONTINUATION_RE`, `_WORKED_EXAMPLE_PROSE_RE`):**
     - Added worked-example prose & discourse fragment filtering (`cannot be \d+`, `\.\s*(?:therefore|hence|thus)\b`, leading `suppose|assuming|therefore|hence|thus|however|this gives/shows/means/implies|note that`, trailing `therefore|hence|thus|however`) while preserving all existing valid headings and Phase 16B topic-selection invariants (`test_13_bec714a_topic_selection_remains_intact`).
  2. **Evidence Selection (`_select_evidence_items_for_topic` & `_plan_slot`):**
     - Added optional `discourage_block_ids` parameter to `_select_evidence_items_for_topic()`.
     - When `len(ev_items) > 3` (rich module) and `discourage_block_ids` is non-empty, applies a `-6` overlap penalty to already-used `block_ids` within the same slot so sibling subparts diversify evidence when distinct relevant items exist.
     - **Shared-Evidence Preservation:** When `len(ev_items) <= 3` (sparse module) or when one item has a dominant exact heading match, shared evidence remains permitted without artificial uniqueness.
- **Test File Updated:** `tests/test_phase17i_remediation.py` (`test_b1` through `test_b4` added alongside `test_c1`–`test_c3`).

---

## 3. Verification Results

- **Command:** `python -B -m pytest tests -p no:cacheprovider -q`
- **Result:** **`161 passed in 25.58s`** (`157` existing including Phase 17J + `4` new Workstream B tests).
- No live provider generation was executed.

---

## 4. Invariant & Scope Confirmations
- **Workstreams A & D Untouched:** `backend/agents/evaluation_agent.py` and `backend/diagnostics/run_diagnostics.py` were not modified.
- **Workstream C Intact:** `backend/agents/writing_agent.py` was not modified; all 3 Phase 17J tests continue to pass.
- **No Artificial Evidence Uniqueness:** Confirmed by `test_b3_legitimately_shared_evidence_remains_allowed`.
- **Source-Feasibility Fail-Closed Preserved:** `BAD601` `module_3_Q5` and `BAD402` `module_2_Q4` remain blocked (`INSUFFICIENT_L3_EVIDENCE`).
- **Original `AION`:** Clean at `207e3278`.
