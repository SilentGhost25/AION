# Phase 17I — Remediation Design (Design-Only, Pre-Implementation)

**Date:** 2026-12-06  
**Baseline:** Phase 17H Forensic Report (`154 passed`, original `AION` read-only at `207e3278`, `_enable_rewrite == False`)  
**Status:** DESIGN ONLY — No production code modified. Awaiting explicit approval.

---

## Workstream A — `EvaluationAgent` Evidence Integration

### 1. Confirmed Phase 17H Evidence
- In `BAD601` IAT1 (`paper_2e1eca48044e`, `module_3_Q6`), subpart `(b)` was grounded in `tb_95`, `tb_121`, `tb_102` (Deep Learning), while subpart `(a)` and `parent_topic` were `"Shallow Learning involves architectures with one or two hidden layers..."`.
- `EvaluationAgent.run()` (`backend/agents/evaluation_agent.py:103-132`) sent only `label`, `marks`, `text`, `topic`, `parent_topic`, and `bloom` — with `evidence_text_supplied=False` and `solutions_supplied=False` (`17C-v1-baseline`).
- Without evidence text, the batch LLM audit flagged `OFF_TOPIC` because subpart `(b)`'s Deep Learning topic contrasted with `parent_topic`.

### 2. Current Behavior
- `items` in `EvaluationAgent.run()` omits `evidence_texts`, `evidence_block_ids`, and `synthetic_input_framing` markers.
- `SlotVerdict` supports `verdict in ("pass", "fail", "unverified")` and `reason_code` (`OFF_TOPIC`, `FACTUAL_ERROR`, `TRIVIAL_OR_AMBIGUOUS`, `SIBLING_DEPENDENCE`).

### 3. Proposed Minimal Behavior Change
1. **Supply Bounded Subpart Evidence:** For each subpart in `passed_locally`, attach `evidence_texts` (bounded, e.g., up to 2–3 snippets × 280 chars from `sp_plan.evidence_texts`), `evidence_block_ids`, `subpart_topic`, `parent_topic` (explicitly marked as module-level context, never overriding `subpart_topic` when `subpart_topic` is present), and `synthetic_inputs_allowed: (sp.bloom == "L3")`.
2. **Preserve Claim Distinctions in Batch Verdict Schema:** Extend the batch prompt/response JSON (backward-compatible: optional `grounding_status` field) to distinguish:
   - `GROUNDED`: Supported by supplied subpart evidence (plus explicitly framed hypothetical exercise inputs for L3).
   - `UNSUPPORTED`: Claim or topic not supported by supplied subpart evidence (`OFF_TOPIC` / `UNSUPPORTED_CLAIM`).
   - `CONTRADICTED`: Directly contradicts supplied evidence (`FACTUAL_ERROR`).
   - `INSUFFICIENT_EVIDENCE`: Evidence snippet too sparse to verify.
   - `UNVERIFIED`: Provider/parse/API failure (`verdict="unverified"`).
   - *Note:* `PASS` remains strictly "grounded/consistent with supplied evidence", **never** equated to independent human factual correctness.
3. **Update `evaluation_provenance`:** Bump `contract_version` to `"17I-v2-evidence-aware"`, set `evidence_text_supplied=True` (per-slot `evidence_text_chars` and `evidence_block_ids`), while keeping `solutions_supplied=False` (unless/until explicitly authorized) and preserving `SlotVerdict` backward compatibility.

### 4. Risks & Rollback
- **Risk:** Larger batch prompt size could increase latency or token usage on 10-question SEE batches.
- **Mitigation:** Bound each subpart's evidence to max 2 snippets × 280 chars (~560 chars/subpart).
- **Rollback:** Revert `evaluation_agent.py` to `17C-v1-baseline` without touching any other agent.

---

## Workstream B — `PlanningAgent` Topic Extraction & Subpart Evidence Allocation

### 1. Confirmed Phase 17H Evidence
- In `BEC714A` SEE (`paper_34fc5f8d2adf`, `module_2_Q4`), `PlanningAgent` assigned:
  - Raw sentence fragment topic: `"If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore"` (`planning_agent.py:406-414` body-text fallback `first_sent[:80]`).
  - Identical top-3 evidence blocks (`tb_320`, `tb_328`, `tb_329`) to all 3 subparts (`a`, `b`, `c`) via `_select_evidence_items_for_topic()` (`planning_agent.py:262-286`), causing subpart `(b)` to duplicate `(a)` (`DUPLICATE_QUESTION`).

### 2. Current Behavior
- `_extract_module_topics_and_evidence_items()` (`planning_agent.py:406-414`) falls back to `first_sent[:80]` without rejecting conditional/conjunctive sentence fragments (`"If ..."`, `"Therefore..."`, `"This gives..."`) or bullet-sentence clauses.
- `_plan_slot` calls `_select_evidence_items_for_topic(sub_topic, ev_items, offset)` independently for each subpart without checking whether `(a)`, `(b)`, `(c)` received identical `block_ids` when distinct module evidence exists.

### 3. Proposed Minimal Behavior Change
1. **Fragmentary Topic Filter:** In `_extract_module_topics_and_evidence_items()` / `is_valid_topic()`, reject sentence-fragment fallbacks starting with conditional/discourse markers (`if `, `therefore`, `this gives`, `however`, `hence`, `where `, `note that`) or exceeding clause-like structure, preferring `current_heading` or noun-phrase headings from `ev_items`.
2. **Subpart Evidence Diversification (Non-Forced):** When planning a multi-subpart slot (`len(partition) >= 2`), if two subparts receive identical `evidence_block_ids` AND the module has `>= len(partition)` distinct substantive `_EvidenceItem`s:
   - Prefer distinct `sub_topic` + distinct primary `_EvidenceItem`s (via `used_block_ids` penalty in `_select_evidence_items_for_topic` rather than hard exclusion).
   - **Shared-Evidence Preservation:** If the module genuinely has only 1–3 relevant items (e.g., short module), allow shared evidence cleanly without failing or forcing unrelated blocks.
3. **Deterministic Checks:** Add helper checks `_is_fragmentary_topic(topic)` and `_has_excessive_subpart_overlap(sub_part_plans, module_ev_count)` for unit-test verification.

### 4. Risks & Rollback
- **Risk:** Over-filtering topics could reduce topic count in sparse modules.
- **Mitigation:** Keep existing `pages {p_start}-{p_end}` fallback and never mark a feasible module infeasible solely due to topic filtering.
- **Rollback:** Revert `planning_agent.py` cleanly; no downstream contract changes (`SubPartPlan` unchanged).

---

## Workstream C — L3 Generation Compliance (Prompt Contradiction Fix)

### 1. Confirmed Phase 17H Evidence
- In `BEC714A` SEE `module_3_Q5` (`paper_34fc5f8d2adf`) and `BAD402` SEE `module_3_Q5` (`paper_5e6c96975c91`), subpart `(b)` failed `BLOOM_VALIDATION_FAILURE` on all 3 attempts because the LLM opened with `"A satellite..."`, `"Consider a..."`, `"Given a..."` (`UNKNOWN` verb in `backend/bloom/validator.py:121`).
- **Root Cause Found in Source:** `_build_subpart_prompt()` (`backend/agents/writing_agent.py:104-105`) explicitly instructs:
  > `"(e.g., 'Consider a hypothetical ...' or 'Given the following supplied values: ...')"`
  This directly contradicts Rule 1 (`writing_agent.py:132`):
  > `"1. Start with ONE approved L3 verb: calculate, compute, determine..."`

### 2. Current Behavior
- Rule 5's example phrases (`'Consider a hypothetical ...'`, `'Given the following supplied values: ...'`) prime the LLM to place `'Consider'` or `'Given'` as the first word, which fails `is_exact_slot_compliant()`.
- `WritingAgent._generate_subpart()` retries with `last_err`, which states `Opening verb 'consider' maps to UNKNOWN, expected L3`, but Rule 5's conflicting example remains in the prompt.

### 3. Proposed Minimal Behavior Change
1. **Fix the Prompt Contradiction in `_build_subpart_prompt()` (`writing_agent.py:96-106`):**
   - Replace `'Consider a hypothetical ...' or 'Given the following supplied values: ...'` with imperative-first framing:
     > `"ALWAYS begin the sentence with an approved L3 action verb (e.g., 'Calculate ... for a hypothetical ...', 'Determine ... given the following supplied values: ...', 'Construct ... for a two-room environment where ...'). NEVER start with 'Consider', 'Given', 'Suppose', 'Assume', or 'A/An/The'."`
2. **Targeted Retry Feedback:** When `BLOOM_VALIDATION_FAILURE` occurs on an opening word like `consider`, `given`, `suppose`, `a`, `an`, `the`, append explicit correction guidance: *"Do NOT start with scenario preambles ('Consider...', 'Given...', 'A...'). Put the L3 verb FIRST (e.g. 'Determine ... for a ...')."*
3. **Validator Unchanged:** `backend/bloom/validator.py` (`is_exact_slot_compliant`, `BLOOM_VERB_LEVEL_MAP`) remains **100% untouched**. `UNKNOWN` openings remain rejected.

### 4. Valid vs. Invalid Examples
- **Invalid (Rejected by `is_exact_slot_compliant`):**
  - *"Consider a two-room vacuum-cleaner agent with rooms A and B. Trace the percept-action sequence..."* (Starts with `Consider` → `UNKNOWN`)
  - *"A satellite moves in an elliptical orbit with apogee 15 000 km. Calculate the eccentricity."* (Starts with `A` → `UNKNOWN`)
- **Valid (Preserves scenario + passes `is_exact_slot_compliant`):**
  - *"Trace the percept-action sequence for a hypothetical two-room vacuum-cleaner agent operating in rooms A and B..."* (Starts with `Trace` → `L3`)
  - *"Calculate the eccentricity of a hypothetical elliptical satellite orbit having apogee distance 15 000 km and perigee distance 7 000 km."* (Starts with `Calculate` → `L3`)

### 5. Risks & Rollback
- **Risk:** Minimal; only clarifies prompt instructions in `writing_agent.py`.
- **Rollback:** Revert `_build_subpart_prompt` string edit in `writing_agent.py`.

---

## Workstream D — Diagnostic Solution Integrity Separation

### 1. Confirmed Phase 17H Evidence
- 3 solutions in `paper_093d1f6f3fe7` (`1248` chars) and `paper_34fc5f8d2adf` (`1858`, `1438` chars) were complete in memory but truncated to `1214` chars in `workspace/runs/paper_*.json` by `_serialize_questions_bounded()` (`backend/diagnostics/run_diagnostics.py`).

### 2. Current Behavior
- `_serialize_questions_bounded()` sets `solution_truncated`, `original_solution_len`, and `persisted_solution_len` on the diagnostic JSON, which conflates *diagnostic preview truncation* with whether the *in-memory/persisted paper solution* itself was truncated.

### 3. Proposed Minimal Behavior Change
- Rename/separate fields in `_serialize_questions_bounded()` and `_atomic_write_json()` (preserving `solution_truncated` / `original_solution_len` / `persisted_solution_len` for backward compatibility):
  - `original_solution_len`: exact `len(raw_sol)` before any serialization.
  - `persisted_solution_len`: exact length of the solution in the generated paper payload (`len(raw_sol)` when paper is untrimmed).
  - `diagnostic_preview_len`: exact length of the bounded preview string written to `workspace/runs/<paper_id>.json`.
  - `diagnostic_preview_truncated`: `bool` (`True` when diagnostic preview was shortened at `max_str_len` or Tier-1 overflow `200`).
  - `persisted_solution_truncated`: `bool` (`False` unless the paper solution itself was truncated).

### 4. Risks & Rollback
- **Risk:** None to generation or export; additive JSON fields only.
- **Rollback:** Revert `_serialize_questions_bounded()` / `_atomic_write_json()` in `run_diagnostics.py`.

---

## Implementation Gate Summary
- **Proposed Order:** Workstream C (`writing_agent.py`) → Workstream B (`planning_agent.py`) → Workstream A (`evaluation_agent.py`) → Workstream D (`run_diagnostics.py`).
- **Exact Files to Change (upon approval):** `backend/agents/writing_agent.py`, `backend/agents/planning_agent.py`, `backend/agents/evaluation_agent.py`, `backend/diagnostics/run_diagnostics.py`, plus new regression tests in `tests/`.
- **Unresolved Questions:** None (all 4 root causes are confirmed from Phase 17H artifacts and source inspection).
- **Confirmed Defects vs. Proposed Improvements:** Workstreams A, B, C address **confirmed defects** from Phase 17G/17H live runs; Workstream D is a **telemetry-clarity improvement** requested in Phase 17I.
