# Phase 17I — Regression Test Plan

**Date:** 2026-12-06  
**Baseline:** `154 passed` (`131` existing + `13` Phase 17F + `10` Phase 17G).  
**Target:** All `154` existing tests MUST continue to pass, plus new unit/integration tests per Workstream (A–D).

---

## 1. Workstream A (`EvaluationAgent` Evidence Integration)
- `test_a1_eval_receives_bounded_subpart_evidence`: Verify `EvaluationAgent.run()` includes `evidence_texts` (bounded) and `subpart_topic` separately from `parent_topic`, and records `evaluation_provenance.contract_version == "17I-v2-evidence-aware"` and `evidence_text_supplied == True`.
- `test_a2_eval_does_not_false_positive_bad601_q6_pattern`: Fixture reproducing `BAD601` `module_3_Q6` (Shallow Learning parent + Deep Learning grounded subpart `(b)`) passes when grounded in supplied evidence.
- `test_a3_eval_preserves_true_off_topic_and_contradiction_detection`: Genuinely off-topic or contradicted question is still flagged `UNSUPPORTED`/`OFF_TOPIC` or `CONTRADICTED`/`FACTUAL_ERROR`.
- `test_a4_eval_unverified_on_api_failure`: Provider error still yields `verdict="unverified"` and `degraded_mode=True`.

## 2. Workstream B (`PlanningAgent` Topic & Evidence Allocation)
- `test_b1_fragmentary_topic_rejected`: Conditional/discourse sentence fragments (`"If the semi-major axis..."`, `"Therefore, ..."`) are filtered by `_is_fragmentary_topic()`.
- `test_b2_see_subparts_diversify_evidence_when_distinct_items_exist`: For a 3-subpart SEE slot in a rich module, subparts `(a)`, `(b)`, `(c)` do not all receive identical `evidence_block_ids`.
- `test_b3_sparse_module_preserves_shared_evidence`: When a module has fewer distinct items than subparts, shared evidence remains valid without triggering `planning_insufficient`.
- `test_b4_infeasible_l3_slots_remain_blocked`: `BAD601` `module_3_Q5` and `BAD402` `module_2_Q4` remain `planning_insufficient=True`.

## 3. Workstream C (`WritingAgent` L3 Compliance)
- `test_c1_l3_prompt_removes_preamble_opener_examples`: `_build_subpart_prompt()` for `L3` no longer contains `'Consider a hypothetical'` or `'Given the following'` as opening-phrase examples, and explicitly forbids starting with `Consider`/`Given`/`Suppose`/`A`/`An`.
- `test_c2_l3_bloom_validator_still_rejects_consider_given_a`: `is_exact_slot_compliant("Consider a satellite...", "L3")` and `is_exact_slot_compliant("A satellite...", "L3")` still return `False` (no validator weakening).
- `test_c3_l3_valid_imperative_with_hypothetical_context_accepted`: `"Calculate the eccentricity of a hypothetical elliptical orbit..."` passes `is_exact_slot_compliant(..., "L3")`.

## 4. Workstream D (`run_diagnostics.py` Solution Integrity)
- `test_d1_solution_preview_truncation_preserves_persisted_status`: For a `1600`-char solution, `original_solution_len == 1600`, `persisted_solution_len == 1600`, `persisted_solution_truncated is False`, `diagnostic_preview_len == 1214`, and `diagnostic_preview_truncated is True`.
- `test_d2_short_solution_untruncated`: For a `300`-char solution, both `persisted_solution_truncated` and `diagnostic_preview_truncated` are `False`, and all three lengths equal `300`.
