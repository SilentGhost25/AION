# Phase 17F — Telemetry Test Report

**Date:** 2026-12-06  
**Command:** `python -B -m pytest tests -p no:cacheprovider -q`  
**Result:** `144 passed in 16.06s` (131 existing + 13 Phase 17F tests)  
**Test File:** `tests/test_phase17f_observability.py`

---

## Acceptance Coverage Matrix

| # | Test Case | Condition Verified | Result |
| --- | --- | --- | --- |
| 1 | `test_1_provider_selection_records_actual_endpoint_provider_model` | Actual endpoint, provider, and model recorded | PASS |
| 2 | `test_2_http_retries_share_logical_call_id_with_distinct_attempt_record_ids` | 429 retry + endpoint failover share `logical_call_id` with distinct `attempt_record_id` and `fallback_from_endpoint` | PASS |
| 3 | `test_3_semantic_retries_record_separate_candidate_attempts` | Semantic retries record separate `CandidateAttemptRecord`s in order | PASS |
| 4 | `test_4_concurrent_requests_have_no_cross_run_telemetry_leakage` | Concurrent threads with `run_telemetry_scope` remain isolated | PASS |
| 5 | `test_5_generation_survives_telemetry_failures` | Exceptions inside `RunTelemetrySink` do not break `.call()` | PASS |
| 6 | `test_6_secret_redaction_in_telemetry_and_persisted_diagnostics` | `gsk_`, `nvapi-`, `Bearer`, and `api_key` redacted before persistence | PASS |
| 7 | `test_7_diagnostic_overflow_retains_critical_events_and_records_dropped_counts` | Overflow retains critical failures/rejections and records `original_bytes`, `persisted_bytes`, `dropped_telemetry_counts`, `truncation_indicators` | PASS |
| 8 | `test_8_solution_truncation_records_original_and_persisted_lengths` | `original_solution_len`, `persisted_solution_len`, `solution_truncated` recorded accurately | PASS |
| 9 | `test_9_unknown_provider_and_model_recorded_explicitly` | Missing provider/model recorded as `"unknown"` | PASS |
| 10 | `test_10_timeout_and_5xx_retries_under_single_logical_call_id` | Timeout + HTTP 503 + 200 share `call_id` / `logical_call_id` with 3 distinct `attempt_record_id`s | PASS |
| 11 | `test_11_duplicate_rejection_records_prefix_and_preview` | `duplicate_detected`, `matched_duplicate_prefix`, `candidate_preview` recorded | PASS |
| 12 | `test_12_evaluation_provenance_documents_evidence_limitations` | `evaluation_provenance` documents `17C-v1-baseline`, `evidence_text_supplied=False`, `solutions_supplied=False` | PASS |
| 13 | `test_13_malformed_diagnostic_recovery` | Corrupt JSON file recovers cleanly in `append_regeneration_diagnostic` | PASS |

**Phase 17F Exit Gate:** PASSED. Ready for Phase 17G Stage 1 sequential live smoke tests.
