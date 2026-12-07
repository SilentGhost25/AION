# Phase 11 — BAD402 Diagnostic Persistence Specification & Implementation

## 1. Overview
Implemented an isolated, observational diagnostic persistence component (`backend/diagnostics/run_diagnostics.py`) and wired it into `backend/app.py` (`/api/generate` and `/api/regenerate-slot`) without modifying `PlanningAgent`, `WritingAgent`, `RefinementAgent`, `CheckingAgent`, `ExportGate`, or `QuestionNormalizer` (`enable_rewrite=False`).

---

## 2. Storage & Security Guarantees
- **Location**: `workspace/runs/<paper_id>.json` (not exposed via any public Flask route).
- **Atomic Writes**: Writes to `<paper_id>.json.tmp` followed by `os.replace`, preventing partial/corrupt files.
- **Secret Redaction**: `redact_secrets()` scrubs `api_key`, `authorization`, `secret`, `token`, `password` keys and `gsk_*`, `nvapi-*`, `sk-*`, `Bearer *` tokens.
- **Payload Bounding**: Bounds strings at `1,200` chars and caps file size at `DEFAULT_MAX_BYTES` (`512 KiB`) with graceful fallback trimming.
- **Failure Isolation**: Serialization or I/O errors never break paper generation; `persist_run_diagnostics` returns `(None, error_message)` and `/api/generate` reports `"diagnostic_error"` separately.
- **Non-Mutation**: `compute_questions_digest()` records deterministic SHA-256 hashes of `context.questions` without mutating `GeneratedQuestion` or `SubPart`.

---

## 3. Captured Fields
- Generation metadata (`paper_id`, `course`, `subject`, `department`, `assessment_type`, `timestamp`, `questions_sha256`).
- Complete `QuestionPlan` and `SubPartPlan` fields with `TextBlock` IDs and page references (`_map_evidence_refs`).
- `writing_failures`, `audit_report`, `refinement_report`, `qa_report`, `normalization_report` (shadow mode), `export_gate` decision, and `telemetry`.
- Per-regeneration events (`request_payload`, `http_status`, exact `response_body`, `rejection_stage`, `llm_reached`, `original_question_unchanged`).

---

## 4. Regression Tests (`tests/test_run_diagnostics.py`)
10 tests added covering:
1. Successful diagnostic serialization & `TextBlock` evidence mapping (`test_01`)
2. Missing optional `AgentContext` fields (`test_02`)
3. Nested dataclass / `Enum` / `Path` / `tuple` serialization (`test_03`)
4. Write failure isolation & separate error reporting (`test_04`)
5. Secret & API key redaction (`test_05`)
6. Payload size bounding (`test_06`)
7. Regeneration `422` response capture (`test_07`)
8. Zero question mutation SHA-256 verification (`test_08`)
9. `QuestionNormalizer` shadow-only lock (`test_09`)
10. Live Flask `/api/regenerate-slot` `HTTP 422` capture via `app.test_client()` (`test_10`)
