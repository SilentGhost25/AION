# Phase 15B — Diagnostic Persistence Completeness Report

## 1. Changed Files
- `backend/diagnostics/run_diagnostics.py`
- `tests/test_run_diagnostics.py` (`test_11`, `test_12`)

---

## 2. Generated Question Persistence Added
`persist_run_diagnostics()` now calls `_serialize_questions_bounded(questions)` to persist bounded, secret-redacted `questions` in `workspace/runs/<paper_id>.json`:
- Preserves question-level `slot_id`, `module_idx`, `marks`, `bloom`, `co`, `topic`, `is_unresolved`, `failure_code`, `failure_detail`.
- Preserves subpart-level `label`, `marks`, `bloom`, `co`, `topic`, `figure_id`, `text`, `solution`, `marking_scheme`.
- **Explicit Truncation Flags**: Records `text_truncated: bool`, `solution_truncated: bool`, and top-level `questions_truncated: bool` whenever strings exceed `DEFAULT_MAX_STR_LEN` (`1,200` chars) or payload-size trimming occurs — never silently implying truncated text is complete.
- **Non-Mutation & Security**: `questions_sha256` is computed before truncation/redaction; `redact_secrets()` scrubs API keys/tokens; diagnostic write failures never break generation.

---

## 3. Diagnostic Tests (`tests/test_run_diagnostics.py`)
All **12** diagnostic tests pass, including:
- `test_11_persists_bounded_generated_questions_and_subparts`
- `test_12_long_question_text_sets_explicit_truncation_flags`
