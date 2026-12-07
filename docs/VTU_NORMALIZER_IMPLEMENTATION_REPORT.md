# VTU Question Difficulty Normalizer & Bloom Contract Enforcement — Implementation Report

## 1. Executive Summary
The VTU Question Difficulty Normalizer (`QuestionNormalizer`) has been implemented in `backend/agents/question_normalizer.py` and integrated into `AgentOrchestrator` (`backend/agents/orchestrator.py`) in **shadow / assessment-only mode (`enable_rewrite=False` default)**.

All **54 automated tests** (32 existing regression tests + 22 new normalizer unit/integration test cases in `tests/test_question_normalizer.py`) pass with **0 failures** in 2.51 seconds.

---

## 2. Implemented Components

| File | Change | Purpose |
| --- | --- | --- |
| `backend/agents/question_normalizer.py` | Created | 7-dimension deterministic pre-screen, semantic LLM assessment, bounded rewrite loop, and strict contract-preservation verifier (`_verify_preservation`). |
| `backend/agents/contracts.py` | Modified | Added `normalization_report: Any = None` to `AgentContext`. |
| `backend/agents/orchestrator.py` | Modified | Instantiates `QuestionNormalizer(api_client=api_client)` in shadow mode (`enable_rewrite=False` default) right after `WritingAgent` and records `context.normalization_report` + `context.telemetry["normalization"]`. |
| `tests/test_question_normalizer.py` | Created | 18 test functions (22 parametrized cases) covering ECE (`BEC714A`), CSE (`BAD402`), and AI&ML (`BAD601`) fixtures. |

---

## 3. Architecture & Safeguards Implemented

1. **Deterministic-First Pre-Screen (`_estimate_subpart_deterministic`)**:
   - Evaluates Bloom lexical compliance (`is_exact_slot_compliant`), cognitive demand (`evaluate_cognitive_demand`), VTU hygiene (`check_vtu_question_hygiene`), singular directive (`validate_singular_directive`), multi-stage workload (`(i)..(vi)` roman sub-stages), excessive graduate-theory markers (`_EXCESSIVE_THEORY_RE`), and syllabus token overlap against `SubPartPlan.evidence_texts`.
   - Avoids unnecessary LLM calls for clearly grounded, well-scoped questions (`test_01_appropriate_vtu_question_unchanged` verified `0` LLM calls).

2. **D4 vs. D5 Calibration Policy**:
   - `D4` is **not** treated as a defect on `L5`/`L6` or `>=8M` slots (`test_03_d4_on_l5_not_falsely_flagged`, `test_18_ece_bec714a_d4_vs_d5_distinction`).
   - `D5` requires explicit supporting evidence (`excessive_requirement`, `excessive_reason`, `syllabus_evidence_examined`) (`test_13_d5_records_explicit_supporting_evidence`).
   - Nominal pacing (`1.8 min/mark`, `90m/50M` IAT / `180m/100M` SEE) is used strictly as a soft workload signal, never as a hard rejection threshold (`test_15_soft_pacing_signal_does_not_hard_reject`).

3. **Non-Downgrade & Contract Preservation (`_verify_preservation`)**:
   - Strictly enforces preservation of `marks`, `bloom` (no `L4 -> L2` or similar cognitive downgrade), `co`, `topic`, `module`, and `visual_requirement` (`figure_id` / `image_path` reference).
   - Failed or bounded-exhausted rewrites (`max_attempts=2`) preserve the original question text untouched (`test_10_bounded_retry_respects_max_attempts`, `test_11_failed_normalization_preserves_original_text`).

4. **Shadow Mode Integration**:
   - `AgentOrchestrator` runs `QuestionNormalizer` with `enable_rewrite=False` by default (`AION_NORMALIZER_REWRITE` env override).
   - `ExportGate.evaluate_dict` and all generated paper outputs remain completely unchanged while telemetry and `NormalizationReport` are captured (`test_17_orchestrator_shadow_mode_integration`).

---

## 4. Verification Results

Command:
```powershell
python -m pytest tests -v --tb=short
```
Result: **54 passed, 0 failed** (2.51s):
- `tests/test_api_pool.py`: 4 passed
- `tests/test_api_reliability.py`: 10 passed
- `tests/test_milestone1_core.py`: 7 passed
- `tests/test_milestone2_quality_and_api.py`: 7 passed
- `tests/test_vtu_rules.py`: 4 passed
- `tests/test_question_normalizer.py`: 22 passed (18 tests, including 5 parametrized Bloom preservation cases `L2`–`L6`)
