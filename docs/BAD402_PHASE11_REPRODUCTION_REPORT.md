# Phase 11 — BAD402 Controlled Reproduction & Observability Report

**Captured Run**: `paper_1c7f8168570a` (`workspace/runs/paper_1c7f8168570a.json`, `102,186` bytes)  
**Questions SHA-256**: `595ed04f38bae6c674a26d7568905e4f47bbbe8a051f6784ed83f746d7761`  
**Mode**: Shadow (`enable_rewrite=False`)

---

## 1. Controlled `BAD402` Reproduction Summary

| Metric | Observed Value |
| --- | --- |
| Upload (`POST /api/upload`) | `HTTP 201` |
| Generation (`POST /api/generate`) | `HTTP 200`, `paper_status: BLOCKED` |
| Planned / Generated / Validated | `10` / `9` / `9` |
| Unresolved Slots | `["module_4_Q7"]` (`WRITING_FAILURES`, `MISSING_EXPECTED_SLOT:module_4_Q7`) |
| Exact `writing_failures[0]` | `{"slot_id": "module_4_Q7", "failure_code": "COGNITIVE_DEMAND_MISMATCH", "failure_detail": "Subpart (a) failed after 3 attempts: L4 question lacks comparative dimensions, trade-offs, or structural relationships."}` |
| `EvaluationAgent` Failed Verdicts | `[]` (on the 9 generated slots; `module_1_Q2` was `OFF_TOPIC` and resolved by `RefinementAgent`) |
| `QuestionNormalizer` Telemetry | `mode: "shadow"`, `assessed: 9`, `ACCEPT_UNCHANGED: 9`, `D1: 1, D2: 4, D3: 4`, `llm_calls: 1`, `elapsed: 1.59s` |
| Slot Regeneration (`POST /api/regenerate-slot` on `module_4_Q7`) | `HTTP 200` (recovered `module_4_Q7` cleanly in this run) |

---

## 2. Live Plan Comparison (`module_1_Q1`, `module_2_Q4`, `module_4_Q7`)

The newly captured live `QuestionPlan`s in `workspace/runs/paper_1c7f8168570a.json` **match the reconstructed deterministic plans 100%**:
- **`module_1_Q1` (`CO1`, `L1`, `[6, 4]`)**: `(a)` `'Views of AI fall into four categories'` (`visual_required=True`, `fig_1`, `tb_13` p.1); `(b)` **`'learning'`** (`tb_8` p.1).
- **`module_2_Q4` (`CO2`, `L3`, `[6, 4]`)**: `(a)` **`'AI adopts the scientific method (1987–present)'`** (`tb_88` p.6); `(b)` **`'emergence of intelligent agents (1995–present)'`** (`tb_90` p.6).
- **`module_4_Q7` (`CO4`, `L4`, `[6, 4]`)**: `(a)` **`'A task environment is stochastic if uncertainty about outcomes is quantified in'`** (`visual_required=True`, `fig_5`, `tb_137` p.11) — **this exact slot failed 3 `WritingAgent` attempts with `COGNITIVE_DEMAND_MISMATCH` (`L4 question lacks comparative dimensions, trade-offs, or structural relationships`)**; `(b)` **`'No need to think ahead!'`** (`tb_171` p.12).

---

## 3. Regeneration `HTTP 422` Investigation
- On `paper_1c7f8168570a`, regenerating `module_4_Q7` succeeded (`HTTP 200`).
- Using the isolated Flask `test_client()` probe (`tests/test_run_diagnostics.py::test_10_flask_regenerate_422_captures_exact_response`), `/api/regenerate-slot` `HTTP 422` capture was verified end-to-end:
  - `rejection_stage: "WRITING_GENERATION"`
  - `http_status: 422`
  - `response_body: {"success": false, "error": "Regeneration failed; original question preserved (...)", "failure_code": "..."}`
  - `llm_reached: true`, `original_question_unchanged: true`.
- Note: Historical `paper_f8d7db01515d` and `paper_f78855bc0992` occurred before Phase 11 persistence was added, so their per-attempt raw LLM strings remain `UNDETERMINED`.

---

## 4. Verification & Final Verdict
- **Full Test Suite**: `70 passed, 0 failed` (after adding `test_10`).
- **Normalizer Lock**: `QuestionNormalizer()._enable_rewrite is False`.
- **ExportGate**: Remains fail-closed (`HTTP 403` when `BLOCKED`).
- **Original `AION`**: `HEAD` = `207e3278`, clean `git status --short`.

**Final Verdict: `OBSERVABILITY VERIFIED`**
