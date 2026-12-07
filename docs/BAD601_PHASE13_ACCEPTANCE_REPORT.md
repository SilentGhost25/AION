# Phase 13 — BAD601 Controlled Acceptance Report

**Generated Paper ID**: `paper_741bc7832373`  
**Diagnostic Trace**: `workspace/runs/paper_741bc7832373.json`  
**Questions SHA-256**: `f6c529afbe93119f5c82820466899a4ef1cb57557a242d454b08aacc76699e6b`

---

## 1. Automated Verification
- **Complete Regression Suite**: `81 passed, 0 failed` (`test_api_pool`, `test_api_reliability`, `test_milestone1_core`, `test_milestone2_quality_and_api`, `test_question_normalizer` `test_01`–`test_35`, `test_run_diagnostics` `test_01`–`test_10`, `test_vtu_rules`).
- **Normalizer Lock**: `QuestionNormalizer()._enable_rewrite is False`.
- **Original `AION` Isolation**: Untouched (`HEAD` = `207e3278`, clean `git status --short`).

---

## 2. Controlled `BAD601` Run (`paper_741bc7832373`)

| Check | Result |
| --- | --- |
| Planned / Generated / Validated | **10 / 10 / 9** (`status: BLOCKED`, `export_eligible: False`) |
| Unresolved Slots | `["module_1_Q1"]` (`module_5_Q10` was resolved!) |
| Normalizer Accounting | `planned: 10`, `assessed: 10`, `by_accounting_status: {"ASSESSED": 10}`, `by_status: {"ACCEPT_UNCHANGED": 10}`, `by_original_difficulty: {"D1": 1, "D2": 4, "D3": 5}`, `mode: "shadow"`, `1.322s`, `1` LLM call |
| PDF / DOCX Export | Skipped (paper blocked by `ExportGate`; stopped without retrying per Phase 13 rule) |

---

## 3. Exact New Failure Captured (`module_1_Q1`)
From `workspace/runs/paper_741bc7832373.json`:
- **`QuestionPlan` for `module_1_Q1`**:
  - Parent `topic`: `"Supervised Learning"`
  - Subpart `(a)` `topic`: `"Supervised Learning"` (`6M`, `L1`, `CO1`, `fig_1`)
  - Subpart `(b)` `topic`: **`"Unsupervised Learning"`** (`4M`, `L1`, `CO1`)
- **`EvaluationAgent` Verdict**: `reason_code: "OFF_TOPIC"`, `detail: "Subpart (b) asks about unsupervised learning (clustering vs density estimation) while the question slot topic is Supervised Learning."`
- **`RefinementAgent` Outcome**: `resolved: false`, `reason_out: "LLM_REPAIR_FAILED"`.
- **Root Cause of New Failure**: `EvaluationAgent` compares subpart `(b)` against the parent `QuestionPlan.topic` (`"Supervised Learning"`) instead of subpart `(b)`'s own `SubPartPlan.topic` (`"Unsupervised Learning"`), generating a false-positive `OFF_TOPIC` flag on multi-topic questions (also observed on `module_1_Q2` and `module_3_Q5` in the same run).

---

## 4. Final Verdict

**`PARTIAL ACCEPTANCE`**

- `PlanningAgent` topic-fragment filtering resolved `module_5_Q10` and passed all `81/81` automated tests without regressions to `BAD402` or `BEC714A`.
- However, `BAD601` remained `9/10` (`BLOCKED` at `module_1_Q1`) due to the newly surfaced `EvaluationAgent` parent-vs-subpart topic comparison bug. Automatic normalization remains disabled.
