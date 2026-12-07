# Phase 16F — Post-Phase-16E Cross-Course Regression Acceptance Report

**Date:** 2026-12-05  
**Scope:** Sequential cross-course regression acceptance (`BEC714A`, `BAD601`, `BAD402`) on the frozen Phase 16E implementation, full `pytest` suite, content-level grounding inspection, and invariant verification.  
**Constraints Observed:** Zero production code modifications, `dedup.py` thresholds unchanged (`0.58` sibling / `0.73` cross-paper), `QuestionNormalizer()._enable_rewrite == False`, `42/42` human labels `PENDING`, original `AION` untouched at `HEAD` `207e3278`.

---

## 1. Sequential Cross-Course Execution Summary

| Order | Course | Run ID (`paper_id`) | Source SHA-256 Prefix | QA Status | Planned / Generated / Validated / Assessed | Unresolved Slots | Exports / Regen Gate | Wall Time |
|---|---|---|---|---|---|---|---|---|
| 1 | `BEC714A` | `paper_df2b532ad935` | `68c9fe0be752695b` | `OK` | `10 / 10 / 10 / 10` | `0` | PDF `HTTP 200` (`251,992` bytes, `9` pages, `28,015` chars); DOCX `HTTP 200` (`122,321` bytes, `1` table, `1` paragraph) | `89.75s` |
| 2 | `BAD601` | `paper_b6265effd6ab` | `5be5862a18b72b6a` | `BLOCKED` | `10 / 9 / 9 / 9` | `1` (`module_3_Q5`) | PDF `HTTP 403` (`export_eligible=False`); `/api/regenerate-slot` on `module_3_Q5` -> **`HTTP 422`** (`INSUFFICIENT_L3_EVIDENCE`) | `46.94s` |
| 3 | `BAD402` | `paper_2f2189ff8729` | `5f3d7a3bd561c674` | `BLOCKED` | `10 / 9 / 9 / 9` | `1` (`module_2_Q4`) | PDF `HTTP 403` (`export_eligible=False`); `/api/regenerate-slot` on `module_2_Q4` -> **`HTTP 422`** (`INSUFFICIENT_L3_EVIDENCE`) | `52.06s` |

### Telemetry & Normalizer Breakdown
- **`BEC714A`:** `writing=61.037s` (`failures=0`), `evaluation=10` (`failures=5`), `refinement=5` (`resolved=10, unresolved=0`), `normalization` (`mode="shadow"`, `ASSESSED: 10`, `ACCEPT_UNCHANGED: 10`, `D1:1, D2:4, D3:5`, `llm_calls=0`, `0.004s`).
- **`BAD601`:** `writing=42.394s` (`failures=1` — `module_3_Q5`), `evaluation=9` (`failures=0`), `refinement=0` (`resolved=9, unresolved=0`), `normalization` (`mode="shadow"`, `ASSESSED: 9, GENERATION_FAILED: 1`, `ACCEPT_UNCHANGED: 9`, `D1:1, D2:3, D3:4, D4:1`, `llm_calls=1`, `1.238s`).
- **`BAD402`:** `writing=46.056s` (`failures=1` — `module_2_Q4`), `evaluation=9` (`failures=0`), `refinement=0` (`resolved=9, unresolved=0`), `normalization` (`mode="shadow"`, `ASSESSED: 9, GENERATION_FAILED: 1`, `ACCEPT_UNCHANGED: 9`, `D1:1, D2:3, D3:5`, `llm_calls=1`, `2.318s`).

---

## 2. Content-Level Verification (`BAD601`, `BEC714A`, `BAD402`)

### 2.1 `BAD601` (`paper_b6265effd6ab`)
- **`module_2_Q4` (`CO2`, `L3`) — Grounded & Assessed:**
  - `(a)` `K folds cross-validation` (`tb_82` p. 28, `tb_88` p. 31, `tb_86` p. 29): *"Given a hypothetical dataset of 1200 samples, apply 5-fold cross-validation to estimate the model's out-of-sample performance. Calculate the size of the training set and test set for each fold, and compute the final average accuracy if the accuracies obtained on the five test folds are 0.82, 0.79, 0.85, 0.81, and 0.83."* -> Explicitly framed as `"a hypothetical dataset"`, and computes `240` test / `960` train samples per fold and `0.82` (`82%`) average accuracy.
  - `(b)` `Bias Variance Tradeoff` (`tb_56`, `tb_58`, `tb_53` p. 18): *"determine the expected mean‑squared error on test data for a regression model that has bias = 0.5, variance = 0.8 and irreducible error (noise) = 0.3."* -> Computes `0.25 + 0.8 + 0.3 = 1.35`, clearly supplied as model parameters rather than source measurements.
- **`module_3_Q5` (`CO3`, `L3`) — Fail-Closed:** Blocked at planning (`INSUFFICIENT_L3_EVIDENCE`), `/api/regenerate-slot` returned **`HTTP 422`**.
- **`module_4_Q7` (`CO4`, `L4`) — Distinct & Source-Supported (No Collision with `M3 Q6(a)`):**
  - `(a)` `Deep Learning Challenges` (`tb_142` p. 57, `tb_143` p. 58, `tb_148` p. 60): *"Analyse the effect of increasing network depth on (i) hierarchical feature abstraction and (ii) the risk of vanishing gradients in a standard feed-forward deep neural network."* -> Supported by `tb_143` (`Vanishing and Exploding Gradients`) and `tb_148` (`stacking of several nonlinear transformations`).
  - `(b)` `Optimization for training deep models` (`tb_152` p. 62, `tb_148` p. 60, `tb_160` p. 66): *"Compare the effect of using classical momentum SGD and the Adam optimizer on the convergence speed and training stability when optimizing a deep neural network’s parameters θ."* -> Supported by `tb_152` (`finding the parameters θ ... reduce a cost function J(θ)`) and `tb_160` (`Optimization algorithms for training deep models (like SGD, Adam, RMSprop)`).

### 2.2 `BEC714A` (`paper_df2b532ad935`) & `BAD402` (`paper_2f2189ff8729`)
- **`BEC714A`:** `10/10` validated (`OK`), `module_2_Q4` (`Molniya Orbit` / `Please note: In Problems 2`, `pp. 20, 33–34`), `module_3_Q5` (`pp. 48, 51, 53, 55–56`), `module_5_Q10` (`Effect of Altitude` / `Effect of Latitude`, `pp. 90–91`). PDF (`251,992` bytes) and DOCX (`122,321` bytes) exported at `HTTP 200`.
- **`BAD402`:** `module_3_Q5` (`Intelligent Agents` / `Agents and environment`, `tb_100`, `tb_101`, `tb_103` `p. 8`) generated and `ASSESSED`; `module_2_Q4` remained fail-closed (`INSUFFICIENT_L3_EVIDENCE`, `/api/regenerate-slot` -> **`HTTP 422`**).

---

## 3. Regression Suite & Invariants

- **Complete `pytest` suite (`python -m pytest tests -q`):** **`131 passed`** (`0` failed, `0` skipped).
- **`dedup.py` thresholds:** Unchanged (`0.58` sibling / `0.73` cross-paper).
- **Normalizer:** `QuestionNormalizer()._enable_rewrite == False` (shadow-only).
- **Human Adjudication Labels:** `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv` — `42` rows, `42` `HUMAN_DECISION=PENDING`.
- **Original `AION`:** `HEAD` = `207e3278`, clean working tree.

---

## 4. Separate Phase 16F Verdicts

| Area | Verdict | Rationale |
|---|---|---|
| **`BAD601` Phase 16E Recovery** | **`PASS` (for M2 Q4 & M4 Q7) / `BLOCKED` (for M3 Q5)** | `M2 Q4` and `M4 Q7` both recovered cleanly with grounded, distinct questions (`9/10` validated); `M3 Q5` remains legitimately source-blocked (`INSUFFICIENT_L3_EVIDENCE`). |
| **`BEC714A` Regression** | **`PASS`** | Retained `10/10` validation, orbital/equation evidence selection, and `HTTP 200` PDF/DOCX exports. |
| **`BAD402` Regression** | **`PASS` (regression-free)** | Retained `M3 Q5` generation (`9/10` validated) and fail-closed `M2 Q4` block (`HTTP 422` on regeneration). |
| **Full-Paper Generation & Export** | **`PARTIAL` (`1/3` exported)** | `BEC714A` exported (`10/10`); `BAD601` (`9/10`) and `BAD402` (`9/10`) remain export-blocked (`HTTP 403`) due to source-insufficient L3 modules (`BAD601` M3, `BAD402` M2). |
| **Overall Cross-Course Repeatability** | **`PARTIAL`** | Pipeline behavior is now consistent and regression-free across all 3 courses, but full 3-course exportable paper generation remains blocked by genuine L3 source-insufficiency in `BAD601` M3 and `BAD402` M2. |
