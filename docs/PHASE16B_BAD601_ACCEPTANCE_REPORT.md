# Phase 16B — Controlled BAD601 Acceptance Report

**Date:** 2026-12-05  
**Course:** `BAD601` — Deep Learning and Reinforcement Learning (`AI&ML`, `IAT1`, `VTU_2022_NEP`)  
**Run ID:** `paper_1f457e6f51cb` (`workspace/runs/paper_1f457e6f51cb.json`)  
**Verdict:** **`PARTIAL`** *(Module 2 `module_2_Q4` L3 false negative resolved and grounded question generated/validated; Module 3 `module_3_Q5` remains fail-closed `INSUFFICIENT_L3_EVIDENCE` as expected per Phase 16A, so overall paper export remains blocked.)*

---

## 1. Controlled Run Outcomes

| Metric | Phase 16 Baseline (`paper_0499e5e72640`) | Phase 16B (`paper_1f457e6f51cb`) |
|---|---|---|
| `planned_slots` | `10` | `10` |
| `generated_slots` | `8` | **`9`** |
| `validated_slots` | `8` | **`9`** |
| `unresolved_slots` | `2` (`module_2_Q4`, `module_3_Q5`) | **`1`** (`module_3_Q5` only) |
| `insufficient_l3_evidence_slots` | `['module_2_Q4(a)', 'module_2_Q4(b)', 'module_3_Q5(a)', 'module_3_Q5(b)']` | **`['module_3_Q5(a)', 'module_3_Q5(b)']`** |
| `qa_report.status` | `BLOCKED` | `BLOCKED` (`MISSING_EXPECTED_SLOT:module_3_Q5`) |
| `export_eligible` / `POST /api/download/pdf` | `False` / `SKIPPED_BLOCKED` | `False` / `HTTP 403` |
| `normalization` (Shadow) | `ASSESSED: 8, GENERATION_FAILED: 2` | `ASSESSED: 9, GENERATION_FAILED: 1`, `ACCEPT_UNCHANGED: 9`, `mode="shadow"`, `llm_calls=0` |
| `wall_seconds` | `47.0s` | `96.35s` (`writing=34.915s`, `evaluation=9`, `failures=4`, `refinement_resolved=9`, `unresolved=0`) |

---

## 2. Recovered `module_2_Q4` (`CO2`, `L3`) Verification

### 2.1 Planning & Evidence Provenance (`workspace/runs/paper_1f457e6f51cb.json`)
- **Topic Selected:** `K folds cross-validation` (`(a)` 6 marks, `(b)` 4 marks; `CO2`, `L3`).
- **Reconstructed Primary Evidence:** `block_id: "tb_82"`, `constituent_block_ids: ["tb_82", "tb_83", "tb_84", "tb_85"]`, `page: 28`, `pages: [28]`.
- **Supporting Evidence:** `tb_88` (`p. 31`), `tb_74` (`p. 24`).

### 2.2 Generated Question Grounding
- **`module_2_Q4(a)` (6 marks):** *"Compute the overall cross‑validation accuracy for a 5‑fold cross‑validation on a dataset containing 500 samples, where the validation accuracies obtained on the five folds are 78.4 %, 81.2 %, 79.5 %, 80.1 % and 77.8 %. Also state how many samples are used for training and testing in each fold."*
  - **Grounding:** Directly applies the recovered 5-step K-fold procedure (`tb_82`–`tb_85`, `p. 28`: partitioning into $k$ equal slices, $k-1$ training folds vs. $1$ test fold, computing per-fold metric, and averaging scores).
- **`module_2_Q4(b)` (4 marks):** *"Calculate the standard deviation of the validation accuracies obtained from a 5‑fold cross‑validation on a dataset of 1,200 samples, where the model’s validation accuracies for the five folds are 78 %, 82 %, 80 %, 79 % and 81 %."*
  - **Grounding:** Computes mean (`80 %`) and dispersion (`√2 ≈ 1.41 %`) over 5-fold validation scores.
- Both subparts passed `EvaluationAgent` and `RefinementAgent` (`is_unresolved: false`, `failure_code: null`) and were `ASSESSED` (`ACCEPT_UNCHANGED`) in shadow normalization.

---

## 3. Fail-Closed `module_3_Q5` (`CO3`, `L3`) & Invariants

- **`module_3_Q5` (`CO3`, `L3`):** Remained fail-closed (`INSUFFICIENT_L3_EVIDENCE`: `"Module 3 lacks sufficient L3 procedural or quantitative evidence for module_3_Q5."`) with no Bloom downgrade or CO remapping.
- **Export Gate:** `export_eligible=False`; `POST /api/download/pdf` returned `HTTP 403`.
- **Invariants Verified:**
  - `QuestionNormalizer()._enable_rewrite == False`
  - `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`: `42` rows, `42` `HUMAN_DECISION=PENDING`
  - Original `AION` repository: `HEAD` = `207e3278`, clean working tree
  - Full `pytest` suite: `124 passed` (`0` failed, `0` skipped)
