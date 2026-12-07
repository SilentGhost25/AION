# Phase 16C — Cross-Course Repeatability & Regression Acceptance Report (Post-Phase 16B)

**Date:** 2026-12-05  
**Scope:** Fresh sequential live generation across `BEC714A` (ECE), `BAD601` (AI&ML), and `BAD402` (CSE) against the Phase 16B implementation, plus full `pytest` regression suite and invariant verification.  
**Constraints Observed:** No classifier modifications, no blueprint changes, no Bloom downgrades, `QuestionNormalizer` shadow-only (`_enable_rewrite = False`), `42` pending human labels untouched, original `AION` untouched at `HEAD` `207e3278`.

---

## 1. Per-Course Results

| Course | Run ID (`paper_id`) | Source PDF SHA-256 Prefix | Status | Planned / Generated / Validated / Assessed | Unresolved Slots | Exports / Regen Gate | Verdict |
|---|---|---|---|---|---|---|---|
| `BEC714A` | `paper_82f6fdc4d429` | `68c9fe0be752695b` | `OK` | `10 / 10 / 10 / 10` | `0` | PDF `HTTP 200` (`251,574` bytes, `9` pages, `29,075` chars); DOCX `HTTP 200` (`122,360` bytes, `1` table, `1` paragraph) | **`GENERATION_PASS`** |
| `BAD601` | `paper_48bb9fab0ff1` | `5be5862a18b72b6a` | `BLOCKED` | `10 / 8 / 8 / 8` | `2` (`module_3_Q5`, `module_4_Q7`) | PDF `HTTP 403` (`export_eligible=False`); `/api/regenerate-slot` on `module_3_Q5` -> **`HTTP 422`** (`INSUFFICIENT_L3_EVIDENCE`) | **`GENERATION_BLOCKED_BY_SOURCE_AND_WRITING_DUPLICATE`** |
| `BAD402` | `paper_4a747f826bf7` | `5f3d7a3bd561c674` | `BLOCKED` | `10 / 9 / 9 / 9` | `1` (`module_2_Q4`) | PDF `HTTP 403` (`export_eligible=False`); `/api/regenerate-slot` on `module_2_Q4` -> **`HTTP 422`** (`INSUFFICIENT_L3_EVIDENCE`) | **`GENERATION_BLOCKED_BY_SOURCE`** |

---

## 2. Acceptance Conditions Verification

1. **`BEC714A` retains 10/10 pass:** **PASS** (`paper_82f6fdc4d429`, `10/10` validated and `ASSESSED`, PDF `251,574` bytes & DOCX `122,360` bytes exported at `HTTP 200`, `wall=93.82s`).
2. **`BAD601` Module 2 `Q4` works; Module 3 `Q5` remains fail-closed:** **PASS (for L3 gating)**
   - `module_2_Q4` (`CO2`, `L3`) planned on `K folds cross-validation` with reconstructed evidence `constituent_block_ids=["tb_82", "tb_83", "tb_84", "tb_85"]` (`p. 28`), generated and passed `EvaluationAgent` (`pass`) and shadow normalization (`ASSESSED`, `ACCEPT_UNCHANGED`).
   - **Grounding Verification of `module_2_Q4`:**
     - `(a)` (6 marks): Computes per-fold accuracy from 5 folds' confusion matrices (`0.90, 0.85, 0.95, 0.90, 0.90`) and averages them (`0.90`), directly applying Steps 4–5 of `tb_82`–`tb_85` (`p. 28`).
     - `(b)` (4 marks): Computes the average validation accuracy across 5 folds (`79.32%`), directly applying Step 5 of `tb_82`–`tb_85` (`p. 28`).
   - `module_3_Q5` (`CO3`, `L3`) remained fail-closed (`INSUFFICIENT_L3_EVIDENCE`), and `/api/regenerate-slot` returned **`HTTP 422`**.
   - **Additional Writing Failure Observed (`module_4_Q7`):** `module_4_Q7` (`CO4`, `L4`) failed in `WritingAgent` with `DUPLICATE_QUESTION` on subpart `(b)` (`Deep Learning Challenges contd…`) after 3 attempts (`8/10` validated overall). This is a `WritingAgent` deduplication failure unrelated to Phase 16B L3 classification.
3. **`BAD402` Module 3 `Q5` works; Module 2 `Q4` remains fail-closed:** **PASS**
   - `module_3_Q5` (`CO3`, `L3`) generated, validated, and was `ASSESSED` (`9/10` overall).
   - `module_2_Q4` (`CO2`, `L3`) remained fail-closed (`INSUFFICIENT_L3_EVIDENCE`), and `/api/regenerate-slot` returned **`HTTP 422`**.
4. **No unsupported calculations, Bloom downgrades, or regeneration bypasses:** **PASS** (verified in all 3 run traces and `HTTP 422` / `HTTP 403` responses).
5. **Full regression suite passes:** **PASS** (`python -m pytest tests -q` -> **`124 passed`**, `0` failed, `0` skipped).

---

## 3. Invariants Verified

- `QuestionNormalizer()._enable_rewrite == False` (shadow-only mode across all 3 runs: `BEC714A` `10/10 ASSESSED`, `BAD601` `8/10 ASSESSED`, `BAD402` `9/10 ASSESSED`).
- `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`: `42` rows, `42` `HUMAN_DECISION=PENDING`.
- Original `AION` repository: `HEAD` = `207e3278`, clean working tree.
