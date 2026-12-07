# Phase 14 — BAD601 Controlled Acceptance Report

**Generated Paper ID**: `paper_ff81b6cf6220`  
**Diagnostic Trace**: `workspace/runs/paper_ff81b6cf6220.json`  
**Questions SHA-256**: `2b1da787ea5f028eec99d45a704d4441b695bb375802ac73ddb9bb8deaed59d7`

---

## 1. Acceptance Criteria Results (`paper_ff81b6cf6220`)

| Criterion | Result |
| --- | --- |
| Planned / Generated / Validated Slots | **10 / 10 / 10** (`status: OK`, `export_eligible: True`, `100` planned marks across 5 modules) |
| Unresolved Slots | **0** (`[]`) |
| `module_1_Q1` & `module_5_Q10` | Both **passed** `EvaluationAgent` (`0` false-positive `OFF_TOPIC` flags) |
| Normalizer Mode & Accounting | `mode: "shadow"` (`enable_rewrite=False`), `planned: 10`, `assessed: 10`, `by_accounting_status: {"ASSESSED": 10}`, `by_status: {"ACCEPT_UNCHANGED": 10}`, `by_original_difficulty: {"D1": 1, "D2": 4, "D3": 5}` |
| PDF Export (`POST /api/download/pdf`) | `HTTP 200` — `276,174` bytes, `8` pages, `24,407` text chars (`Phase13_BAD601_paper_ff81b6cf6220.pdf`) |
| DOCX Export (`POST /api/export/docx`) | `HTTP 200` — `142,404` bytes, `1` table, `1` paragraph (`Phase13_BAD601_paper_ff81b6cf6220.docx`) |
| Automated Regression Suite | **87 passed, 0 failed** (`2.71s`) |
| Original `AION` Isolation | Untouched (`HEAD` = `207e3278`, clean `git status --short`) |

---

## 2. Qualification on Difficulty Distribution
The shadow normalizer's `D1: 1, D2: 4, D3: 5` distribution is a **model-assessed classification**, not independently calibrated ground truth. `enable_rewrite=False` remains locked pending human adjudication of `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`.

---

## 3. Final Verdict

**`PASS`**
