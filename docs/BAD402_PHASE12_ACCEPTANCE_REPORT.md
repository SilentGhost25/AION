# Phase 12 — BAD402 Controlled Acceptance Report

**Generated Paper ID**: `paper_150099d702b1`  
**Diagnostic Trace**: `workspace/runs/paper_150099d702b1.json`  
**Questions SHA-256**: `7ab401094c68fd719246350f2c0ef184e6d2a7e1ad9d8cdf6af4175f0661841e`

---

## 1. Automated Regression Suite
- `python -m pytest tests -q`: **74 passed, 0 failed** in `2.59s`.
- `QuestionNormalizer()._enable_rewrite is False` verified.
- Original `AION` repository untouched (`HEAD` = `207e3278`, clean `git status --short`).

---

## 2. Controlled `BAD402` Full-Paper Verification (`paper_150099d702b1`)

| Check | Result |
| --- | --- |
| Planned / Generated / Validated Slots | **10 / 10 / 10** (`status: OK`, `export_eligible: True`, `unresolved_slots: []`) |
| Normalizer Mode & Rewrite Lock | `mode: "shadow"` (`enable_rewrite=False`, zero mutations) |
| Normalizer Per-Slot Accounting | `planned: 10`, `assessed: 10`, `by_accounting_status: {"ASSESSED": 10}`, `by_status: {"ACCEPT_UNCHANGED": 10}`, `by_original_difficulty: {"D1": 1, "D2": 4, "D3": 5}`, `llm_calls: 1`, `elapsed_seconds: 2.476` |
| PDF Export (`POST /api/download/pdf`) | `HTTP 200` — `362,712` bytes, `8` pages, `29,630` extracted text characters (`Phase12_BAD402_paper_150099d702b1.pdf`) |
| DOCX Export (`POST /api/export/docx`) | `HTTP 200` — `190,137` bytes, `1` table, `1` paragraph (`Phase12_BAD402_paper_150099d702b1.docx`) |

---

## 3. Final Verdict

**`ACCEPTANCE PASSED`**

- `BAD402` achieved **10/10** planned, generated, validated, and normalizer-accounted slots on the first controlled run, with clean PDF and DOCX exports.
- `QuestionNormalizer` remains frozen in shadow mode (`enable_rewrite=False`); automatic normalization remains disabled pending human adjudication of `VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`.
