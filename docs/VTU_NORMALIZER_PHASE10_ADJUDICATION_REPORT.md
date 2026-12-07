# Phase 10 — VTU Normalizer Human Adjudication & Calibration Report (READ-ONLY)

**Mode**: Shadow / Assessment-Only (`enable_rewrite=False`)  
**Prioritized Human Labels Sheet**: [`VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`](VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv) (`42` rows, all `PENDING`)  
**Calibration Output**: [`VTU_NORMALIZER_PHASE10_CALIBRATION.json`](VTU_NORMALIZER_PHASE10_CALIBRATION.json)  
**Interactive Adjudication Tool**: [`scripts/adjudicate_normalizer.py`](../scripts/adjudicate_normalizer.py)

---

## 1. Record Accounting (Strict Separation of Evidence & Human Ground Truth)

| Category | Count | Notes |
| --- | ---: | --- |
| **Total Review Dataset Records** | **42** | All 42 rows preserved from `VTU_NORMALIZER_HUMAN_REVIEW_SET.csv` with stable `row_id` (`HR-001`–`HR-042`) and `subpart_id`. |
| **Human-Reviewed Records** | **0** | No human SME labels have been supplied yet; no reviewer identities, decisions, or timestamps were invented. |
| **Pending Records** | **42** | All 42 rows have `HUMAN_BLOOM_LEVEL=PENDING`, `HUMAN_DIFFICULTY=PENDING`, `HUMAN_DECISION=PENDING`. |
| **Model-Only Assessments** | **42** | All current Bloom/difficulty labels in the review set are model predictions, not validated ground truth. |
| **Insufficient-Evidence Records** | **6** | Phase 7 PDF-only rows lacking original `SubPartPlan.evidence_texts` and `SubPart.solution`. |
| **Provider Disagreement Records** | **3** | Dual-provider Phase 7 recheck rows where `nvidia_nim` and `groq` differed on Bloom or difficulty (`BEC714A module_5_Q10(a)/(b)`, `BAD601 module_5_Q10(b)`). |

---

## 2. Prioritized Adjudication Queue

Rows in [`VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`](VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv) are sorted by priority tier so human reviewers adjudicate high-signal cases first:

| Priority Tier | Count | Description |
| --- | ---: | --- |
| `P1_QUESTION_DEFECT` | 1 | `BAD601 module_5_Q10(b)` (`L6 -> L4`, `D2`, live `AgentContext`). |
| `P2_SOLUTION_DEFECT` | 2 | Solution-quality / prompt-truncation observations (including `BEC714A module_1_Q2(b)`). |
| `P3_PROVIDER_DISAGREEMENT` | 3 | Dual-provider Phase 7 recheck rows with cross-provider variance. |
| `P4_INSUFFICIENT_EVIDENCE` | 3 | Remaining Phase 7 historical PDF rows lacking generation-time context. |
| `P5_ACCEPT_D3_D4_SAMPLE` | 8 | Representative `D3` and `D4` `ACCEPT_UNCHANGED` live-context subparts. |
| `P6_ACCEPT_D1_D2_SAMPLE` | 25 | Representative `D1` and `D2` `ACCEPT_UNCHANGED` live-context subparts. |

---

## 3. Calibration Analysis Status

Per Phase 10 rules, **`PENDING` rows are never scored**:
- `bloom_level_agreement`: `null`
- `difficulty_level_agreement`: `null`
- `false_positive_normalization_rate`: `null`
- `false_negative_normalization_rate`: `null`
- `bloom_confusion_matrix`: `{}`
- `difficulty_confusion_matrix`: `{}`

To conduct human adjudication and automatically compute calibration metrics once labels are entered:
```powershell
python scripts\adjudicate_normalizer.py --review --reviewer "<SME_NAME>"
```
Running `python scripts\adjudicate_normalizer.py` after labels are recorded updates [`VTU_NORMALIZER_PHASE10_CALIBRATION.json`](VTU_NORMALIZER_PHASE10_CALIBRATION.json) using only non-`PENDING` rows, keeping Bloom alignment and difficulty calibration strictly separate.

---

## 4. Final Verdict

**Verdict: `NEEDS MORE HUMAN LABELS`**

- `enable_rewrite=False` remains locked; automatic normalization is **not** enabled.
- `0` human-reviewed labels exist today; independent SME adjudication of [`VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`](VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv) is required before any calibration accuracy claim or controlled active-normalization experiment.
