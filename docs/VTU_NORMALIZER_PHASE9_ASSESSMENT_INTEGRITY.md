# Phase 9 — Normalizer Assessment Integrity & Human Adjudication Preparation (READ-ONLY)

**Mode**: Shadow / Assessment-Only (`enable_rewrite=False`)  
**Reconciliation JSON**: [`VTU_NORMALIZER_PHASE7_PHASE8_RECONCILIATION.json`](VTU_NORMALIZER_PHASE7_PHASE8_RECONCILIATION.json)  
**Human Review Sheet (all human labels `PENDING`)**: [`VTU_NORMALIZER_HUMAN_REVIEW_SET.csv`](VTU_NORMALIZER_HUMAN_REVIEW_SET.csv)  
**Regression Suite**: **58 passed, 0 failed** (`tests/test_question_normalizer.py` + all existing regression tests)

---

## 1. Assessment-State Semantics Correction (`backend/agents/question_normalizer.py`)
`SubPartAssessment` and `QuestionNormalizationRecord` now explicitly separate assessment completeness and defect classification from question normalization:
- **`defect_classification`**: `NONE` | `QUESTION_DEFECT` | `SOLUTION_DEFECT` | `INSUFFICIENT_EVIDENCE` | `PROVIDER_DISAGREEMENT`
- **`assessment_completeness`**: `ASSESSMENT_COMPLETE` | `INSUFFICIENT_EVIDENCE` | `PROVIDER_DISAGREEMENT` | `ASSESSMENT_FAILURE`
- **Key behavioral guarantees**:
  1. A truncated or missing model solution no longer triggers `NORMALIZATION_REQUIRED` / `QUESTION_DEFECT`; it is classified as `SOLUTION_DEFECT` (`normalization_required=False`).
  2. Missing syllabus evidence (`evidence_texts=()`) or LLM parse/call failures produce `INSUFFICIENT_EVIDENCE` / `ASSESSMENT_FAILURE` (neither silently converted to `ACCEPT_UNCHANGED` nor falsely flagged as `NORMALIZATION_REQUIRED`).
  3. Only a verified defect in the question itself (e.g., genuine Bloom mismatch, `D5`, workload/hygiene violation) with sufficient evidence sets `defect_classification="QUESTION_DEFECT"` and `normalization_required=True`.

New regression tests (`tests/test_question_normalizer.py` `test_19`–`test_22`) verify all four state transitions.

---

## 2. Adjudication of the Two Phase 8 Live-Context Flags

### A. `BEC714A module_1_Q2(b)` (`4M`, `CO1`, Contracted `L2`)
- **Question**: *"Illustrate the derivation of the orbital period expression for a satellite in an elliptical orbit in terms of the semi-major axis, starting from the equality of gravitational and centripetal forces."*
- **Evidence**: Grounded in `tb_48` (p.5), `tb_41` (p.5), `tb_93` (p.8).
- **Phase 8 Flag**: `groq` returned `L2->L3`, `D2`, `issues=["Model solution appears truncated/incomplete"]` because `QuestionNormalizer` passed `solution[:400]` in the prompt.
- **Phase 9 Adjudication**: The question itself is grounded and proportionate (`4M` = `~7.2 min` nominal). Under the corrected semantics, this is a **`SOLUTION_DEFECT`** (or prompt-truncation artifact), **not** a `QUESTION_DEFECT` requiring question rewriting.

### B. `BAD601 module_5_Q10(b)` (`4M`, `CO5`, Contracted `L6`)
- **Question**: *"Design a mini-batch stochastic gradient descent training procedure for a deep neural network on a dataset of 1 million samples, satisfying a fixed mini-batch size of 256 and meeting the requirement of computing the parameter update as the average gradient over each mini-batch."*
- **Evidence**: Grounded in `tb_184` (p.75), `tb_167` (p.70), `tb_175` (p.74).
- **Phase 8 Flag**: `groq` returned `L6->L4`, `D2`, `normalization_required=True` (`issues=[]`).
- **Phase 9 Adjudication**: Despite the `L6` verb *"Design"*, the task only asks for the standard textbook mini-batch SGD loop with two fixed constants (`256`, average gradient) — it does **not** require genuine architectural creation or multi-constraint synthesis (`L6`). This is a **plausible `QUESTION_DEFECT` (Bloom contract mismatch)** routed to human SME review in `VTU_NORMALIZER_HUMAN_REVIEW_SET.csv` (without auto-downgrading `L6`).

---

## 3. Benchmark Cohort Reconciliation (Phase 7 vs. Phase 8)
- **Cohort Identity**: `0` identical subparts between the Phase 7 historical PDF cohort (30 questions from `BEC714A.pdf`, `Pooled_BAD402.pdf`, `Pooled_BAD601.pdf`) and the Phase 8 newly generated live `AgentContext` cohort (30 new questions).
- **Direct Historical Reassessment**: Only the 6 subparts in `phase7_flagged_cross_provider_recheck` were direct reassessments of Phase 7 questions (all 6 marked `INSUFFICIENT_EVIDENCE` due to missing `solution` and `evidence_texts` in exported PDFs). All details are recorded in [`VTU_NORMALIZER_PHASE7_PHASE8_RECONCILIATION.json`](VTU_NORMALIZER_PHASE7_PHASE8_RECONCILIATION.json).

---

## 4. Final Verdict

**Verdict: `PASS — READY FOR HUMAN ADJUDICATION`**

- `enable_rewrite=False` remains locked.
- All human labels in [`VTU_NORMALIZER_HUMAN_REVIEW_SET.csv`](VTU_NORMALIZER_HUMAN_REVIEW_SET.csv) (`42` rows covering Phase 7 flags, Phase 8 flags, and representative `L1`–`L6` / `D1`–`D4` questions) remain **`PENDING`** for independent SME review.
- Active rewriting remains disabled pending human adjudication.
