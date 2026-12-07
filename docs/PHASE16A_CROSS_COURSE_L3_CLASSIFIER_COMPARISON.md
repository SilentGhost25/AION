# Phase 16A — Cross-Course L3 Classifier Comparison (`BEC714A`, `BAD402`, `BAD601`)

**Date:** 2026-12-05  
**Scope:** Read-only cross-course comparison of `_supports_l3_application()` decisions on `module_2_Q4` (`CO2`, `L3`) and `module_3_Q5` (`CO3`, `L3`) across `BEC714A`, `BAD402`, and `BAD601` using Phase 16 run traces (`paper_4719d07d4138`, `paper_56f70c7eb22b`, `paper_0499e5e72640`).

---

## 1. Cross-Course L3 Evidence Comparison Table

| Course & Module | Slot | Topic(s) Evaluated | Representative Evidence (`block_id`, `page`) | Regex Match (`_supports_l3_application`) | Classifier Decision | Source Reality |
|---|---|---|---|---|---|---|
| **`BAD402` M2** | `module_2_Q4` (`CO2/L3`) | `birth of artificial intelligence (1956)`, `Early enthusiasm, great expectations (1952–1969)` | `tb_75`, `tb_76` (`p. 5`), `tb_79`, `tb_80` (`p. 6`) — historical narrative (`_YEAR_RANGE_RE` + `"The period from 1952 to"`) | `quant=[]`, `proc=[]`, `year=['(1956)']` -> **`False`** (0/10 topics pass) | **Rejected** (`INSUFFICIENT_L3_EVIDENCE`) | **True Negative:** Purely historical narrative |
| **`BAD402` M3** | `module_3_Q5` (`CO3/L3`) | `Intelligent Agents`, `Agents and environment` | `tb_100`, `tb_101` (`p. 8`), `tb_113`, `tb_114` (`p. 9`) — `Percept Sequence`, `Agent Function`, vacuum-cleaner table (`tb_103`), PEAS | `proc=['Percept Sequence', 'Agent Function']` -> **`True`** (7/7 topics pass) | **Accepted** (generated & validated) | **True Positive:** Formal agent-function & PEAS specification |
| **`BEC714A` M2** | `module_2_Q4` (`CO2/L3`) | `Molniya Orbit`, `Please note: In Problems 2` | `tb_492` (`p. 33`), `tb_495` (`p. 34`: `40 000 km`, `400 km`), `tb_283`, `tb_268` (`p. 20`: `=`), `tb_227` (`p. 18`: `given by`) | `quant=['000 km', '400 km', 'given by', '=']` -> **`True`** (5/5 topics pass) | **Accepted** (generated & validated) | **True Positive:** Quantitative orbital mechanics & worked problems |
| **`BEC714A` M3** | `module_3_Q5` (`CO3/L3`) | `thrust is applied at either of the two nodes`, `point of application of this thrust...` | `tb_610` (`p. 48`), `tb_676` (`p. 55`: `(90° + i/2) =`), `tb_678` (`p. 55`: `Problem 3.3`) | `quant=['=', '7000 km']` -> **`True`** (4/5 topics pass) | **Accepted** (generated & validated) | **True Positive:** Quantitative orbital maneuvers & worked problems |
| **`BAD601` M2** | `module_2_Q4` (`CO2/L3`) | `Here, the value of 29 should have been predicted at 79, then`, `K folds cross-validation` | `tb_63`–`tb_64` (`p. 20`), `tb_82`–`tb_86` (`pp. 28–29`: 5-step K-fold CV), `tb_59` (`p. 18`: `𝐓𝐨𝐭𝐚𝐥𝐄𝐫𝐫𝐨𝐫= ...`), `tb_80` (`p. 27`: `K = 3`) | `quant=[]`, `proc=[]` -> **`False`** (0/4 topics pass) | **Rejected** (`INSUFFICIENT_L3_EVIDENCE`) | **False Negative (`EXTRACTION_OR_CLASSIFICATION_FAILURE`):** Valid 5-step CV procedure & error equation missed |
| **`BAD601` M3** | `module_3_Q5` (`CO3/L3`) | `Shallow Learning`, `Deep Learning` | `tb_93` (`p. 34`), `tb_95` (`p. 35`), `tb_97` (`p. 36`), `tb_101` (`p. 38`) — conceptual definitions & layer hierarchy overview | `quant=[]`, `proc=[]` -> **`False`** (0/6 topics pass) | **Rejected** (`INSUFFICIENT_L3_EVIDENCE`) | **True Negative:** Purely conceptual introductory slides |

---

## 2. Consistency & Root-Cause Analysis

### 2.1 Are Evidence Standards Consistent Across Courses?
- **For quantitative STEM courses (`BEC714A`) and explicit symbolic/AI-agent terminology (`BAD402` M3):** `_supports_l3_application()` applies a consistent structural bar — requiring either quantitative formulas/units (`_L3_QUANTITATIVE_STRUCT_RE`) or named procedural/specification constructs (`_L3_PROCEDURAL_STRUCT_RE`).
- **For `BAD601` Module 2 vs. `BAD402` Module 3:** There is an **asymmetry**:
  1. `BAD402` Module 3 was explicitly covered in Phase 15D via domain-agnostic AI-agent terms (`agent function`, `percept sequence`, `peas description`) added to `_L3_PROCEDURAL_STRUCT_RE`.
  2. `BAD601` Module 2's `K folds cross-validation` (`tb_82`–`tb_86`, `pp. 28–29`) is structurally a **5-step algorithmic procedure** (`"Here's how it works: 1. ... 2. ... 3. ... 4. ... 5. ..."`), which is *more* explicitly procedural than `PEAS`, yet `_L3_PROCEDURAL_STRUCT_RE` only checks `step\s*\d+` and `algorithm`, not numbered step lists (`1. ... 2. ...`) or cross-validation/model-evaluation procedures.
  3. Simultaneously, `BAD601` Module 2's quantitative evidence was hidden from `_supports_l3_application()` by two extraction/retrieval mechanics:
     - `tb_59` (`p. 18`) encodes `TotalError = Bias² + Variance + IrreducibleError` in Unicode mathematical bold (`𝐓𝐨𝐭𝐚𝐥𝐄𝐫𝐫𝐨𝐫`, `𝐁𝐢𝐚𝐬𝟐`), so `[a-z0-9]+` in `_select_evidence_for_topic()` gives it `0` token overlap with `"Bias Variance Tradeoff"`.
     - `tb_82`–`tb_85` (`p. 28`) split the 5-step K-fold procedure across 4 separate `TextBlock`s, so only step 1 (`tb_82`) appears in the evidence snippet.

### 2.2 Why `BAD601` Module 3 Differs
- Unlike `BAD601` Module 2, `BAD601` Module 3 (`pp. 34–49`) genuinely contains **no** equations, **no** numbered procedures, **no** worked examples, and **no** formal specification framework.
- Its rejection by `_supports_l3_application()` is consistent with `BAD402` Module 2: both modules lack L3 application evidence in their segmented page ranges, even though `CO_BLOOM_BANDS` assigns `L3` to `module_2_Q4` (`CO2`) and `module_3_Q5` (`CO3`).

---

## 3. Summary of Findings (No Code Changes Applied)
- **Consistent True Positives:** `BEC714A` (M2, M3) and `BAD402` (M3).
- **Consistent True Negatives:** `BAD402` (M2) and `BAD601` (M3).
- **Identified False Negative:** `BAD601` (M2), caused by PDF block fragmentation of numbered steps, Unicode bold math tokenization in `_select_evidence_for_topic()`, and missing generic procedural patterns (e.g., numbered multi-step procedures) in `_L3_PROCEDURAL_STRUCT_RE` — **not** by a lack of L3 material in the source.
