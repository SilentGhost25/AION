# Phase 16A — BAD601 Source Feasibility & L3 Evidence Investigation

**Date:** 2026-12-05  
**Course:** `BAD601` — Deep Learning and Reinforcement Learning (`AI&ML`)  
**Source PDF:** `workspace/uploads/f1593134-455/original.pdf` (`82` pages, `212` `TextBlock`s, `22` figures, `0` tables; SHA-256 prefix `5be5862a18b72b6a`)  
**Phase 16 Run Trace:** `workspace/runs/paper_0499e5e72640.json`  
**Mode:** Strictly **READ-ONLY** diagnostic investigation (no code changes, no keyword additions, no Bloom downgrade, no CO remapping, no generation run).

---

## 1. Executive Summary & Per-Module Verdicts

| Module | Page Span | Failed Slot | CO / Bloom | Extracted Blocks / Figs / Tables | Verdict |
|---|---|---|---|---|---|
| **Module 2** | `pp. 17–33` | `module_2_Q4` | `CO2 / L3` | `44` `TextBlock`s (`tb_48`–`tb_91`), `4` figures (`fig_6`–`fig_9`), `0` tables | **`EXTRACTION_OR_CLASSIFICATION_FAILURE`** |
| **Module 3** | `pp. 34–49` | `module_3_Q5` | `CO3 / L3` | `34` `TextBlock`s (`tb_92`–`tb_125`), `6` figures (`fig_10`–`fig_15`), `0` tables | **`INSUFFICIENT_L3_EVIDENCE`** |

- **Module 2** contains genuine procedural, algorithmic, and quantitative application material (a 5-step K-folds cross-validation procedure, the `TotalError = Bias² + Variance + IrreducibleError` equation, a KNN `K = 3` complexity example, and a numerical Bias prediction example on `p. 20`), but it was rejected due to PDF block fragmentation, Unicode mathematical bold tokenization, un-OCR'd slide equation images, and lexical gaps in `_L3_PROCEDURAL_STRUCT_RE`.
- **Module 3** (`pp. 34–49`) is an introductory conceptual slide deck (`Shallow Learning`, `Deep Learning`, `Why to Use Deep Learning?`) with **zero equations, zero worked examples, zero algorithms, and zero step-by-step procedures**. Under `CO_BLOOM_BANDS["CO3"] = ("L3", "L4")`, `module_3_Q5` requires `L3` even though pages `34–49` contain purely conceptual/comparative (`L1`/`L2`/`L4`) material.

---

## 2. Complete Source Inspection — BAD601 Module 2 (`pp. 17–33`)

### 2.1 Inventory & Raw PDF vs. Extracted `TextBlock` Coverage
- **Extracted:** `44` `TextBlock`s (`tb_48` through `tb_91`), `4` figures (`fig_6` p. 17, `fig_7` p. 18, `fig_8` p. 19, `fig_9` p. 26), `0` tables.
- **Raw `fitz` vs. `TextBlock`s:** Character counts align closely across all pages (e.g., `p. 17`: `890` raw vs `887` blk; `p. 18`: `768` vs `758`; `p. 20`: `842` vs `838`), confirming text was not dropped. However, **embedded slide images** exist on `p. 17` (`1`), `p. 18` (`1`), `p. 19` (`1`), `p. 20` (`2`), `p. 25` (`1`), and `p. 26` (`1`).

### 2.2 Evidence Supporting L3 Application in Module 2
1. **5-Step K-Folds Cross-Validation Procedure (`pp. 28–30`, `tb_81`–`tb_87`):**
   - `tb_81` (`p. 28`): `"K folds cross-validation"`
   - `tb_82` (`p. 28`): `"• K folds cross-validation is a much better estimator of our model's performance, even more so than our train-test split. • Here's how it works: 1. We will take a finite number of equal slices of our data (usually 3, 5, or"`
   - `tb_83` (`p. 28`): `"10). Assume that this number is called k. 2. For each \"fold\" of the cross-validation, we will treat k-1 of the sections"`
   - `tb_84` (`p. 28`): `"as the training set, and the remaining section as our test set. 3. For the remaining folds, a different arrangement of k-1 sections is"`
   - `tb_85` (`p. 28`): `"considered for our training set and a different section is our training set. 4. We compute a set metric for each fold of the cross-validation. 5. We average our scores at the end."`
   - `tb_86` (`p. 29`): `"A 10-fold CV is 10x more expensive computationally than a single train/test split. • This method can be used for parameter tuning and model selection."`
   - `tb_87` (`p. 30`): `"... sklearn comes with an easier-to-use cross-validation module, called cross_val_score, which automatically splits up our dataset for us, runs the model on each fold, and gives us a neat and tidy output of results:"`
2. **Quantitative Total Error Equation (`p. 18`, `tb_59`):**
   - `tb_59` (`p. 18`): `"𝐓𝐨𝐭𝐚𝐥𝐄𝐫𝐫𝐨𝐫= 𝐁𝐢𝐚𝐬𝟐+ 𝐕𝐚𝐫𝐢𝐚𝐧𝐜𝐞+ 𝐈𝐫𝐫𝐞𝐝𝐮𝐜𝐢𝐛𝐥𝐞𝐄𝐫𝐫𝐨𝐫"` (uses Unicode Mathematical Bold characters).
3. **KNN Complexity Application (`p. 27`, `tb_80`):**
   - `tb_80` (`p. 27`): `"We will be using the K-Nearest Neighbors (KNN) algorithm ... KNN has a complexity input, K, which represents how many similar data points to compare to. If K = 3, then, for a given input, we look to the nearest three data points and use them for our prediction."`
4. **Numerical Bias Example (`p. 20`, `tb_63`–`tb_64` + `2` embedded images):**
   - `tb_63` (`p. 20`): `"For example, consider that our model, represented as F(x), predicts the value of 29 as follows:"`
   - `tb_64` (`p. 20`): `"• Here, the value of 29 should have been predicted at 79, then:"`
   - The actual numerical calculation is inside the `2` embedded images on `p. 20` and is not extracted into `TextBlock`s.

### 2.3 Extraction & Fragmentation Issues in Module 2
- **Block splitting across steps:** PyMuPDF split the 5-step K-fold procedure (`p. 28`) across `tb_82`, `tb_83`, `tb_84`, and `tb_85` mid-sentence (`"...(usually 3, 5, or"` -> `"10). Assume..."`).
- **Unicode bold math invisibility:** `_select_evidence_for_topic` tokenizes via `re.findall(r"[a-z0-9]+", item[1].lower())`. Because `tb_59` uses Unicode bold glyphs (`𝐁𝐢𝐚𝐬𝟐`, `𝐕𝐚𝐫𝐢𝐚𝐧𝐜𝐞`), it has **zero** ASCII token overlap with `"Bias Variance Tradeoff"` and is never ranked in the top 3 evidence blocks.
- **Topic extraction noise:** `tb_64` (`"Here, the value of 29 should have been predicted at 79, then"`) passed `is_valid_topic()` as a standalone short line (`<= 85` chars) even though it is a mid-example lead-in referencing an unextracted image.

---

## 3. Complete Source Inspection — BAD601 Module 3 (`pp. 34–49`)

### 3.1 Inventory & Raw PDF vs. Extracted `TextBlock` Coverage
- **Extracted:** `34` `TextBlock`s (`tb_92` through `tb_125`), `6` figures (`fig_10` p. 38, `fig_11` p. 38, `fig_12` p. 40, `fig_13` p. 42, `fig_14` p. 45, `fig_15` p. 46), `0` tables.
- **Raw `fitz` vs. `TextBlock`s:** All page text is extracted faithfully (`p. 38`: `322` raw vs `321` blk; `p. 40`: `190` vs `189`; `p. 42`: `392` vs `390`; `p. 45`: `127` vs `126`; `p. 46`: `338` vs `337`). Embedded images are conceptual diagrams (`Figure 1.1` ML vs DL, `Figure 1.2` AI/ML/DL Venn, `Figure 1.3` character recognition diagram, `Figure 1.4` digit abstraction layers).

### 3.2 Content Breakdown of Module 3 (`tb_92`–`tb_125`)
- `pp. 34–35` (`tb_92`–`tb_95`): **Shallow Learning vs. Deep Learning** — definitions (1–2 hidden layers vs. multiple hidden layers, automatic feature learning).
- `pp. 36–41` (`tb_96`–`tb_107`): **Deep Learning contd..** — hierarchical representation learning (edges -> corners -> contours -> object parts), contrast with handcrafted features, `Figure 1.1`.
- `pp. 42–44` (`tb_108`–`tb_115`): **Deep Learning contd..** — `Figure 1.2` (AI vs. ML vs. DL), historical note (1980s -> modern compute and automatic feature extraction).
- `pp. 45–47` (`tb_116`–`tb_121`): **Deep Learning contd..** — `Figure 1.3` (character recognition example), `Figure 1.4` (digit image transformations across hidden layers).
- `pp. 48–49` (`tb_122`–`tb_125`): **Why to Use Deep Learning?** — motivation for automatic feature learning over domain-expert hand-coding; applications in vision, translation, speech, medicine, finance.

### 3.3 L3 Evidence Assessment for Module 3
- **Equations / Formulas:** None (`0`).
- **Worked Numerical Examples:** None (`0`).
- **Algorithms / Pseudocode / Training Procedures:** None (`0`). (Optimization and gradient descent begin in Module 4, `pp. 50–66`.)
- **Conclusion:** Extraction did **not** omit or corrupt L3 material in Module 3; the source pages `34–49` genuinely contain only introductory conceptual and comparative material.

---

## 4. Classifier Decision Trace (`PlanningAgent.run` & `_supports_l3_application`)

### 4.1 `BAD601` `module_2_Q4` (`CO2`, `L3`)
- **Candidate Topics Extracted (`4` total, `39` `ev_texts`):**
  1. `High Variance in the Model` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`, `year=[]`, `hist=[]`)
  2. `Bias Variance Tradeoff` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`, `year=[]`, `hist=[]`)
  3. `Here, the value of 29 should have been predicted at 79, then` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`, `year=[]`, `hist=[]`)
  4. `K folds cross-validation` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`, `year=[]`, `hist=[]`)
- **Fallback Selection (Lines 303–310 of `planning_agent.py`):**
  - Because no candidate passed `_supports_l3_application`, `slot_l3_insufficient = True` for both `(a)` and `(b)`, appending `module_2_Q4(a)` and `module_2_Q4(b)` to `insufficient_l3_evidence_slots`.
  - Fallback selected unused topics in order:
    - `(a)`: `Here, the value of 29 should have been predicted at 79, then` (`tb_64` p. 20, `tb_49` p. 17, `tb_63` p. 20)
    - `(b)`: `K folds cross-validation` (`tb_82` p. 28, `tb_2` p. 2, `tb_74` p. 24)
- **Plan Flags:** `planning_insufficient = True`, `planning_failure_detail = "Module 2 lacks sufficient L3 procedural or quantitative evidence for module_2_Q4."`
- **Exact Rejection Cause:** `_select_evidence_for_topic` ranked `tb_82` (which stops at `"1. We will take..."`) alongside `tb_2` and `tb_74`, missing `tb_83`–`tb_86`; meanwhile `_L3_PROCEDURAL_STRUCT_RE` does not match numbered steps (`1. ...`), `"Here's how it works"`, or `cross-validation` / `k-fold` / `knn`. Separately, `tb_59` (`TotalError = Bias² + ...`) was missed due to Unicode bold characters, and `tb_80` (`K = 3`) was not ranked in the top 3 for `Bias Variance Tradeoff`.

### 4.2 `BAD601` `module_3_Q5` (`CO3`, `L3`)
- **Candidate Topics Extracted (`6` total, `18` `ev_texts`):**
  1. `Shallow Learning` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`)
  2. `Deep Learning` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`)
  3. `Deep Learning contd` -> `_supports_l3_application = False` (`quant=[]`, `proc=[]`)
  4. `Shallow Learning involves architectures with one or two hidden layers\n• Shallo` -> `_supports_l3_application = False`
  5. `Deep learning refers to the architectures which contain multiple \nhidden layer` -> `_supports_l3_application = False`
  6. `goal is to transform the raw input into a form (called a \nrepresentation)` -> `_supports_l3_application = False`
- **Fallback Selection:**
  - `slot_l3_insufficient = True` for `(a)` and `(b)`, appending `module_3_Q5(a)` and `module_3_Q5(b)` to `insufficient_l3_evidence_slots`.
  - `(a)`: `Shallow Learning` (`tb_93` p. 34, `tb_95` p. 35, `tb_97` p. 36; visual `fig_10` p. 38)
  - `(b)`: `Deep Learning` (`tb_93` p. 34, `tb_95` p. 35, `tb_101` p. 38)
- **Plan Flags:** `planning_insufficient = True`, `planning_failure_detail = "Module 3 lacks sufficient L3 procedural or quantitative evidence for module_3_Q5."`
- **Exact Rejection Cause:** All 34 `TextBlock`s in `pp. 34–49` are purely conceptual/descriptive; zero blocks match `_L3_QUANTITATIVE_STRUCT_RE` or `_L3_PROCEDURAL_STRUCT_RE`.

---

## 5. Independent Verdicts

1. **`BAD601` Module 2 (`module_2_Q4`, `CO2`, `L3`):** **`EXTRACTION_OR_CLASSIFICATION_FAILURE`** — Genuine L3 procedural and quantitative evidence exists (`tb_81`–`tb_87` K-fold cross-validation 5-step procedure, `tb_59` Total Error equation, `tb_80` KNN `K = 3` example), but block fragmentation, Unicode bold math tokenization, and `_L3_PROCEDURAL_STRUCT_RE` gaps caused a false-negative rejection.
2. **`BAD601` Module 3 (`module_3_Q5`, `CO3`, `L3`):** **`INSUFFICIENT_L3_EVIDENCE`** — Pages `34–49` contain purely conceptual introductory material on Shallow vs. Deep Learning with no formulas, algorithms, or worked procedures. Rejection by `_supports_l3_application` is accurate for the segmented module content; the underlying tension is between the conceptual source segment and the fixed `CO3 -> L3` blueprint assignment.
