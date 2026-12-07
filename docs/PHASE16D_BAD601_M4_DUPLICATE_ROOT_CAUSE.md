# Phase 16D — BAD601 M4 Q7 Duplicate Failure & M2 Q4 Grounding Investigation

**Date:** 2026-12-05  
**Scope:** Strictly **READ-ONLY** root-cause investigation of `BAD601` (`paper_48bb9fab0ff1`) `module_4_Q7` (`CO4`, `L4`) `DUPLICATE_QUESTION` failure and independent numerical-grounding verification of `module_2_Q4` (`CO2`, `L3`).  
**Constraints Observed:** Zero production code, prompt, threshold, validator, or test modifications; `QuestionNormalizer()._enable_rewrite == False`; `42/42` human labels `PENDING`; original `AION` untouched at `HEAD` `207e3278`.

---

## 1. Reconstruction of `module_4_Q7` Failure (`paper_48bb9fab0ff1`)

### 1.1 Exact `QuestionPlan` & `SubPartPlan`s
From `workspace/runs/paper_48bb9fab0ff1.json`:
- **Slot:** `module_4_Q7` (`CO4`, `L4`, `marks=10`, `partition=[6, 4]`)
- **Subpart `(a)` (6 marks):** `topic = "Deep Learning Challenges"`
  - `evidence_refs`: `tb_127` (`p. 50`), `tb_129` (`p. 51`), `tb_132` (`p. 52`) — **all from `"Why to Use Deep Learning?"`**, not the `"Deep Learning Challenges"` slides (`pp. 57–61`).
- **Subpart `(b)` (4 marks):** `topic = "Deep Learning Challenges contd…"`
  - `evidence_refs`: **identical** to `(a)` — `tb_127` (`p. 50`), `tb_129` (`p. 51`), `tb_132` (`p. 52`).

### 1.2 Exact Function, Condition, and Matched Question
- **Function:** `WritingAgent._generate_subpart()` (`backend/agents/writing_agent.py`, lines 250–259) calling `is_semantic_duplicate()` (`backend/agents/dedup.py`, lines 37–59).
- **Two-Stage Check:**
  1. Sibling check (`module_4_Q7(a)`): `is_semantic_duplicate(q_text, sibling_texts, threshold=0.58)`
  2. Cross-paper check (`paper_texts`): `is_semantic_duplicate(q_text, paper_texts, threshold=0.73)`
- **Condition Triggered in `is_semantic_duplicate()`:**
  `sim >= 0.80` **or** `(sim >= 0.73 and cand_verb == prev_verb)` where `sim = jaccard_similarity(candidate, prev)` over `_content_tokens()` (lowercased `[a-z0-9]+`, length > 2, excluding `_STOP_WORDS`).
- **Confirmed Match Target:** `module_4_Q7(b)` matched **`module_3_Q6(a)`** in `paper_texts` (NOT sibling `module_4_Q7(a)`):
  - `failure_detail`: `"Subpart (b) failed after 3 attempts: Too similar to existing question: 'Analyse the effect of increasing network depth on feature abstraction in deep learning architectures by comparing shallo'. Ask a genuinely distinct aspect or task on 'Deep Learning Challenges contd…'."`
  - Exact `module_3_Q6(a)` text (`paper_48bb9fab0ff1.json`):
    `"Analyse the effect of increasing network depth on feature abstraction in deep learning architectures by comparing shallow networks with deep networks."`
    - `_leading_verb`: `"analyse"`
    - `_content_tokens` (`12` unique tokens): `{"effect", "increasing", "network", "depth", "feature", "abstraction", "deep", "learning", "architectures", "comparing", "shallow", "networks"}`.
- **Observability Note (Confirmed Fact):** `WritingAgent` does **not** persist rejected candidate texts from failed attempts in `workspace/runs/paper_48bb9fab0ff1.json`; only `last_code` (`DUPLICATE_QUESTION`) and `last_err` (with the 120-char matched `paper_texts` prefix) are recorded. Thus, the exact wording of the 3 failed `module_4_Q7(b)` candidates cannot be quoted from the trace, though the matched target (`module_3_Q6(a)`), threshold (`0.73` with verb match or `0.80` unconditional), and topic/evidence inputs are confirmed.

---

## 2. Module 4 Source Grounding Check (`pp. 50–66`)

Inspection of all `TextBlock`s in `BAD601` Module 4 (`tb_126`–`tb_160`, `pp. 50–66`) confirms that **Module 4 genuinely supports two (and more) distinct L4 questions**:
- `tb_141`–`tb_150` (`pp. 57–61`, **`Deep Learning Challenges`**): Data Requirement, Computational Cost, Overfitting (regularization/dropout/early stopping), Vanishing & Exploding Gradients (ReLU/BatchNorm/ResNet), Hyperparameter Tuning, Interpretability/Black Box & Bias/Fairness, Scalability & Deployment (compression/quantization/pruning), and Multi-task Transfer limitations.
- `tb_151`–`tb_160` (`pp. 62–66`, **`Optimization for training deep models` / `How Learning Differs from Pure Optimization`**): Indirect vs. Direct Optimization, Empirical vs. Expected Risk, Surrogate Objectives, Stochastic Mini-batch vs. Deterministic Optimization, Early Stopping vs. Full Convergence.

---

## 3. Root-Cause Classification (`module_4_Q7`)

**Primary Root Cause:** **Topic/evidence-selection problem** (compounded by a **retry-loop limitation**), **NOT** a `dedup.py` threshold false positive and **NOT** a source-insufficiency problem.

1. **Duplicate/Continuation Topic Selection:** `PlanningAgent` assigned `"Deep Learning Challenges"` to `(a)` and `"Deep Learning Challenges contd…"` to `(b)` instead of pairing `(b)` with a distinct Module 4 topic (e.g., `"How Learning differs from pure optimization"` or `"Optimization for training deep models"`).
2. **Evidence Misalignment in `_select_evidence_items_for_topic()`:** Because `"Deep Learning Challenges"` and `"Deep Learning Challenges contd…"` share tokens `{"deep", "learning", "challenges"}` and the challenge-detail blocks (`tb_142`–`tb_150`, `pp. 57–61`) discuss specific challenges without repeating the word `"challenges"`, token-overlap scoring selected `tb_127`, `tb_129`, and `tb_132` (`pp. 50–52`, `"Why to Use Deep Learning?"`) for **both** `(a)` and `(b)`.
3. **Cross-Module Semantic Overlap:** `tb_127`/`tb_129`/`tb_132` discuss general deep learning performance and nonlinear function representation—the same conceptual territory as Module 3 (`tb_93`/`tb_95`/`tb_101`)—causing `WritingAgent`'s 3 attempts on `(b)` to collide with `module_3_Q6(a)` at `threshold=0.73`.

**Is a minimal fix justified?** Yes (in a future phase, **not** Phase 16D):
- Strip/deduplicate `"contd"` / `"contd…"` continuation headings in `clean_topic()` / `_extract_module_topics_and_evidence_items()` so `"Deep Learning Challenges"` and `"Deep Learning Challenges contd…"` are not treated as two distinct topics.
- Optionally prefer adjacent body blocks immediately following a matched heading block so `"Deep Learning Challenges"` (`tb_141`, `p. 57`) retrieves `tb_142`–`tb_145` (`pp. 57–59`) rather than `tb_127`–`tb_132` (`pp. 50–52`).
- **Required regression tests before any future fix:** (1) `"Topic"` vs `"Topic contd…"` deduplicated in `PlanningAgent`; (2) `BAD601` Module 4 `Q7(a)/(b)` receive distinct topics and `pp. 57–66` evidence blocks; (3) `dedup.py` thresholds (`0.58` sibling / `0.73` cross-paper) remain unchanged.

---

## 4. Separate Grounding Verification: `BAD601` `module_2_Q4` (`paper_48bb9fab0ff1`)

**Generated `module_2_Q4` Subparts:**
- **`(a)` (6 marks):** Computes per-fold accuracy for 5 confusion matrices (`Fold 1: TP=14, TN=4, FP=2, FN=0` ... `Fold 5: TP=15, TN=3, FP=1, FN=1`) -> `0.90, 0.85, 0.95, 0.90, 0.90` -> average `0.90`.
- **`(b)` (4 marks):** Computes average validation accuracy across 5 folds (`78.2%, 81.5%, 79.0%, 80.3%, 77.6%`) -> `79.32%`.

**Source Verification Against `BAD601` Module 2 (`pp. 17–33`):**
- **Procedure Grounding (CONFIRMED):** `tb_82`–`tb_85` (`p. 28`) explicitly teach the 5-step K-fold cross-validation workflow: partition into $k$ equal slices, use $k-1$ for training and $1$ for testing, compute a set metric for each fold, and average scores at the end.
- **Numerical Dataset Grounding (FLAGGED — SYNTHETIC EXERCISE PARAMETERS):** Neither the confusion-matrix counts (`14, 4, 2, 0`, `confusion`, `FP`, `0.90`) nor the five fold accuracies (`78.2, 81.5, 79.0, 80.3, 77.6`, `79.32`) appear anywhere in `BAD601` Module 2 (`pp. 17–33`). Those concrete numbers were **constructed by `WritingAgent`** as synthetic exercise inputs to instantiate an L3 calculation on the source-grounded K-fold procedure. (Also note: `tb_82`–`tb_85` mentions computing a "set metric" per fold rather than specifically introducing confusion-matrix `TP/TN/FP/FN` formulas, so `(b)` is more strictly grounded in `tb_82`–`tb_85` alone than `(a)`.)
