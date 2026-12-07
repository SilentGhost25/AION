# VTU Question Difficulty Calibration Model (Phase 2)

**Date:** 2026-12-04  
**Repository:** `c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP`  
**Status:** Design Specification Only (Phase 2 — No Code Changes)

---

## 1. Core Principle: Bloom Level vs. Difficulty

The calibration model strictly separates two orthogonal properties:
- **Bloom Level (`L1`–`L6`):** The **intellectual operation** the student must perform (`Remember`, `Understand`, `Apply`, `Analyze`, `Evaluate`, `Create`).
- **Difficulty (`D1`–`D5`):** How **challenging** that operation is given the prescribed VTU syllabus, allocated marks, subpart structure, expected undergraduate background, and examination time.

A high Bloom level (`L4`–`L6`) does **not** imply high difficulty (`D4`/`D5`), and a difficult question (`D4`/`D5`) must **never** be simplified by downgrading its contracted Bloom level.

---

## 2. Provisional `D1`–`D5` Calibration Scale

| Difficulty | Label | Operational Definition | Typical VTU Examination Suitability |
| --- | --- | --- | --- |
| **D1** | Fundamental | Direct recall, single-step identification, or trivial definition/formula lookup. | Appropriate for `2M`–`4M` `L1` subparts; under-scoped if allocated `6M`–`10M`. |
| **D2** | Standard | Typical undergraduate VTU question: clear concept explanation, familiar 1–2 step numerical substitution, or standard comparison within syllabus. | Target band for most `4M`–`6M` `L1`–`L3` and standard `L4` IAT/SEE subparts. |
| **D3** | Moderately Challenging | Meaningful multi-step reasoning, multi-variable calculation, structured comparison, or constrained design grounded in syllabus examples. | Target band for `6M`–`8M` `L3`–`L5` and well-scoped `L6` subparts. |
| **D4** | Highly Challenging | Substantial reasoning, multiple interconnected syllabus concepts, or extended derivation/design. | Acceptable **only** for high-mark slots (`8M`–`10M` or `20M` SEE) when explicitly supported by `evidence_texts`; flagged for review on `4M`–`6M` slots. |
| **D5** | Excessive | Disproportionate workload for marks, out-of-syllabus assumptions/theorems, nested multi-stage computations, or graduate-level theoretical guarantees. | **Never acceptable** as-is (`NORMALIZATION_REQUIRED` or `REJECTED` if normalization cannot preserve Bloom/contract). |

> **Provisional Status Note:** These `D1`–`D5` categories are provisional engineering definitions. They are not official VTU regulatory tiers and must be validated against historical VTU question papers and faculty review (Section 8).

---

## 3. Seven Evaluation Dimensions

Every `GeneratedQuestion` and each `SubPart` is evaluated across seven dimensions:

| # | Dimension | Evaluation Criteria | Required Evidence | Classifications / Scores | Evaluation Mode | Hard Rejection Conditions |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Bloom Semantic Alignment** | Does the actual requested cognitive operation (not just the opening verb) match `sp.bloom`? | `sp.text`, `sp.solution`, `sp.marking_scheme`, `sp_plan.bloom` | `ALIGNED`, `DRIFT_DOWN` (e.g. `L4`→`L2`), `DRIFT_UP` | Deterministic (`validator.py`) + Semantic LLM check | Any `DRIFT_DOWN` or `BLOOM_MISMATCH` fails (`REJECTED`). |
| 2 | **Cognitive Complexity** | Number of distinct reasoning hops, nested dependencies, or analytical dimensions required. | `sp.text`, `sp.solution` | `LOW` (1 hop), `MODERATE` (2–3 hops), `HIGH` (4+ hops / nested) | Semantic (with deterministic step-count cues from `marking_scheme`) | `HIGH` nested reasoning in `<=4M` subpart (`D5`). |
| 3 | **Technical Depth** | Whether specialized theorems, proofs, or mathematical machinery exceed undergraduate VTU level. | `sp.text`, `sp.solution`, `sp_plan.evidence_texts` | `UNDERGRAD_CORE`, `UNDERGRAD_ADVANCED`, `GRADUATE_EXCESSIVE` | Semantic against `evidence_texts` | `GRADUATE_EXCESSIVE` / ungrounded advanced theory (`D5`). |
| 4 | **Syllabus Relevance & Depth** | Are all required concepts, formulas, and assumptions grounded in the module's `evidence_texts` and `topic`? | `sp.text`, `sp_plan.topic`, `sp_plan.evidence_texts`, `module_idx`, `co` | `GROUNDED`, `PARTIAL_EXTRAPOLATION`, `OUT_OF_SYLLABUS` | Deterministic token overlap + Semantic check | `OUT_OF_SYLLABUS` assumptions (e.g. z-tables/statistical power in AI history module) → `D5` / `REJECTED`. |
| 5 | **Expected Solving Time** | Estimated time for an average prepared VTU undergraduate to read, compute/reason, and write the complete `solution`. | `sp.marks`, `sp.solution`, `exam_type` (`IAT1`/`SEE`) | `UNDER_BUDGET`, `PROPORTIONATE`, `OVER_BUDGET` | Semantic estimate anchored to VTU exam pace | Estimated time > `1.5×` mark-proportional budget (`D5`). |
| 6 | **Question Clarity** | Unambiguous scope, explicit givens/constraints, no hidden assumptions or missing parameters. | `sp.text`, `sp.image_path` | `CLEAR`, `AMBIGUOUS_SCOPE`, `MISSING_GIVENS` | Deterministic (`check_vtu_question_hygiene`) + Semantic | Missing numerical givens for `L3` calculation or unattached visual reference. |
| 7 | **Marks-to-Workload Proportionality** | Does the number of required steps/layers/derivations match `sp.marks` and `marking_scheme`? | `sp.marks`, `sp.marking_scheme`, `sp.solution` | `PROPORTIONATE`, `UNDER_WEIGHTED`, `OVER_WEIGHTED` | Deterministic (`marking_scheme` items) + Semantic | `>=4` independent sub-calculations packed into `4M`, or `1`-sentence recall in `6M` (`D1` mismatch). |

---

## 4. Mark-Sensitive & Blueprint Calibration (`IAT` vs `SEE`)

Using `backend/assessment/blueprints/vtu_2022_nep.json`:
- **IAT1 / IAT2:** `50` marks in `90 Minutes` (`1.8 min/mark` nominal pace, including reading & choice selection; ~`1.5 min/mark` active writing time → **~6 min for `4M`**, **~9 min for `6M`**, **~15 min for `10M`**).
  - Permitted partitions: `(6, 4)`, `(4, 6)`, `(5, 5)`, `(7, 3)`, `(3, 7)`, `(10,)`.
- **SEE:** `100` marks in `3 Hours` (`180 Minutes`, `1.8 min/mark` nominal → **~9–11 min for `6M`**, **~12–14 min for `8M`**, **~15–18 min for `10M`**, **~30–36 min for `20M`**).
  - Permitted partitions: `(8, 6, 6)`, `(6, 8, 6)`, `(6, 6, 8)`, `(10, 10)`, `(7, 7, 6)`, `(20,)`.

| Marks Allocation | Appropriate Difficulty Band | Acceptable Scope | Excessive (`D5`) Indicators |
| --- | --- | --- | --- |
| **3M–4M** (`IAT` subpart) | `D1`–`D2` (`D3` only for concise `L4`/`L5` with clear criteria) | 1 focused definition/explanation, 1–2 step formula substitution, or concise 2-entity comparison. | Multi-layer CNN parameter counts across 4+ layers; full 16-row truth/agent tables; multi-page proofs. |
| **5M–7M** (`IAT`/`SEE` subpart) | `D2`–`D3` | Detailed explanation with example, 2–3 step numerical problem, structured `L4` comparison, or criteria-based `L5` evaluation. | Multiple independent derivations; ungrounded statistical/graduate proofs; 15+ minute manual enumeration. |
| **8M–10M** (`SEE` subpart / full `IAT` Q) | `D2`–`D4` | Multi-step engineering problem, end-to-end `L6` architecture design with constraints, or deep `L4`/`L5` analysis. | Research-level open-ended novelty or out-of-syllabus mathematical guarantees. |
| **20M** (unsplit `SEE` Q) | `D3`–`D4` | Comprehensive system design + analytical justification grounded in module evidence. | Scope requiring > 35 minutes or multiple unrelated module topics. |

*(No rigid word-count threshold is used as a primary difficulty proxy; short prompts like "Prove X theorem" can be `D5`, while clear scenario prompts with explicit givens can be `D2`.)*

---

## 5. Bloom Contract Preservation Rules (`L1`–`L6`)

Normalization **must preserve**: `marks`, `module_idx`, `co`, `topic`, `evidence_texts` grounding, `visual_required` / `image_path`, and the **contracted Bloom cognitive operation**:

| Level | Required Cognitive Operation That Must Survive | Forbidden Simplification Transformations (Auto-Rejected) |
| --- | --- | --- |
| **L1 (Remember)** | Recall/identify/list/state facts or definitions from syllabus. | Turning into unrelated trivia or dropping required syllabus terms. |
| **L2 (Understand)** | Explain/describe/illustrate mechanisms or relationships in own words. | Reducing to a 1-line `L1` definition (`L2 → L1`). |
| **L3 (Apply)** | Execute a procedure, formula, or algorithm on concrete inputs/parameters. | Replacing numerical/procedural execution with `L1` "Define" or `L2` "Explain" (`L3 → L1/L2`). |
| **L4 (Analyze)** | Examine structural relationships, compare mechanisms, or analyze trade-offs/causes. | Replacing analysis/comparison with `L2` "Explain X" (`L4 → L2`) or `L1` listing. |
| **L5 (Evaluate)** | Judge/evaluate/justify suitability or effectiveness against explicit criteria/constraints. | Replacing criteria-based judgment with `L2` description (`L5 → L2`) or `L4` without criteria. |
| **L6 (Create)** | Design/formulate/propose a system, architecture, model, or scheme meeting explicit constraints. | Replacing design with `L3` "Apply a supplied procedure" (`L6 → L3`) or `L2` explanation. |

---

## 6. Normalization Decision Policy

Every evaluated question receives one of five deterministic outcomes:

1. **`ACCEPT_UNCHANGED`**: `D1`–`D3` (or `D4` when `marks >= 8` and fully syllabus-grounded), Bloom semantically aligned, proportionate workload.
2. **`NORMALIZATION_REQUIRED`**: `D4` on `<= 6M` with excessive steps OR `D5` due to over-scoped parameters, excessive enumeration, nested sub-tasks, or out-of-syllabus assumptions that can be scoped down while preserving Bloom + learning outcome.
3. **`NORMALIZED`**: Bounded rewrite (`max_norm_attempts = 2`) succeeds AND passes all preservation checks (`marks`, `bloom`, `module`, `co`, `topic`, `visual_required`, `is_exact_slot_compliant`, `validate_singular_directive`, `evaluate_cognitive_demand`, `check_vtu_question_hygiene`, semantic Bloom verification). Original question + diff/reasons retained in telemetry.
4. **`REJECTED`**: Rewrite attempts alter Bloom level (e.g. `L4 → L2`), alter marks/topic/visual contract, fail `check_vtu_question_hygiene`, or introduce technical errors/syllabus drift. Original candidate is retained and slot is marked unresolved/blocked for `CheckingAgent`.
5. **`UNRESOLVED`**: Missing `evidence_texts` or ambiguous syllabus scope prevents reliable difficulty/grounding verification.

---

## 7. Calibration Table & Real Course Evidence (`BEC714A`, `BAD402`, `BAD601`)

### A. Reference Calibration Matrix (Distinguishing Cases)

| Example Pattern | Contracted Bloom | Marks | Assessed Difficulty | Decision |
| --- | --- | --- | --- | --- |
| Standard explanation of a concept | `L2` | `6` | `D2` | `ACCEPT_UNCHANGED` |
| Multi-step familiar numerical | `L3` | `6` | `D2`–`D3` | `ACCEPT_UNCHANGED` (if proportionate to `~9 min`) |
| Analyze a standard architecture | `L4` | `6` | `D2`–`D3` | `ACCEPT_UNCHANGED` (if syllabus-grounded) |
| Evaluate two methods against stated criteria | `L5` | `6` | `D3` | `ACCEPT_UNCHANGED` (if scope is reasonable) |
| Derive advanced theoretical guarantees outside syllabus depth | `L4`/`L5` | `6` | `D5` | `NORMALIZATION_REQUIRED` → `NORMALIZED` or `REJECTED` |
| Design an architecture under realistic constraints | `L6` | `10` | `D3`–`D4` | `ACCEPT_UNCHANGED` (if proportionate) |

### B. Real Examples from Existing Generated Papers (`workspace/`)

1. **`BEC714A` — `Pooled`/`milestone2_e2e/BEC714A.pdf` `Q4(b)` (`4M`, `L3`, Theoretical/Numerical):**
   - *Text:* "Calculate the semi-major axis of an elliptical orbit given that the satellite’s velocity at perigee is 9.8 km/s and its perigee distance from the centre of the Earth is 7 000 km. Use μ = 398 600 km³/s²."
   - *Assessment:* Bloom=`L3` (verified `L3`), Difficulty=**`D2`** (direct 2-step vis-viva substitution, well within 6 min). → **`ACCEPT_UNCHANGED`**.
2. **`BEC714A` — `Q6(b)` (`4M`, `L4`, Analysis):**
   - *Text:* "Analyse the relationship between orbital altitude and orbital period for circular Earth orbits by comparing a satellite at 705 km altitude with a geostationary satellite at 35 786 km altitude."
   - *Assessment:* Bloom=`L4` (verified `L4`), Difficulty=**`D3`** (meaningful syllabus-grounded comparison via Kepler's third law). → **`ACCEPT_UNCHANGED`**.
3. **`BAD601` — `Pooled_BAD601.pdf` `Q1(a)` (`6M`, `L1`, Visual):**
   - *Text:* "With reference to the given diagram, state the defining characteristic of supervised learning."
   - *Assessment:* Bloom=`L1` (verified `L1`), Difficulty=**`D1`** (visual grounded, clear). → **`ACCEPT_UNCHANGED`** (note: `6M` is generous for a 1-sentence characteristic; acceptable in `L1` slot).
4. **`BAD601` — `Pooled_BAD601.pdf` `Q5(b)` (`4M`, `L3`, Numerical):**
   - *Text:* "Compute the total number of trainable parameters in a CNN that processes a 64×64×3 RGB image and consists of: (i) Conv layer with 16 filters of size 3×3, stride 1, same padding; (ii) 2×2 max pool; (iii) Conv layer with 32 filters of size 3×3, stride 1, same padding; (iv) flatten and a fully connected layer with 128 neurons; (v) output softmax layer with 10 classes..."
   - *Assessment:* Bloom=`L3` (verified `L3`), Difficulty=**`D4`/`D5` (Workload/Proportionality Excess)** — 5 sequential spatial-dimension + parameter-count stages for only `4` marks (~6 min). → **`NORMALIZATION_REQUIRED`** (simplify to a 1-Conv + 1-FC + Softmax CNN parameter calculation so `L3 Compute` and topic remain intact at `D2`/`D3`).
5. **`BAD402` — `Pooled_BAD402.pdf` `Q5(a)` (`6M`, `L3`, Visual/Procedural):**
   - *Text:* "With reference to the given diagram, construct the complete agent function table for a vacuum-cleaner agent operating in a two-room environment ... enumerate all possible percept sequences of length two and specify the action for each sequence."
   - *Assessment:* Bloom=`L3` (verified `L3`), Difficulty=**`D4` (Tedious Enumeration)** — 4 percepts × length 2 = 16 rows in 6 marks. → **`NORMALIZATION_REQUIRED`** (scope to length-1 percepts or 4 specified percept sequences while preserving `L3 Construct` + diagram).
6. **`BAD402` — `Pooled_BAD402.pdf` `Q4(a)` (`6M`, `L3`, Statistical):**
   - *Text:* "Determine the minimum number of independent experimental trials required to demonstrate, with 95% confidence, that a new AI algorithm improves performance over a baseline by at least 2%..."
   - *Assessment:* Bloom=`L3`, Difficulty=**`D5` (`OUT_OF_SYLLABUS`)** — `BAD402` Module 2 covers *History of AI & Knowledge-Based Systems*, not statistical hypothesis-testing sample-size formulas (and lacks $z$-table givens). → **`NORMALIZATION_REQUIRED`** (or **`REJECTED`** if Module 2 evidence has no valid `L3` calculation basis).
7. **Hypothetical `D5` Example (Labeled Hypothetical — Not from Current Papers):**
   - *Text:* "Critically evaluate the convergence characteristics of SGD, Adam, and RMSProp under non-convex stochastic objectives and derive their comparative regret bounds." (`6M`, `L5`).
   - *Assessment:* Bloom=`L5`, Difficulty=**`D5` (`GRADUATE_EXCESSIVE` + `OVER_WEIGHTED`)**. Normalized `D3` preserving `L5`: *"Evaluate Adam and SGD for training deep convolutional networks against convergence speed, memory overhead, and sensitivity to learning-rate tuning."*

---

## 8. Calibration Validation Protocol (Pre-Acceptance Gate)

Before trusting `D1`–`D5` classifications in production:
1. **30-Question Benchmark Set:** Sample 10 existing questions per course (`BEC714A`, `BAD402`, `BAD601` — 30 total) spanning `L1`–`L6`, numerical, theoretical, visual, and design items.
2. **Dry-Run Assessment First:** Run the normalizer in **assessment-only mode** (no rewriting) and log `(D1-D5, verified_bloom, issues)` for all 30 questions.
3. **Human & Inter-Rater Review:** Independently label the 30 questions by a human reviewer; measure agreement (target `>= 80%` exact/adjacent agreement on `D1`–`D5` and `100%` on Bloom preservation / `D5` detection).
4. **Borderline & Error Analysis:** Track false positives (appropriate `D2`/`D3` questions flagged as `D5`) and false negatives (`D5` / out-of-syllabus questions accepted unchanged); tune calibration rubric prompts/rules on borderline `D3`/`D4` cases.
5. **Before/After Comparison:** Enable rewriting on flagged items and verify `100%` conservation of `marks`, `module`, `co`, `topic`, `bloom`, and `visual_required`.

---

## 9. Unresolved Assumptions & Missing Information

1. **Official VTU Exam-Pace Benchmark:** Exact VTU faculty rubric for minutes-per-mark by question type (numerical vs. essay vs. diagram) is not encoded in `vtu_2022_nep.json`; `1.5–1.8 min/mark` is inferred from `90 Minutes / 50M` (`IAT1`) and `3 Hours / 100M` (`SEE`).
2. **Official VTU Sample Question Bank:** No ground-truth VTU past-paper corpus is currently stored inside `AION_API_SIDE_APP` for automated empirical calibration.
3. **Granular Syllabus Depth Metadata:** Extracted `artifact.json` text blocks do not carry explicit textbook depth tags (`introductory` vs `optional/advanced`), so syllabus-depth checks rely on token presence and semantic comparison against `evidence_texts`.

---

## 10. Pipeline Integration Recommendation

Insert `QuestionNormalizer` in `AgentOrchestrator.run()` (`backend/agents/orchestrator.py`) strictly between `WritingAgent` and `EvaluationAgent`:
```text
QuestionPlan -> WritingAgent -> QuestionNormalizer -> EvaluationAgent -> RefinementAgent -> CheckingAgent -> ExportGate
```
- **Deterministic pre-screen first** (zero extra LLM calls for `D1`–`D3` questions that pass Bloom/workload cues).
- **Single-batch semantic assessment + bounded rewrite** (`max_attempts=2`) only when `D4`/`D5` or Bloom-drift is detected.
- **Full provenance**: Store `original_text`, `original_difficulty`, `normalized_difficulty`, `verified_bloom`, `issues`, `changes`, and `preserved_contract` per slot in `telemetry` / `NormalizationReport`.
