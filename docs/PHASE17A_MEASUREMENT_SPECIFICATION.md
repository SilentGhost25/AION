# Phase 17A — Generation Quality, Repeatability & Failure Attribution Measurement Specification

**Date:** 2026-12-05  
**Status:** Specification Only (Measurement-Only Phase; No Production Code Changes)  
**Acceptance Baseline:** Phase 16F (`131` passing `pytest` tests; `BEC714A` `paper_df2b532ad935` `10/10`; `BAD601` `paper_b6265effd6ab` `9/10`, `M3 Q5` source-blocked; `BAD402` `paper_2f2189ff8729` `9/10`, `M2 Q4` source-blocked).

---

## 1. Phase 17 Boundaries & Invariants

| Area | Policy |
|---|---|
| Production code (`backend/`) | Strictly **read-only** |
| Prompts, validators, & deduplication thresholds | **No modifications** |
| `QuestionNormalizer()._enable_rewrite` | Disabled (`False`, shadow-only) |
| Human calibration labels (`docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv`) | Remain `42/42` `PENDING` |
| Benchmark & audit outputs | Isolated artifacts in `docs/` and `scratch/` |
| Original `AION` repository | Strictly **read-only** at `HEAD` `207e3278` (clean) |
| Automatic quality improvements | Deferred until Phase 17F evidence is complete |

**Core Separation Rule:** Automated evaluator verdicts (`EvaluationAgent`), deterministic/evidence-based source-grounding assessments, and independent human judgments MUST be recorded as separate columns/metrics. Evaluator acceptance (`PASS`) MUST NEVER be treated as proof of factual correctness or source grounding.

---

## 2. Measurement Dimensions, Rubrics & Denominators

### 2.1 Generation Quality (Subpart-Level)
Evaluated per generated subpart $s \in S_{\text{gen}}$ (denominator: `generated_subparts`, separately from `planned_subparts` which includes source-blocked slots):

1. **Source Grounding (`G_score` $\in \{0, 1, 2\}$):**
   - `2` (**Fully Grounded**): Concept, scope, and any cited relationships/equations are directly supported by the subpart's `evidence_refs` (`constituent_block_ids`, `pages`); any exercise numbers in L3 calculations are explicitly framed as hypothetical/supplied inputs rather than source measurements.
   - `1` (**Partially Grounded / Implicitly Supplied**): Procedure/concept is supported by `evidence_refs`, but exercise parameters are unframed or rely on standard background knowledge not explicit in the cited blocks.
   - `0` (**Ungrounded / Fabricated**): Introduces concepts, equations, or claimed experimental values contradicted by or absent from the module's source `TextBlock`s.
2. **Bloom Cognitive Alignment (`B_align` $\in \{\text{EXACT}, \text{ADJACENT}, \text{MISMATCH}\}$):**
   - Measured independently of lexical verb checks by auditing whether the task's actual cognitive demand matches the contracted `sub_part.bloom` (`L1`–`L6`).
3. **Difficulty Calibration (`D_shadow`):**
   - Recorded from `QuestionNormalizer` shadow assessment (`D1`–`D4`) without rewriting, tracked alongside `marks` (`4` or `6` for IAT1) and target Bloom level.
4. **Clarity & Exam Hygiene (`C_score` $\in \{0, 1, 2\}$):**
   - `2`: Unambiguous singular directive, self-contained, no leaked textbook citations (`Figure X.Y`), clean math notation.
   - `1`: Minor phrasing ambiguity or non-standard capitalization/formatting.
   - `0`: Broken/truncated prompt, ambiguous task, or leaked source tag.
5. **Solution & Marking-Scheme Quality (`Sol_score` $\in \{0, 1, 2\}$, `MS_valid` $\in \{\text{True}, \text{False}\}$):**
   - `Sol_score = 2`: Complete, mathematically/technically accurate, non-truncated solution matching the question's exact parameters.
   - `Sol_score = 1`: Correct direction but truncated (`solution_truncated=True`) or missing intermediate steps.
   - `Sol_score = 0`: Incorrect calculation, wrong concept, or contradicts question.
   - `MS_valid`: Criteria are specific to the question and integer marks sum exactly to `sub_part.marks`.

### 2.2 Repeatability (Run-Level & Cross-Course)
Evaluated across $N \ge 3$ fresh sequential runs per course (`BEC714A`, `BAD601`, `BAD402`) and across configured LLM providers:

- **Slot Completion Rate:** $\text{validated\_slots} / \text{planned\_slots}$ (and $\text{validated\_slots} / \text{feasible\_slots}$, where `feasible_slots` excludes confirmed source-insufficient slots `BAD601 M3 Q5` and `BAD402 M2 Q4`).
- **Deterministic Planning Stability:** Exact match rate of `slot_id -> (topic, evidence_block_ids, planning_insufficient)` across repeated runs on the same PDF.
- **Duplicate / Refinement Rate:** Frequency of `DUPLICATE_QUESTION` retries, `EvaluationAgent` flags (`evaluation.failures / evaluated`), and `RefinementAgent` repair success (`refinement.resolved / flagged`).
- **Latency & Call Efficiency:** Wall-clock seconds (`total_elapsed_seconds`), `writing.elapsed_seconds`, `evaluation.api_calls`, and `normalization.llm_calls` per run.
- **Export Eligibility Rate:** Fraction of runs achieving `export_eligible=True` and valid PDF/DOCX artifacts (`HTTP 200`).

### 2.3 Failure Attribution Taxonomy (Disjoint Categories)
Every blocked, failed, or degraded slot/subpart is attributed to **exactly one** primary root-cause class:

1. **`SOURCE_FEASIBILITY`**: Source module genuinely lacks material required by the blueprint (e.g., `BAD601 M3 Q5`, `BAD402 M2 Q4`).
2. **`PLANNING_EXTRACTION`**: Source material exists but segmentation, block fragmentation, or topic extraction omitted/corrupted it.
3. **`EVIDENCE_SELECTION`**: Valid topic/blocks exist in the module, but `_select_evidence_items_for_topic()` ranked wrong or off-section blocks.
4. **`WRITING_GENERATION`**: `WritingAgent` failed schema, Bloom, directive, visual, or duplicate gates after max attempts despite valid plan/evidence.
5. **`EVALUATION_FALSE_POSITIVE` / `EVALUATION_FALSE_NEGATIVE`**: `EvaluationAgent` rejected a valid question or passed an ungrounded/defective question.
6. **`REFINEMENT_FAILURE`**: `RefinementAgent` failed to repair a flagged question within its retry budget.
7. **`PROVIDER_INFRASTRUCTURE`**: API timeout, rate limit, HTTP error, or non-JSON response from the LLM provider.

---

## 3. Evidence Required to Claim Future Improvement

No future pipeline change (post-Phase 17) may be claimed as an improvement unless it demonstrates:
1. **No Regression on Feasible Slots:** `BEC714A` (`10/10`), `BAD601` (`9/9` feasible), and `BAD402` (`9/9` feasible) maintain or improve `G_score`, `B_align`, `Sol_score`, and `C_score` across $N \ge 3$ fresh runs.
2. **Preserved Fail-Closed Behavior:** Confirmed `SOURCE_FEASIBILITY` slots remain blocked (`INSUFFICIENT_L3_EVIDENCE`, `/api/regenerate-slot` -> `HTTP 422`).
3. **Independent Grounding Proof:** Improvements are measured on `G_score` and `Sol_score` directly against `evidence_refs`, not solely on `EvaluationAgent` pass rates.

---

## 4. Phase 17 Execution Sequence
- **17B — Baseline Instrumentation Audit:** Map each metric in Section 2 to existing fields in `workspace/runs/<paper_id>.json` and identify observability gaps (read-only).
- **17C — Question-Level Quality Benchmark:** Score all generated subparts in the Phase 16F baseline (`paper_df2b532ad935`, `paper_b6265effd6ab`, `paper_2f2189ff8729`) against their cited `evidence_refs`.
- **17D — Repeatability Benchmark:** Execute controlled multi-run benchmarks and record variance/provider metrics.
- **17E — Failure Attribution:** Classify every observed failure/flag from 17C–17D using Section 2.3.
- **17F — Consolidated Quality Report:** Synthesize measured findings into prioritized, evidence-backed next engineering steps.
