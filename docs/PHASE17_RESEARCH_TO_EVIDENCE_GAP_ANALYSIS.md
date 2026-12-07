# Phase 17 — Research-to-Evidence Gap Analysis

**Date:** 2026-12-06  
**Mode:** Strictly **READ-ONLY** research audit (zero production code changes, zero external LLM/provider calls, zero paper generations/regenerations).  
**Fixed Retrospective Cohort (Phase 16F):**
- `BEC714A` (`paper_df2b532ad935`): **`10/10`** validated (`OK`, exportable)
- `BAD601` (`paper_b6265effd6ab`): **`9/10`** validated (`BLOCKED` — `module_3_Q5` source-insufficient)
- `BAD402` (`paper_2f2189ff8729`): **`9/10`** validated (`BLOCKED` — `module_2_Q4` source-insufficient)

---

## 1. Authoritative Phase 17B Instrumentation Baseline

Extracted directly from [PHASE17B_BASELINE_INSTRUMENTATION_AUDIT.md](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/docs/PHASE17B_BASELINE_INSTRUMENTATION_AUDIT.md). Missing telemetry is never treated as zero.

### 1.1 Generation Quality Metrics

| Phase 17A Metric | Phase 17B Status | Exact Persisted JSON Path (`workspace/runs/<id>.json`) | Instrumented & Persisted? | Retrospectively Calculable? |
|---|---|---|---|---|
| `G_score` | **`Partial`** | `questions[].sub_questions[].text`, `plans[].sub_parts[].evidence_refs[]` | Partial (`preview` capped at `160` chars; blocked slots absent) | **Partial** (requires reading PDF/cache `TextBlock`s) |
| `B_align` | **`Partial`** | `questions[].sub_questions[].text` & `.bloom`; `normalization_report.records[].subpart_assessments[].verified_bloom` | Partial (automated shadow output; heuristic when `llm_calls=0`) | **Partial** (true `B_align` requires independent rubric/human review) |
| `D_shadow` | **`Available`** (generated) | `normalization_report.records[].subpart_assessments[].original_difficulty`, `telemetry.normalization.by_original_difficulty` | Yes (`56/56` generated subparts) | **Yes** (unavailable for `2` blocked slots) |
| `C_score` | **`Available`** (generated) | `questions[].sub_questions[].text`, `.text_truncated` (`0/56` truncated) | Yes (raw text persisted) | **Partial** (requires qualitative rubric scoring) |
| `Sol_score` | **`Partial`** | `questions[].sub_questions[].solution`, `.solution_truncated` | Truncated (`6/56` > `1200` chars) | **Partial** (`1/20` `BEC714A`, `1/18` `BAD601`, `4/18` `BAD402` truncated) |
| `MS_valid` | **`Available`** (generated) | `questions[].sub_questions[].marking_scheme[]`, `.marks` | Yes (`56/56`) | **Yes** (`sum(marks) == target`; specificity needs rubric) |

### 1.2 Repeatability & Operational Metrics

| Metric | Phase 17B Status | Exact Persisted JSON Path | Instrumented & Persisted? | Retrospectively Calculable? |
|---|---|---|---|---|
| Planned-slot completion | **`Available`** | `qa_report.validated_slots`, `qa_report.planned_slots` | Yes (`10/10`, `9/10`, `9/10`) | **Yes** |
| Feasible-slot completion | **`Available`** | `qa_report.validated_slots`, `telemetry.planning.insufficient_l3_evidence_slots` | Yes (`10/10`, `9/9`, `9/9`) | **Yes** (paired with Phase 16A/16D source proof) |
| Planning / Topic-evidence stability | **`Available`** (multi-run) | `plans[].slot_id`, `.topic`, `plans[].sub_parts[].evidence_refs[].constituent_block_ids` | Yes (needs $N \ge 3$ runs) | **No** for Phase 16F ($N=1$ per course) |
| Duplicate rate | **`Unavailable`** (retry) / **`Available`** (terminal) | `writing_failures[].failure_code == "DUPLICATE_QUESTION"` | Terminal only (retries `1..3` absent) | **No** for intermediate retries |
| Refinement rate | **`Available`** | `telemetry.evaluation.failures`, `.evaluated`, `telemetry.refinement.resolved` | Yes (slot-level) | **Yes** |
| Latency | **`Available`** | `telemetry.total_elapsed_seconds`, `telemetry.writing.elapsed_seconds`, `audit_report.elapsed_seconds`, `refinement_report.elapsed_seconds`, `normalization_report.elapsed_seconds` | Yes (`PlanningAgent` not separately timed) | **Yes** (`PlanningAgent` residual only) |
| API call efficiency | **`Partial`** | `audit_report.api_calls`, `refinement_report.llm_repairs`, `normalization_report.llm_calls` | Partial (`WritingAgent` `api_calls`, `provider`, `model_name` absent) | **No** for `WritingAgent` / provider |
| Export eligibility | **`Available`** | `export_gate.export_eligible`, `qa_report.status` | Yes | **Yes** |

### 1.3 Failure Attribution Categories

| Phase 17A Category | Phase 17B Status | Exact Persisted JSON Path | Limitation |
|---|---|---|---|
| `SOURCE_FEASIBILITY` | **`Available`** | `writing_failures[].failure_code == "INSUFFICIENT_L3_EVIDENCE"` | Must be paired with PDF source audit |
| `PLANNING_EXTRACTION` | **`Partial`** | `telemetry.planning.fallback_modules`, `plans[]` | Requires PDF `TextBlock` cross-check |
| `EVIDENCE_SELECTION` | **`Partial`** | `plans[].sub_parts[].evidence_refs[]` | Requires module-wide `TextBlock` check |
| `WRITING_GENERATION` | **`Partial`** | `writing_failures[]` | Intermediate rejected candidates not persisted |
| `EVALUATION_FALSE_POSITIVE` / `NEGATIVE` | **`Partial`** | `audit_report.verdicts[]`, `questions[]` | Requires independent audit against `evidence_refs[]` |
| `REFINEMENT_FAILURE` | **`Available`** | `refinement_report.outcomes[]`, `.unresolved_slots` | Intermediate repair prompts not persisted |
| `PROVIDER_INFRASTRUCTURE` | **`Unavailable`** | `writing_failures[]` (`CALLER_TIMEOUT`/`CALLER_ERROR`), `audit_report.degraded_mode` | `provider`, `model_name`, and transient retry errors absent |

---

## 2. Primary-Source Verification (Anthropic, OpenAI, & AEQG Literature)

1. **Anthropic — *Contextual Retrieval* (Published September 19, 2024):**
   - **Metric & Denominator:** **Top-20 chunk retrieval failure rate** (fraction of queries where the gold chunk failed to appear in top-20 retrieved chunks across Anthropic's evaluation datasets):
     - Baseline (standard embeddings): **`5.7%`** failure rate
     - Contextual Embeddings alone: **`3.7%`** (`35%` relative reduction)
     - Contextual Embeddings + Contextual BM25: **`2.9%`** (`49%` relative reduction)
     - Contextual Embeddings + Contextual BM25 + Reranking: **`1.9%`** (`67%` relative reduction)
   - **Scope Boundary:** These percentages are relative reductions against Anthropic's `5.7%` top-20 chunk retrieval baseline; they do **not** transfer directly to PDF exam-question generation and **cannot** repair pre-retrieval extraction defects (broken reading order, equation screenshots, missing tables, or module page-span fallbacks).
2. **Anthropic — *Building Effective Agents* (Evaluator–Optimizer Pattern):**
   - Defines Evaluator–Optimizer as separate generator and evaluator LLM calls in a feedback loop when clear criteria exist. It does **not** establish that separate calls automatically provide model or provider independence.
   - **Levels of Evaluator Independence:** (1) Separate calls $\rightarrow$ (2) Separate prompts & evaluation criteria $\rightarrow$ (3) Different model versions $\rightarrow$ (4) Different model providers $\rightarrow$ (5) Human-verified evaluator reliability.
3. **OpenAI — Current API Terminology (Chat Completions vs. Responses API):**
   - **Chat Completions API** (`client.chat.completions.create`): uses top-level `response_format` for Structured Outputs (`{"type": "json_schema", "json_schema": ...}`).
   - **Responses API** (`client.responses.create`): moves structured output configuration to **`text.format`** (`text={"format": {"type": "json_schema", "name": ..., "schema": ...}}`), passes hosted `{"type": "file_search", "vector_store_ids": [...]}` in `tools`, and returns structured **`AnnotationFileCitation`** objects (`type="file_citation"`, `file_id`, `filename`, `index`) inside `output_text` content `annotations` rather than inline `【...】` tokens.
4. **Academic AEQG & Self-Refine Literature:**
   - Confirms that decoupling generation from evaluation reduces surface drift, **except** when generator and judge share the same base model/assumptions (confirmation bias) or when lexical Bloom verb checks substitute for semantic cognitive-demand verification.

---

## 3. Five-Capability Codebase Gap Audit (`AION_API_SIDE_APP`)

| Capability | Actual Source File, Symbol & Line Range | Observed Behavior | Confirmed Gap / Limitation |
|---|---|---|---|
| **1. Source Understanding** | `backend/extraction/extractor.py` (`extract_document`, L18–145); `backend/extraction/segmenter.py` (`segment_document`, L23–54); `backend/agents/planning_agent.py` (`_is_substantive_diagram`, L40–65; `_can_merge_procedural_block`, L230–255) | Extracts `TextBlock`s via PyMuPDF and images; falls back to uniform `PAGE_SPAN` when `< target_modules` `"Module N"` headings match; filters thin/white-banded equation screenshots. | **G1a:** `PAGE_SPAN` fallback can isolate conceptual-only spans (e.g., `BAD601` M3 `pp. 34–49`). **G1b:** Embedded equation images (e.g., `BAD601` p. 20) and `tables` are not OCR'd/extracted into `TextBlock`s. |
| **2. Evidence Retrieval** | `backend/agents/planning_agent.py` (`_extract_module_topics_and_evidence_items`, L258–340; `_select_evidence_items_for_topic`, L207–227; `_supports_l3_application`, L157–174) | Ranks top-3 `evidence_refs` per subpart using heading match + NFKC token overlap + substantive body bonus; blocks L3 slots lacking quantitative/procedural markers. | **G2:** Token-overlap ranking without semantic/embedding context can still favor repeated terminology over adjacent explanatory blocks when headings are sparse. |
| **3. Question Construction** | `backend/agents/writing_agent.py` (`_build_subpart_prompt`, L48–129; `_generate_subpart`, L185–305) | Enforces Bloom verb, singular directive, `<= 110` words, `_SOURCE_TAG_RE`, `_FORMULA_GIVEAWAY_RE`, `L3` hypothetical framing, and calibrated exemplars. | **G3:** Lexical Bloom compliance + few-shot exemplars do not guarantee deep semantic alignment; `WritingAgent` `api_calls` and retry count are not persisted. |
| **4. Independent Assessment** | `backend/app.py` (`_get_api_client`, L34; `AgentOrchestrator`, L152); `backend/agents/orchestrator.py` (`__init__`, L18–23); `backend/agents/evaluation_agent.py` (`EvaluationAgent.run`, L44–169); `backend/llm/api_client.py` (L1–70) | `AgentOrchestrator` passes the **exact same single-provider `APIClient`** (`WritingAgent`, `QuestionNormalizer`, `EvaluationAgent`, `RefinementAgent`). **`EvaluationAgent.run()` (L111–131) sends only `label`, `marks`, `text`, `topic` — NOT `evidence_texts`!** | **G4a (Confirmed):** Evaluator reaches only **Level 2** independence (separate call/prompt, **same provider/model**). **G4b (Confirmed):** `EvaluationAgent` checks `OFF_TOPIC` / `FACTUAL_ERROR` from parametric memory rather than retrieved `evidence_refs`. |
| **5. Recovery & Iteration** | `backend/agents/refinement_agent.py` (`RefinementAgent._repair_question`, L63–160); `backend/agents/dedup.py` (`is_semantic_duplicate`, L37–59); `backend/diagnostics/run_diagnostics.py` (`DEFAULT_MAX_STR_LEN`, L24; `_atomic_write_json`, L88–125) | `RefinementAgent` repairs flagged slots using `evidence_by_label` (`max_attempts=2`); `dedup.py` enforces `0.58` sibling / `0.73` cross-paper Jaccard thresholds; diagnostics cap strings at `1200` chars. | **G5:** Intermediate rejected candidates (`WritingAgent` & `RefinementAgent`), `provider`/`model_name`, and untruncated solutions (`6/56` truncated) are not persisted. |

---

## 4. Technique-to-Failure Mapping & Bounded Experiment Designs (Design Only — Do Not Execute)

| Proposed Technique | Mapped Observed Failure & Phase 17A Class | Phase 17B Metric & Status | Bounded Validation Experiment (Design Only) | Explicit Stop / Go Criteria | Known Failure Modes & Trade-Offs |
|---|---|---|---|---|---|
| **E1. Diagnostic Observability Completion** | Missing `provider`, `model_name`, `writing_api_calls`, retry candidates, and `6/56` truncated solutions (`WRITING_GENERATION`, `PROVIDER_INFRASTRUCTURE`) | `Duplicate rate` (`Unavailable`), `API call efficiency` (`Partial`), `Sol_score` (`Partial`) | Add read-only trace fields in a future authorized branch and compare trace completeness across `1` run/course. | **Go:** `0%` missing `provider`/`writing_api_calls`/`solution_truncated` on standard runs without exceeding `512 KiB` trace cap. | Trace file size growth if rejected candidates are unbounded. |
| **E2. Evidence-Aware `EvaluationAgent`** | `EvaluationAgent` audits `OFF_TOPIC`/`FACTUAL_ERROR` without `evidence_texts` (`EVALUATION_FALSE_POSITIVE`/`NEGATIVE`, `G4b`) | `G_score` (`Partial`), `EVALUATION_FALSE_POSITIVE`/`NEGATIVE` (`Partial`) | Offline replay on frozen Phase 16F traces (`56` subparts) comparing current `EvaluationAgent` verdicts vs. evidence-injected prompt verdicts against human-audited `G_score`. | **Go:** Measurable reduction in false positives/false negatives vs. independent audit without increasing `OFF_TOPIC` false flags on `BEC714A`. | Passing long `evidence_texts` increases batch prompt tokens and latency. |
| **E3. Cross-Provider / Decoupled Evaluator** | Shared `APIClient` / single model between `WritingAgent` & `EvaluationAgent` (`G4a`) | `B_align` (`Partial`), `EVALUATION_FALSE_NEGATIVE` (`Partial`) | After human adjudication of a calibration subset (keeping the `42` Phase 10 labels `PENDING`), compare same-model vs. cross-provider evaluator agreement. | **Go:** Higher agreement with independent human labels than same-model evaluator. | Extra provider latency, quota/rate-limit coupling, cost. |
| **E4. Heading-Contextualized Retrieval** | Pre-Phase-16E `BAD601 M4 Q7` wrong-section selection (`EVIDENCE_SELECTION`) | `Topic/evidence stability` (`Available` multi-run), `G_score` (`Partial`) | Offline retrieval-only benchmark (zero LLM calls) comparing current heading-scored `_select_evidence_items_for_topic` vs. contextualized chunk embeddings on `BEC714A`, `BAD601`, `BAD402`. | **Go:** Higher top-3 gold-block recall without cross-module leakage or regression on `BAD601 M4 Q7` / `M2 Q4`. | Cannot fix PDF reading order, equation images, or missing tables. |
| **E5. Equation/Table OCR Augmentation** | `BAD601` p. 20 embedded calculation image & `0` extracted tables (`PLANNING_EXTRACTION`) | `Feasible-slot completion` (`Available`), `G_score` (`Partial`) | Offline extraction-only comparison on `BAD601` M2 & `BEC714A` checking `TextBlock` coverage and `constituent_block_ids` provenance. | **Go:** Recovers genuine technical equations/tables with valid page provenance and zero OCR noise topics. | OCR errors can reintroduce malformed topic fragments if unfiltered. |

---

## 5. Decision Summary

1. **Confirmed Evidenced Gaps:**
   - **Evaluator evidence blindness (`G4b`):** `EvaluationAgent.run()` (`evaluation_agent.py` L111–131) does not pass `evidence_texts` to the evaluator LLM.
   - **Single-provider/model coupling (`G4a`):** `AgentOrchestrator` (`orchestrator.py` L18–23) shares one `APIClient` across `WritingAgent`, `EvaluationAgent`, `RefinementAgent`, and `QuestionNormalizer`.
   - **Instrumentation blind spots (`G5`):** `provider`, `model_name`, `WritingAgent` `api_calls`, intermediate rejected candidates, and `10.7%` (`6/56`) truncated solutions are absent from `workspace/runs/<id>.json`.
2. **Hypotheses (Unproven Until Measured):**
   - Whether cross-provider evaluation (`E3`) or contextualized embeddings (`E4`) measurably reduce `G_score`/`B_align` errors beyond our existing Phase 16E heading-aware retrieval.
3. **Experiment Measurability:**
   - **Currently Measurable (Offline/Extraction-Only):** `E4` retrieval recall & `E5` extraction coverage against PDF `TextBlock`s.
   - **Blocked by Missing Instrumentation / Pending Labels:** `E2` & `E3` false-positive/false-negative rates require E1 observability + independent human adjudication (the `42` Phase 10 labels remain `PENDING` and must not be treated as ground truth).
