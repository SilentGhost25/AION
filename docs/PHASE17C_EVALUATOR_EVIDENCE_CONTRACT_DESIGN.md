# Phase 17C — Evaluator Evidence Contract Design (Design Only)

**Date:** 2026-12-06  
**Mode:** Strictly **READ-ONLY / DESIGN ONLY** (no backend, prompt, validator, schema, or frontend changes; no LLM/provider calls; no generation runs).  
**Fixed Retrospective Cohort (Phase 16F):** `BEC714A` (`paper_df2b532ad935`, `10/10`), `BAD601` (`paper_b6265effd6ab`, `9/10`), `BAD402` (`paper_2f2189ff8729`, `9/10`).

---

## 1. Verified Current-State Execution Flow

### 1.1 `EvaluationAgent.run()` (`backend/agents/evaluation_agent.py`, L44–169)
1. **Stage 1 — Deterministic Local Checks (L49–89):**
   - Runs per `SubPart` in `context.questions`: `check_vtu_question_hygiene(sp.text, sp.marks)`, `is_exact_slot_compliant(sp.text, sp.bloom)`, `validate_singular_directive(sp.text)`, `evaluate_cognitive_demand(sp.text, sp.bloom)`, `text_requires_visual_asset(sp.text)` (when `not sp.image_path`), and `is_semantic_duplicate(sp.text, seen_siblings, threshold=0.58)`.
   - **Verified:** Zero access to `context.plans`, `evidence_texts`, `evidence_block_ids`, or `evidence_pages`.
2. **Stage 2 — Batch API Semantic Audit (L93–158):**
   - Runs on `passed_locally` slots (`1` batch call, `temperature=0.0`).
   - Looks up `q_plan` in `context.plans` (L94–110) **solely** to resolve `parent_topic` and per-subpart `sp_topic`.
   - Builds `items` with **only** `slot_id`, `parent_topic`, `bloom`, and `sub_questions` (`label`, `marks`, `text`, `topic`).
   - **Confirmed Evidence Blindness:** `evidence_texts`, `evidence_block_ids`, `evidence_pages`, and `solution` are **never** passed to `EvaluationAgent`'s LLM prompt. `OFF_TOPIC` and `FACTUAL_ERROR` are judged purely from `topic` + parametric model knowledge.
3. **Provider vs. Evaluation Failure Distinction (L133–158):**
   - Exceptions in `self._client.call(...)` set `degraded = True` and mark `passed_locally` slots as `verdict="unverified"`, `source="api"`, `detail=str(exc)` — distinguishing provider failures from `verdict="fail"`.
4. **Shadow Normalizer Isolation (`backend/agents/orchestrator.py`, L45–57):**
   - `QuestionNormalizer` runs *before* `EvaluationAgent` and reads `sp_plan.evidence_texts`, but operates strictly in shadow mode (`_enable_rewrite = False`) and does not inform `EvaluationAgent` or `QA` gating.

### 1.2 Actual Provider / Model Configuration (`backend/app.py`, L34–45 & `backend/llm/api_client.py`)
- `_get_api_client()` returns a shared **`PooledAPIClient`** across `WritingAgent`, `QuestionNormalizer`, `EvaluationAgent`, and `RefinementAgent` (`orchestrator.py` L18–23), configured with 4 pool endpoints (`nvidia_nim_1`, `nvidia_nim_2`, `groq_1`, `groq_2`; `APIConfig` default model `nvidia/nemotron-3.5-super-vl-120b-a12b`).
- Because `PooledAPIClient` routes across pool endpoints and `provider`/`model_name` are **not** persisted in `workspace/runs/<id>.json`, sharing the client object does **not** prove identical model execution on every call, nor does it guarantee cross-model independence.

---

## 2. Proposed Evaluator Evidence Payload Contract (`SubPartEvaluationInput`)

| Field | Required | Type | Purpose & Invariants |
|---|---|---|---|
| `question_id` / `slot_id` | Mandatory | `str` | Stable slot identity (e.g., `"module_2_Q4"`) |
| `subpart_label` | Mandatory | `str` | Stable subpart identity (`"a"`, `"b"`, `"c"`) |
| `question_text` | Mandatory | `str` | Exact generated subpart text (untruncated) |
| `topic` | Mandatory | `str` | Intended syllabus topic from `SubPartPlan` |
| `marks` | Mandatory | `int` | Assessment workload constraint (`4`, `5`, `6`, `7`, `10`) |
| `expected_cognitive_demand` | Mandatory | `str` | Target Bloom level (`L1`–`L6`) + operation descriptor |
| `generation_constraints` | Mandatory | `dict` | `visual_required`, `singular_directive`, `no_formula_giveaway`, `no_source_tag_leak` |
| `evidence_refs` | Mandatory | `list[str]` | Exact source `TextBlock` IDs (e.g., `["tb_82", "tb_83", "tb_84", "tb_85"]`) |
| `evidence_texts` | Mandatory | `list[str]` | Actual untruncated/bounded source passages corresponding 1:1 to `evidence_refs` |
| `evidence_pages` | Mandatory | `list[int]` | Source page provenance per evidence item |
| `evidence_roles` | Optional | `list[str]` | Classification of each block: `SUPPORTING` \| `CONTEXTUAL` \| `CONTRADICTORY` \| `IRRELEVANT` |
| `synthetic_inputs` | Optional | `list[str]` | Explicitly declared hypothetical/supplied exercise parameters (for `L3` calculations) |

- **Provenance Invariants:** `len(evidence_refs) == len(evidence_texts) == len(evidence_pages)`; all pages must fall within the slot's assigned `ModuleSegment` `[page_start, page_end]`.
- **Missing-Evidence Behavior:** If `evidence_refs` or `evidence_texts` is empty (other than heading-only stub), evaluator MUST return `evidence_sufficiency = "INSUFFICIENT"` and `verdict = "unverified"` (fail closed; never fall back to parametric memory).
- **Payload Limits:** Cap at `<= 3` primary evidence items (`<= 1200` chars each) per subpart to bound batch token usage; evaluate per-module or per-slot batches rather than dumping the entire PDF.

---

## 3. Proposed Structured Evaluator Output Contract (`SubPartEvaluationOutput`)

| Field | Type | Semantics |
|---|---|---|
| `grounded_claims` | `list[str]` | Question premises/concepts directly entailed by `evidence_texts` |
| `unsupported_claims` | `list[str]` | Claims **absent** from `evidence_texts` (and not declared in `synthetic_inputs`) — distinct from contradictions |
| `source_contradictions` | `list[str]` | Claims that **conflict** with `evidence_texts` (e.g., wrong formula sign, wrong definition) |
| `missing_answer_critical_info` | `list[str]` | Constants/conditions required to solve that are neither in `question_text` nor `evidence_texts` |
| `evidence_sufficiency` | `enum` | `SUFFICIENT` \| `PARTIAL` \| `INSUFFICIENT` \| `IRRELEVANT_EVIDENCE` |
| `bloom_alignment` | `enum` | `ALIGNED` \| `ADJACENT` \| `MISMATCH` (semantic cognitive demand, independent of verb) |
| `answerability` | `enum` | `ANSWERABLE` \| `PARTIALLY_ANSWERABLE` \| `UNANSWERABLE` |
| `failure_classification` | `enum` | `NONE` \| `SOURCE_FEASIBILITY` \| `EVIDENCE_SELECTION` \| `WRITING_GENERATION` \| `PROVIDER_INFRASTRUCTURE` |
| `confidence` & `uncertainty_notes` | `float`, `str` | Self-reported confidence (`0.0–1.0`) + explicit uncertainty; **never treated as proof of correctness** |

---

## 4. Failure Taxonomy Mapping

Maps Phase 17A disjoint classes and separates **solution truncation** (`6/56` in Phase 16F) from **question defects**:
- `SOURCE_FEASIBILITY`: `evidence_sufficiency == INSUFFICIENT` across module candidates.
- `EVIDENCE_SELECTION`: `evidence_sufficiency == IRRELEVANT_EVIDENCE` (valid blocks exist in module, wrong ones retrieved).
- `WRITING_GENERATION`: `source_contradictions` non-empty, `unsupported_claims` non-empty on `SUFFICIENT` evidence, `bloom_alignment == MISMATCH`, or `answerability == UNANSWERABLE`.
- `SOLUTION_INCOMPLETE` *(separate non-question defect)*: Question passes all checks while `solution_truncated == True` or solution arithmetic is incomplete.

---

## 5. Phase 17B Metric Availability & 6. Retrospective Cohort Limitations

- **Available:** `Planned-slot completion` (`qa_report.validated_slots / planned_slots`), `Feasible-slot completion`, `C_score` (`0/56` `text_truncated`), `MS_valid` (`56/56`), `Refinement rate`.
- **Partial:** `G_score` (`evidence_refs[].preview` capped at `160` chars in `plans[]`), `B_align` (shadow normalizer only), `Sol_score` (**`6/56` (`10.7%`)** solutions truncated at `1200` chars: `BEC714A` `1/20`, `BAD601` `1/18`, `BAD402` `4/18`), `EVALUATION_FALSE_POSITIVE` / `NEGATIVE`.
- **Unavailable:** `provider`, `model_name`, `WritingAgent` `api_calls`, retry-level `Duplicate rate`, and intermediate rejected candidates.
- **Cohort Limitations:** Phase 16F has $N=1$ run per course (`10/10`, `9/10`, `9/10` — the two `9/10` courses remain `BLOCKED`, not `10/10`), and all `42` Phase 10 human labels remain `PENDING`.

---

## 7. Proposed Offline Validation Experiment (Design Only — Do Not Execute)

- **Comparison Arms (on frozen Phase 16F `56` generated subparts):**
  - **Arm A (Existing Input):** `slot_id`, `parent_topic`, `bloom`, `label`, `marks`, `text`, `topic` (no `evidence_texts`).
  - **Arm B (Evidence-Aware Input):** Arm A + `SubPartEvaluationInput` (`evidence_refs`, full `evidence_texts` from PDF/cache, `evidence_pages`, `synthetic_inputs`).
- **Adjudication Reference:** Independent human expert labels on a stratified sample of the `56` subparts (without modifying or consuming the `42` `PENDING` Phase 10 labels).
- **Measured Confusion Matrix:** Evaluator False Positives (rejecting grounded questions), Evaluator False Negatives (passing ungrounded/contradictory/unanswerable questions), and separation of `SOLUTION_INCOMPLETE` from question defects.

---

## 8. Implementation Prerequisites & Stop/Go Criteria

1. **Prerequisites:** (a) Implement `E1` observability (`provider`, `model_name`, `writing_api_calls`, untruncated solutions); (b) Complete independent human adjudication on the Phase 16F evaluation sample.
2. **Go Criteria:** Arm B must achieve statistically meaningful reduction in evaluator **false negatives** (catching unsupported/contradictory claims) without an unacceptable increase in **false positives** (rejecting genuinely grounded questions) against independent human judgment.

---

## 9. Facts, Assumptions, and Unresolved Questions

- **Confirmed Facts:** `EvaluationAgent.run()` (`evaluation_agent.py` L44–169) never passes `evidence_texts` to deterministic checks or its batch LLM prompt; `AgentOrchestrator` shares a `PooledAPIClient` across all 4 LLM agents; `6/56` Phase 16F solutions have `solution_truncated=True`.
- **Assumptions:** Bounding `evidence_texts` to `<= 3` blocks (`<= 1200` chars each) will fit within batch token limits without degrading JSON adherence.
- **Unresolved Questions:** Which exact pool endpoint (`nvidia_nim_1/2` vs `groq_1/2`) handled `WritingAgent` vs `EvaluationAgent` in each Phase 16F run? How frequently do `WritingAgent` retries occur before succeeding?

**Decision:** **The evaluator evidence-blindness gap (`G4b`) is sufficiently established by code inspection (`evaluation_agent.py` L93–135) to justify a future implementation phase**, gated behind `E1` observability and independent human adjudication.
