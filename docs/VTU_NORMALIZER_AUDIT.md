# VTU Question Normalizer & Bloom Contract — Phase 1 Audit

**Date:** 2026-12-04  
**Target Repository:** `c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP`  
**Scope:** Read-only audit of existing generation, Bloom, assessment, and validation contracts (no code changes).

---

## 1. Current Pipeline Call Flow

```text
POST /api/generate (backend/app.py:114-160)
  ├─ resolve_blueprint(exam_type, scheme_id, marks_split)  [backend/assessment/registry.py:91-111]
  ├─ extract_document(source_path, cache_root)             [backend/extraction/extractor.py:18]
  └─ AgentOrchestrator.run(context)                        [backend/agents/orchestrator.py:24-63]
       ├─ 1. PlanningAgent.run(context)                    [backend/agents/planning_agent.py:117-227]
       │     └─ produces context.plans: List[QuestionPlan]
       ├─ 2. WritingAgent.run(context)                     [backend/agents/writing_agent.py:267-320]
       │     └─ produces (context.questions: List[GeneratedQuestion], context.writing_failures)
       ├─ 3. EvaluationAgent.run(context)                  [backend/agents/evaluation_agent.py:42-135]
       │     └─ produces context.audit_report: AuditReport
       ├─ 4. RefinementAgent.run(context)                  [backend/agents/refinement_agent.py:141-200]
       │     └─ updates context.questions via context.refinement_report
       └─ 5. CheckingAgent.run(context)                    [backend/agents/checking_agent.py:16-102]
             └─ produces context.qa_report: QAReport ("OK" | "DEGRADED" | "BLOCKED")
  └─ canonicalize_paper_payload(paper) / ExportGate        [backend/export/export_gate.py]
```

---

## 2. Existing Contracts & Where Properties Are Established

| Property | Established In | Contract / Mechanism | Exact Details |
| --- | --- | --- | --- |
| **Exam Blueprint & Marks** | `backend/assessment/registry.py:18-111`, `backend/assessment/blueprints/vtu_2022_nep.json:1-40` | `PaperSpec`, `AssessmentBlueprintConfig`, `resolve_blueprint()` | `IAT1`/`IAT2`: 5 modules × 2 Qs = 10 slots, 10M/Q (50M total), `max_subparts=2`, `permitted_partitions=[[6,4],[4,6],[5,5],[7,3],[3,7],[10]]`. `SEE`: 20M/Q (100M total), `max_subparts=3`, `permitted_partitions=[[8,6,6],[6,8,6],[6,6,8],[10,10],[7,7,6],[20]]`. |
| **CO-to-Bloom Mapping** | `backend/agents/contracts.py:9-15`, `backend/agents/planning_agent.py:142-167` | `CO_BLOOM_BANDS` | `CO1:("L1","L2")`, `CO2:("L2","L3")`, `CO3:("L3","L4")`, `CO4:("L4","L5")`, `CO5:("L5","L6")`. Slot `q_in_mod=0` gets `band[0]`, `q_in_mod=1` gets `band[1]`. |
| **Slot & Subpart Specs** | `backend/agents/contracts.py:28-55` | `QuestionPlan`, `SubPartPlan` | Carries `slot_id`, `module_idx`, `global_q_idx`, `total_marks`, `partition`, `co`, `bloom`, `topic`, `evidence_texts`, `visual_required`, `figure_id`, `image_path`, `figure_caption`, `image_sha256`. |
| **Generated Question** | `backend/agents/contracts.py:72-165` | `GeneratedQuestion`, `SubPart` | Carries `sub_questions: List[SubPart]` (with `label`, `marks`, `text`, `topic`, `solution`, `marking_scheme`, `bloom`, `co`, `figure_*`, `image_*`) + `is_unresolved`, `failure_code`, `failure_detail`, `telemetry`. |
| **Bloom Lexical & Semantic Validation** | `backend/bloom/validator.py:11-218` | `BLOOM_VERB_LEVEL_MAP`, `is_exact_slot_compliant()`, `validate_singular_directive()`, `evaluate_cognitive_demand()` | Layer 1 checks exact opening verb (zero adjacency tolerance); Layer 2 checks definitional/descriptive veneers, lower-order verb rejection, `L4` evaluation-phrase exclusion, and keyword presence for `L3`–`L6`. |
| **VTU Hygiene & Deduplication** | `backend/bloom/validator.py:47-72`, `backend/agents/dedup.py:37-86` | `check_vtu_question_hygiene()`, `is_semantic_duplicate()`, `audit_paper_duplicates()` | Enforces `15..800`/`1000` char bounds, blocks meta-language/answer leaks, sibling cross-references, multi-slot contamination, calendar-year trivia, and sibling (`0.58`/`0.60`) / cross-slot (`0.73`/`0.75`) Jaccard duplicates. |
| **Batch Evaluation & Repair** | `backend/agents/evaluation_agent.py:42-135`, `backend/agents/refinement_agent.py:61-200` | `EvaluationAgent`, `RefinementAgent`, `AuditReport`, `RefinementReport` | `EvaluationAgent` runs local deterministic checks then 1 batch LLM call (`OFF_TOPIC`, `FACTUAL_ERROR`, `TRIVIAL_OR_AMBIGUOUS`, `SIBLING_DEPENDENCE`). `RefinementAgent` runs up to 2 LLM repair attempts preserving `marks`, `bloom`, `topic`, `co`, and visual contract. |
| **Final Completeness Gate** | `backend/agents/checking_agent.py:16-102`, `backend/export/export_gate.py` | `CheckingAgent`, `ExportGate` | Verifies 10/10 slots resolved, marks sum conservation, physical visual assets, and zero duplicate defects before allowing PDF/DOCX export. |

---

## 3. Identified Gaps (Why Difficulty Calibration Is Missing)

1. **No Explicit Difficulty Scale or Assessment Anywhere in the Pipeline:**
   - Neither `QuestionPlan`, `GeneratedQuestion`, `EvaluationAgent`, nor `CheckingAgent` models difficulty (`D1`–`D5`) separately from Bloom (`L1`–`L6`).
   - `PlanningAgent` assigns Bloom solely from `CO_BLOOM_BANDS`, and `WritingAgent` enforces only structural/Bloom-verb compliance (`max_attempts=3`), with no check for whether a question is over-scoped for undergraduate VTU time/marks.
2. **Bloom Validation Is Primarily Verb + Surface-Keyword Based:**
   - `is_exact_slot_compliant()` checks the leading verb (`first_meaningful_word`), and `evaluate_cognitive_demand()` checks regex presence of terms like `"compare"`, `"criteria"`, or `"constraints"`.
   - A question starting with `"Explain ..."` or `"Calculate ..."` can pass regex checks even when the **actual cognitive operation** (e.g., deriving theoretical convergence guarantees for non-convex stochastic optimization in 6 marks) is `D5` / graduate-level or mismatched with the contracted Bloom operation.
3. **No Marks-to-Workload / Syllabus-Scope Proportionality Check:**
   - `check_vtu_question_hygiene()` enforces only character bounds (`15..800`/`1000` chars) and `marking_scheme` sum equality — it does not assess whether a `4M` or `6M` subpart packs multi-part graduate derivations, excessive parameter sets, or out-of-syllabus assumptions.
4. **No Dedicated Normalization Stage Between `WritingAgent` and `EvaluationAgent`:**
   - Currently, `EvaluationAgent` only issues binary `pass`/`fail` (`OFF_TOPIC`, `FACTUAL_ERROR`, `TRIVIAL_OR_AMBIGUOUS`, `SIBLING_DEPENDENCE`) and triggers `RefinementAgent` rewrites. There is no bounded, contract-preserving **QuestionNormalizer** stage that:
     - Scores difficulty (`D1`–`D5`) across the 7 VTU dimensions,
     - Semantically verifies actual cognitive activity against contracted Bloom (`L1`–`L6`),
     - Simplifies `D4`/`D5` excesses into `D2`/`D3` VTU-appropriate questions **only** when `marks`, `bloom`, `module`, `co`, `topic`, `visual_required`, and syllabus grounding remain strictly conserved, and
     - Rejects/preserves original if normalization would downgrade Bloom (e.g. `L4` → `L2`).

---

## 4. Recommended Insertion Point (For Phase 2–5)

Insert `QuestionNormalizer` in `AgentOrchestrator.run()` (`backend/agents/orchestrator.py:42-51`) immediately **after `WritingAgent` and before `EvaluationAgent`**:
```text
PlanningAgent -> WritingAgent -> QuestionNormalizer -> EvaluationAgent -> RefinementAgent -> CheckingAgent -> ExportGate
```
This ensures deterministic checks run first, only `D4`/`D5` or Bloom-drifted questions trigger bounded LLM normalization, and `EvaluationAgent` + `CheckingAgent` independently validate the normalized output.
