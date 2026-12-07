# AION API Edition — Extraction Manifest (`Phase B`)

**Source Repository (Read-Only):** `c:\Users\Tarun J\OneDrive\Desktop\AION` (commit baseline `48420502`, branch `v4`)  
**Target Side App:** `AION_API_SIDE_APP` (isolated, API-only, zero Ollama/vLLM/local fallback)  
**Target Delivery:** December 6, 2026

---

## 1. Reusable Component Inventory

### A. Frontend (`@workspace/qp-generator`)

| Component | Source Location | Dependencies | Reusability | Reason | Risks | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Math & Segment Renderers | `frontend/artifacts/qp-generator/src/components/MathText.tsx`, `QuestionRenderer.tsx` | `katex`, React 19 | **Direct reuse** | Clean KaTeX rendering, tab-corruption healing (`healLatexTokens`), and segment/integrity rendering | `QuestionRenderer` is not yet wired into `Step2Preview.tsx` | Build & visual check |
| UI Primitives | `frontend/artifacts/qp-generator/src/components/ui/*` | Radix UI, Tailwind v4, `lucide-react` | **Direct reuse** | Complete `shadcn/ui` component set | None | Typecheck / Vite build |
| Config & Upload Wizard | `frontend/artifacts/qp-generator/src/components/wizard/Step1ConfigAndUpload.tsx` | `aion-api.ts`, `react-hook-form`, `zod` | **Adaptation** | Working multi-set `.pdf/.txt/.docx` upload + `/api/v3/generate` client | Hardcodes 10M `SPLIT_VARIATIONS` (breaks 20M SEE); unreachable dead SSE/Orval blocks; hardcoded `"Qwen LLM"` label; no department/scheme selector | Vite build + E2E wizard test |
| Paper Preview & DOCX Export | `frontend/artifacts/qp-generator/src/components/wizard/Step2Preview.tsx` | `MathText`, `aion-api.ts` | **Adaptation** | Clean A4 VTU layout, inline `AutoGrowTextarea`, `POST /api/export/docx` integration | No slot-level regeneration UI; no per-question validation/audit display; no marks/CO/BL editing; PDF uses `window.print()` instead of `/api/download/pdf` | Vite build + E2E preview/export test |
| API Client & Types | `frontend/artifacts/qp-generator/src/lib/aion-api.ts`, `frontend/lib/api-spec/openapi.yaml` | `fetch`, `zod` | **Adaptation** | Typed API wrapper with `mapPaperResultToGeneratedPaper()` | `openapi.yaml` is out of sync with `/api/v3/generate` (`subQuestions`) and `/api/export/docx` | Schema contract tests |
| Legacy Portal & 3-Step Stubs | `frontend/src/*`, `Step1Config.tsx`, `Step2Rules.tsx`, `Step3Preview.tsx` | `mock-data.ts` | **Do NOT extract (Retire)** | Mock-data prototypes, hardcoded `MODULE_CO_BLOOM`, `AIONStatusBar` Ollama polling | Confuses dual-app routing and couples UI to local Ollama | N/A |

---

### B. 5-Agent Core & Orchestration

| Component | Source Location | Dependencies | Reusability | Reason | Risks | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Agent Base Contracts | `core/generation/agents/base.py` | stdlib | **Direct reuse** | Clean `Agent`, `AgentContext`, `AgentResult` contracts | None | Existing unit tests |
| Plan & Question Contracts | `core/generation/agents/question_plan.py`, `generated_question.py` | `core.contracts.assessment_blueprint` | **Adaptation** | Strict `SubPart` marks/criteria-sum invariants, projection consistency (`verify_projection_consistency()`), concept-collision checks | Legacy positional `__init__` shims can be stripped cleanly | `test_generated_question_contracts.py` |
| PlanningAgent | `core/generation/agents/planning_agent.py` | `question_plan.py`, `assessment_config.py`, `core.contracts.*` | **Adaptation** | 0-LLM deterministic branch-and-bound Bloom optimization (`optimize_bloom_distribution`), topic hygiene, module-bounded figure binding | Contains hardcoded `VTU_2022_NEP` fallback on `KeyError` (lines 1406–1437) and legacy synthetic visual audit bypass (`strict_stage_a=False`) | `test_planning_agent_subpart_plans.py` |
| WritingAgent | `core/generation/agents/writing_agent.py` | `prompts.py`, `local_evaluators.py`, `bloom_validator.py`, `assessment_config.py` | **Adaptation** | Structured subpart generation, strict marks/Bloom/singular-directive/no-citation/nonvisual guards | Inline IRT calibrator & Strategy B hybrid rescue; `local_llm` telemetry classification not needed in API-only app | `test_writing_agent_subparts.py`, `test_phase2_visual_and_timeout_reliability.py` |
| EvaluationAgent | `core/generation/agents/evaluation_agent.py`, `evaluation_contracts.py`, `evaluation_prompts.py` | `local_evaluators.py` | **Direct reuse** | Clean 2-phase local + API batch semantic audit with graceful `unverified` degradation | None | `test_refinement_failure_lifecycle.py` |
| RefinementAgent | `core/generation/agents/refinement_agent.py`, `refinement_contracts.py`, `refinement_prompts.py`, `deterministic_repairs.py` | `generated_question.py`, `prompts.py`, `local_evaluators.py` | **Adaptation** | Non-mutating repair, strict marks preservation, `CALLER_TIMEOUT`/`CALLER_ERROR` classification, visual-contract preservation | Deterministic repairs (`repair_bloom_depth_mismatch`, etc.) currently skip multi-part questions (`if question.sub_parts: return None`) | `test_refinement_failure_lifecycle.py`, `test_phase2_visual_and_timeout_reliability.py` |
| CheckingAgent | `core/generation/agents/checking_agent.py`, `checking_contracts.py`, `overlap_detector.py` | `document_artifact.py`, `prompts.py` | **Adaptation** | Fail-closed 3-partition slot accounting (`F U P U B = E`), physical image validation, cross-module Jaccard deduplication | Coupled to `module_{m}_Q{idx}` slot ID format | `test_stage_g5_lifecycle_integrity.py`, `test_phase2_visual_and_timeout_reliability.py` |
| AgentOrchestrator | `core/generation/agents/agent_orchestrator.py`, `orchestrator_contracts.py` | All 5 agents | **Direct reuse** | Clean 5-stage sequential pipeline with structured telemetry | Resets global `get_groq_breaker()` per run (should be injected/scoped per-provider) | `test_stage_g1d_integration.py` |
| Pipeline Bridge | `core/generation/agents/pipeline_bridge.py` | `AgentOrchestrator`, legacy adapters | **Rewrite (Thin API Runner)** | 3,540-line legacy bridge is unnecessary without `v0_1` legacy tuple shapes | Heavy coupling to legacy `full_paper` dict reconciliation | Replaced by clean `backend/orchestrator.py` |

---

### C. API-Only Provider Layer (No Ollama / No vLLM / No Local Fallback)

| Component | Source Location | Dependencies | Reusability | Reason | Risks | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| API Provider & HTTP Caller | `core/api/providers.py`, `http_caller.py`, `vlm_caller.py`, `circuit_breaker.py` | `requests`, `Pillow` | **Adaptation** | OpenAI-compatible `/chat/completions`, `nemotron-3.5` `enable_thinking: False`, `410` config error handling, 1024px VLM resize, circuit breaker | Strip `vllm_local` & `ollama_local` from `providers.py`; fix `VLMCaller.call()` to accept `temperature` | `test_smart_llm_caller.py` |
| Single-Provider API Adapter | `core/api/router.py`, `dependency_factory.py` | `http_caller.py`, `policy_gate.py` | **Rewrite (Simplified)** | Freeze 1 configured external API provider (`API_BASE_URL`, `API_KEY`, `API_MODEL`) with bounded timeouts, explicit retries, and zero local fallback | Remove `RobustLLMCaller`, `SmartLLMCallerAdapter` local fallback, and `HybridReasoningProvider` | New API-only provider unit tests |
| Data Disclosure Policy Gate | `core/api/policy_gate.py` | `re` | **Adaptation** | 3-tier classification & acronym-safe sanitization | Remove VTU-hardcoded confidential markers or make configurable | `test_policy_gate.py` |

---

### D. Bloom's Taxonomy & VTU Assessment Configuration

| Component | Source Location | Dependencies | Reusability | Reason | Risks | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Canonical Bloom Validator | `core/validation/bloom_validator.py` | `re`, `core.validation.common` | **Direct reuse** | Universal `BLOOM_VERB_LEVEL_MAP` (`L1`–`L6`), zero-adjacency-tolerance compliance, British/American equivalents | Minor unused `EVALUATION_MARKERS` constant | `test_stage_g2b_bloom_alignment.py` |
| Local Evaluators & Prompt Rules | `core/generation/agents/local_evaluators.py`, `prompts.py` | `bloom_validator.py` | **Adaptation** | Strict Layer 1+2 Bloom checks, `text_requires_visual_asset()`, dynamic JSON schema | `evaluate_cognitive_demand` `L3`/`L4` contains CS/OS keyword bias (`quantum`, `page faults`, `deadlocks`); must generalize for non-CS departments; wire `singular_directive_evaluator` into `LOCAL_EVALUATORS` | `test_stage_g2b_bloom_alignment.py` + multi-department tests |
| Assessment Config & Snapshots | `core/generation/assessment_config.py`, `core/contracts/assessment_blueprint.py`, `core/contracts/paper_spec.py`, `core/generation/paper_spec_resolver.py`, `core/config/exam_specs.json` | `bloom_validator.py` | **Adaptation** | Immutable `RuleSnapshot` + 4-tuple `AssessmentConfig` + `PaperSpec` | Fix `dict(resolved_cfg.cognitive_target)` `TypeError` bug (lines 328, 340); unify `exam_specs.json` and `AssessmentRegistry` into one config-driven loader | `test_stage_g2c_assessment_blueprint.py` |

---

### E. Document Extraction, Visuals & Export

| Component | Source Location | Dependencies | Reusability | Reason | Risks | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Document & Figure Contracts | `core/contracts/document_artifact.py` | `PIL`, `hashlib` | **Direct reuse** | Canonical `DocumentArtifact`, `TextBlock`, `FigureArtifact`, `resolve_image_path()`, `validate_physical_image()` | Avoid copying duplicate `DocumentArtifact(dict)` from `gateway.py` | `test_stage_g2d_visual_lifecycle.py` |
| Structured PDF Extractor & Cache | `core/extraction/artifact_cache.py`, `core/extraction/module_segmenter.py` | `pymupdf`, `RapidOCR` | **Adaptation** | Fast PyMuPDF + RapidOCR extraction with SHA-256 caching and 5-module segmentation | Fix multi-figure-per-page caption `break` bug and stale cached image path validation (`TODO` at line 446) | `test_segmenter_resolution.py`, `test_stage_g2d_visual_lifecycle.py` |
| Visual Asset Audit | `core/generation/agents/local_evaluators.py` (`audit_visual_asset`, `verify_exported_docx_visuals`) | `RapidOCR`, `PIL`, `sympy`, `python-docx` | **Direct reuse** | OCR answer-leakage check + SHA-256 physical verification | Handle `Part == "-"` consistently for single-part questions | `test_stage_g6_visual_audit_gate.py` |
| Export Gate & Registry | `core/validation/export_gate.py`, `paper_export_registry.py` | `linter.py`, `math_validator.py` | **Adaptation (Fix Required)** | Fail-closed physical + canonical SHA-256 export integrity | **Fix `ExportGate.evaluate_dict()` line 101** to read `sub_questions` / `subQuestions` / `subquestions` (currently only reads `subquestions`, causing `422 EMPTY_PAPER`) | `test_export_eligibility_enforcement.py`, `test_docx_export_gate_enforcement.py` |
| DOCX & PDF Exporters | `v0_1/docx_export.py`, `v0_1/paper_formatter.py` | `python-docx`, `reportlab`, `latex2mathml`, `PIL` | **Adaptation** | Authentic VTU IAT/SEE headers, 3×4 metadata grid, 6-col question table, CO/Syllabus coverage, 4-part Examiner Answer Key | Normalize camelCase/snake_case keys (`subQuestions`, `mqIndex`, `moduleIndex`, `moduleTitle`); use `validate_physical_image()` instead of silent `except Exception: pass` in PDF image embedding | `test_stage_g4_export_alignment.py`, `test_stage2c_phase3_acceptance_closure.py` |
