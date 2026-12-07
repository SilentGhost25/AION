# AION API Edition — Architecture (`Phase B`)

## 1. Design Principles
1. **API-Only Execution:** All LLM and VLM calls go through a single configured external OpenAI-compatible API provider (`API_BASE_URL`, `API_KEY`, `API_MODEL`, `API_VLM_MODEL`). Zero Ollama, zero vLLM, zero local fallback, zero silent fake responses.
2. **Department-Independent Core:** Assessment structure (schemes, exam types, marks splits, CO-Bloom bands) is separated into JSON/typed config (`backend/assessment/`), while subject knowledge comes strictly from the user's uploaded syllabus/notes PDF/DOCX/TXT.
3. **Preserved 5-Agent Pipeline:** Retains AION's proven `PlanningAgent → WritingAgent → EvaluationAgent → RefinementAgent → CheckingAgent` contract chain without `pipeline_bridge.py` legacy shims.
4. **Canonical Unified Paper Schema:** Eliminates the `subQuestions` vs `sub_questions` vs `subquestions` split-brain by standardizing one canonical internal model and a single serializer/validator pair shared by `/api/v3/generate`, `ExportGate`, `/api/export/docx`, and `/api/download/pdf`.

---

## 2. Target Directory Structure

```text
AION_API_SIDE_APP/
├── .env.example
├── README.md
├── docs/
│   ├── EXTRACTION_MANIFEST.md
│   └── ARCHITECTURE.md
├── frontend/                     # Extracted from AION frontend/artifacts/qp-generator
│   ├── package.json
│   └── src/
│       ├── pages/Wizard.tsx
│       └── components/
│           ├── MathText.tsx
│           ├── QuestionRenderer.tsx
│           └── wizard/ (Step1ConfigAndUpload.tsx, Step2Preview.tsx)
├── backend/
│   ├── app.py                    # Clean Flask API (/api/health, /api/upload, /api/generate, /api/regenerate-slot, /api/export/docx, /api/download/pdf)
│   ├── llm/
│   │   └── api_client.py         # Single-provider OpenAI-compatible LLM/VLM client (timeout, bounded retries, rate-limit handling, no local fallback)
│   ├── extraction/
│   │   ├── artifact.py           # Canonical DocumentArtifact, FigureArtifact, validate_physical_image
│   │   ├── extractor.py          # PyMuPDF + RapidOCR structured extractor + SHA-256 cache
│   │   └── segmenter.py          # ModuleSegmenter (5-module / N-module segmentation)
│   ├── assessment/
│   │   ├── registry.py           # Config-driven AssessmentRegistry + fixed RuleSnapshot
│   │   └── blueprints/           # VTU_2022_NEP (IAT1, IAT2, SEE 100M, AEC) JSON blueprints
│   ├── bloom/
│   │   └── validator.py          # Universal BLOOM_VERB_LEVEL_MAP + department-neutral cognitive demand checks
│   ├── visuals/
│   │   └── audit.py              # Stage A/B OCR + SymPy leakage + SHA-256 verification
│   ├── agents/
│   │   ├── base.py
│   │   ├── contracts.py          # QuestionPlan, SubPartPlan, GeneratedQuestion, SubPart, AuditReport, QAReport
│   │   ├── planning_agent.py
│   │   ├── writing_agent.py
│   │   ├── evaluation_agent.py
│   │   ├── refinement_agent.py
│   │   ├── checking_agent.py
│   │   └── orchestrator.py       # 5-agent sequential runner + slot completeness ledger
│   └── export/
│       ├── export_gate.py        # Fixed canonical schema + SHA-256 digest verification
│       ├── docx_exporter.py      # VTU DOCX renderer
│       └── pdf_exporter.py       # VTU ReportLab PDF renderer
└── tests/
```

---

## 3. Key Differences from Original AION

| Area | Original AION | `AION_API_SIDE_APP` |
| :--- | :--- | :--- |
| **Inference** | Hybrid `SmartLLMCallerAdapter` + `RobustLLMCaller` + Ollama/vLLM probes + local fallback | Single `APIClient` with explicit timeouts, bounded retries, and fail-fast `CALLER_TIMEOUT` / `CALLER_ERROR` reporting |
| **Legacy Bridge** | 3,540-line `pipeline_bridge.py` + `v0_1/main.py` | Direct `AgentOrchestrator.run()` returning typed `OrchestratorResult` |
| **Frontend** | Dual apps (`frontend/src` portal + `frontend/artifacts/qp-generator`) | Single `@workspace/qp-generator` app with SEE 20M splits, department/scheme inputs, slot regeneration, and backend PDF export |
| **Config & Bloom** | `AssessmentRegistry.freeze()` at import + CS-biased `L3`/`L4` keywords in `local_evaluators.py` | JSON-loaded schemes/blueprints + domain-neutral L1–L6 cognitive demand rules + fixed `RuleSnapshot` |
| **Export Schema** | `subQuestions` vs `sub_questions` vs `subquestions` mismatch (`422 EMPTY_PAPER`) | Unified canonical schema across generation, `ExportGate`, DOCX, and PDF |
