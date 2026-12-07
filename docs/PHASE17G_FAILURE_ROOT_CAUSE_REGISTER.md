# Phase 17G — Failure Root-Cause Register

**Date:** 2026-12-06  
**Scope:** All non-OK outcomes and infrastructure/export failures observed across the 12 live Phase 17G runs.

---

| ID | Course / Exam | Run (`paper_id`) | Slot / Component | Observed Failure / Code | Origin Stage | Root Cause Classification | Evidence & Telemetry Trace |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RC-01 | BAD601 / IAT1 & SEE | `paper_3df0100ed575`, `paper_e4766956969a`, `paper_2e1eca48044e`, `paper_06845680dece` | `module_3_Q5` | `INSUFFICIENT_L3_EVIDENCE` | Planning (`PlanningAgent`) | **Source Feasibility Limitation** (Expected fail-closed behavior) | Pre-run feasibility check confirmed Module 3 lacks sufficient L3 procedural/quantitative evidence; 0 LLM calls wasted on `module_3_Q5`. |
| RC-02 | BAD402 / IAT1 & SEE | `paper_1ea8cb41fed1`, `paper_1cedfe952341`, `paper_e882577393c0`, `paper_5e6c96975c91` | `module_2_Q4` | `INSUFFICIENT_L3_EVIDENCE` | Planning (`PlanningAgent`) | **Source Feasibility Limitation** (Expected fail-closed behavior) | Pre-run feasibility check confirmed Module 2 lacks sufficient L3 procedural/quantitative evidence; 0 LLM calls wasted on `module_2_Q4`. |
| RC-03 | BAD601 / IAT1 (r3) | `paper_2e1eca48044e` | `module_3_Q6` | `OFF_TOPIC` → `LLM_REPAIR_FAILED` | Evaluation + Refinement | **Evaluation/Refinement Defect** (Evidence-blind `EvaluationAgent` + repair validation failure) | `EvaluationAgent` (`17C-v1-baseline`, `evidence_text_supplied=False`) flagged `OFF_TOPIC`; `RefinementAgent` attempted repair and failed validation (`candidate_history` recorded rejection). |
| RC-04 | BEC714A / SEE | `paper_34fc5f8d2adf` | `module_2_Q4` (b) | `DUPLICATE_QUESTION` | Planning / Writing | **Topic Extraction + Duplicate Pressure** | `PlanningAgent` assigned a sentence-fragment topic (`'If the semi-major axis is 25 000 km...'`); `WritingAgent` exhausted 3 attempts hitting `DUPLICATE_QUESTION` (`candidate_history` shows 3 rejected candidates). |
| RC-05 | BEC714A / SEE | `paper_34fc5f8d2adf` | `module_3_Q5` (b) | `BLOOM_VALIDATION_FAILURE` | Writing (`WritingAgent`) | **LLM Directive Compliance Failure** | Model opened subpart (b) with `'a'` (`UNKNOWN` Bloom verb instead of L3) across 3 attempts (`candidate_history` shows all 3 rejections). |
| RC-06 | BAD402 / SEE | `paper_5e6c96975c91` | `module_3_Q5` (b) | `BLOOM_VALIDATION_FAILURE` | Writing (`WritingAgent`) | **LLM Directive Compliance Failure** | Model opened subpart (b) with `'consider'` (`UNKNOWN` Bloom verb instead of L3) across 3 attempts (`candidate_history` shows rejections). |
| RC-07 | BEC714A / IAT1 | `paper_fad3bf9a6078`, `paper_093d1f6f3fe7`, `paper_da967e7e78ec` | `/api/export/pdf` | HTTP non-200 (`pdf_export_ok=False`) | Export Environment | **Local PDF/LaTeX Environment** (`docx_export_ok=True`) | Same eligible papers exported cleanly via `/api/export/docx` (`200 OK`); PDF export failure is isolated to local PDF rendering environment, not paper generation or telemetry. |
