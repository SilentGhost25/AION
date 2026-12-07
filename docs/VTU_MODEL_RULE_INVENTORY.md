# Existing Model Rule Inventory (`AION_API_SIDE_APP`)

**Date:** 2026-12-07  
**Phase:** `VTU-COMPLIANCE-01` (Read-Only Source Inspection)  
**Preserved Baseline:**
- `backend/assessment/blueprints/vtu_2022_nep.json` SHA-256: `D960B4EDB030AE67F52EA884D090C91FC59CF3227B9A402F51F4716EDCFE7EF1`
- `backend/bloom/validator.py` SHA-256: `53F549692991FB2A103F821B7B8CE0D223BF2C1F3CBF93643555868587AE34DB`
- `backend/agents/contracts.py` SHA-256: `B74374B83ADB69614D4088373DB1093064AD1EA0BD1052639D9CBE3DB29FAC9D`
- Test Baseline: `167 passed in 17.21s`; Original `AION` clean at `207e3278`.
- Representative Exports: `workspace/generated_papers/paper_fc1799ff33a3_BEC714A_IAT1.docx` & `.pdf`.

---

## 1. Component-by-Component Rules

| Component & Location | Rule / Assumption | Enforcement Type | VTU Backing |
| :--- | :--- | :--- | :--- |
| `backend/assessment/blueprints/vtu_2022_nep.json` | `SEE`: 5 modules × 2 Qs × 20M = 100M, 3 Hours, max 3 subparts, partitions `[8,6,6]`, `[6,8,6]`, `[6,6,8]`, `[10,10]`, `[7,7,6]`, `[20]`. | Configuration-driven (`AssessmentRegistry`) | Matches `22OB 4.5.1` |
| `backend/assessment/blueprints/vtu_2022_nep.json` | `IAT1`/`IAT2`: 5 modules × 2 Qs × 10M = 50M, 90 Minutes, max 2 subparts, partitions `[6,4]`, `[4,6]`, `[5,5]`, `[7,3]`, `[3,7]`, `[10]`. | Configuration-driven (`AssessmentRegistry`) | Institutional 50M format (scaled 50 -> 25) |
| `backend/assessment/registry.py:78-80` | Aliases `IA`, `IAT`, `IAT-1`, `CIE`, `MID` -> `IAT1`. | Hard-coded | Local convenience alias |
| `backend/agents/contracts.py:9-15` | `CO_BLOOM_BANDS`: `CO1:(L1,L2)`, `CO2:(L2,L3)`, `CO3:(L3,L4)`, `CO4:(L4,L5)`, `CO5:(L5,L6)`. | Hard-coded (`PlanningAgent`) | **Local assumption** (not universal VTU) |
| `backend/agents/planning_agent.py` | 1:1 `mod_idx -> CO` (`CO1..CO5`), `q_bloom = band[q_in_mod]`; L3 requires `_supports_l3_application()` else `planning_insufficient=True` (fail-closed); at most 1 visual per module; distinct subpart topics when available. | Hard-coded + Deterministic | Fail-closed grounding is sound; fixed CO->Bloom is a local assumption |
| `backend/agents/writing_agent.py` | Concise 2–4 line rigor (30–60 words prompt target, `>110` words rejected as `TOO_LENGTHY`); single directive; no textbook tags (`Figure 3.1`, `Problem 2.15`); no formula giveaways; verb-first L3 framing; same-module topic fallback on `DUPLICATE_QUESTION` / `COGNITIVE_DEMAND_MISMATCH`. | Prompt + Validator-enforced | Aligned with `7.1.2` clarity; word cap is local |
| `backend/bloom/validator.py:121-218` | `is_exact_slot_compliant()` checks `first_meaningful_word(text)` against `BLOOM_VERB_LEVEL_MAP`; `validate_singular_directive()` rejects `apply X to Y` / `verb1 and verb2`; `evaluate_cognitive_demand()` checks L3–L6 structural cues; `check_vtu_question_hygiene()` rejects calendar-year subtraction. | Validator-enforced (Deterministic) | Stricter than VTU (VTU allows non-imperative openings like `"Consider..."`) |
| `backend/agents/evaluation_agent.py` | Local deterministic re-check + batch LLM audit (`17I-v2-evidence-aware`) with isolated subpart `evidence_texts` (3 × 280 chars) and 5-state `grounding_status`. | Evaluator-enforced (Local + LLM) | Aligned with grounding & defect-free checks |
| `backend/agents/refinement_agent.py` | Max 2 LLM repair attempts preserving marks, labels, Bloom, topics, and visual state; normalizes `marking_scheme` and passes attempt-1 feedback to attempt-2. | Evaluator/Validator-enforced | Local recovery mechanism |
| `backend/agents/checking_agent.py` | Enforces completeness (all planned slots present, non-unresolved), marks sum, visual asset SHA-256 integrity, and `audit_paper_duplicates`. | Hard-coded (Fail-closed) | Aligned with structural integrity |
| `backend/agents/dedup.py` | Jaccard similarity thresholds: `0.58` sibling, `0.73` paper-wide. | Hard-coded | Local anti-duplication guard |
| `backend/agents/question_normalizer.py` | Shadow assessment mode (`_enable_rewrite = False`). | Configuration/Default | Disabled by invariant |
