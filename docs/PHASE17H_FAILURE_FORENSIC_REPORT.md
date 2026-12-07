# Phase 17H — Failure Forensic Report

**Date:** 2026-12-06  
**Scope:** Strictly read-only forensic investigation of all 12 live generation runs from Phase 17G.  
**Final Decision:** **ACCEPT** (Observability and generation evidence are sufficiently trustworthy; every failure root cause is reconstructed with exact artifact and source-code citations.)

---

## 1. Investigation Target 1 — `BEC714A` SEE `module_2_Q4` (`DUPLICATE_QUESTION`)
- **Artifact:** `workspace/runs/paper_34fc5f8d2adf.json` (`run_id`: `3b4b4cf9c5ce4a71ae62aa2730325ba9`)
- **Reconstructed Chain:**
  1. **Planning (`PlanningAgent`):** Assigned a raw sentence fragment as the slot topic (`"If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore"`) and assigned the **exact same 3 evidence blocks** (`tb_320`, `tb_328`, `tb_329` on page 22) to all 3 subparts (`a`, `b`, `c`).
  2. **Writing (`WritingAgent`):** Subpart `(a)` generated `"With reference to the given diagram, determine the eccentricity of Satellite-A's elliptical orbit using the supplied semi-major axis..."`. Subpart `(b)` then attempted:
     - Attempt 1: `"Determine the eccentricity of an Earth-centred elliptical orbit whose semi-major axis is 2..."` → Rejected: `DUPLICATE_QUESTION` (against sibling `(a)`).
     - Attempt 2: `"Consider an Earth-centred elliptical orbit with semi-major axis 25 000 km and pe..."` → Rejected: `BLOOM_VALIDATION_FAILURE`.
     - Attempt 3: `"Determine the eccentricity of an Earth-centred elliptical orbit whose semi-major axis is 2..."` → Rejected: `DUPLICATE_QUESTION`.
- **Classification:** `PLANNING_EXTRACTION` + `EVIDENCE_SELECTION` (upstream cause) → `DUPLICATE_DETECTION` (justified rejection).
- **Conclusion:** The duplicate rejection was **semantically justified** — `(b)` duplicated `(a)`. The upstream defect is `PlanningAgent` giving all 3 SEE subparts identical evidence and a sentence-fragment topic.

---

## 2. Investigation Target 2 — `BEC714A` SEE `module_3_Q5` (`BLOOM_VALIDATION_FAILURE`)
- **Artifact:** `workspace/runs/paper_34fc5f8d2adf.json` (`run_id`: `3b4b4cf9c5ce4a71ae62aa2730325ba9`)
- **Reconstructed Chain:**
  1. **Planning:** Subpart `(b)` (6 marks, `L3`, `CO3`) received `tb_696` (`"The point of application of this thrust and its direction are shown in Figure 3.15."`), `tb_699` (`"Problem 3.4 A certain satellite is moving in an elliptical orbit..."`), `tb_697` (heading).
  2. **Writing:** Across 3 attempts, the LLM opened subpart `(b)` with:
     - Attempt 1: `"A satellite moves in an elliptical orbit with apogee and perigee distances of 15..."` → `Opening verb 'a' maps to UNKNOWN, expected L3`.
     - Attempt 2: `"Consider a satellite in an elliptical Earth orbit with apogee distance 15 000 km..."` → `Opening verb 'consider' maps to UNKNOWN, expected L3`.
     - Attempt 3: `"A satellite in an elliptical Earth orbit has an apogee distance of 15 000 km and..."` → `Opening verb 'a' maps to UNKNOWN, expected L3`.
- **Classification:** `WRITING_GENERATION` + `BLOOM_VALIDATION` (`backend/bloom/validator.py:121`, `is_exact_slot_compliant`).
- **Conclusion:** **Confirmed:** The LLM repeatedly copied textbook problem-preamble phrasing (`"A satellite..."`, `"Consider a..."`) instead of starting with an imperative L3 action verb (`Calculate`, `Compute`, `Determine`). The validator enforced the contract as designed; the defect is LLM non-compliance with imperative opening constraints when primed by textbook problem stems.

---

## 3. Investigation Target 3 — `BAD402` SEE `module_3_Q5` (`BLOOM_VALIDATION_FAILURE`)
- **Artifact:** `workspace/runs/paper_5e6c96975c91.json` (`run_id`: `a89b11391cb44e5eac1df4c1914725ca`)
- **Reconstructed Chain:**
  1. **Planning:** Subpart `(b)` (6 marks, `L3`, `CO3`, topic `"Agents and environment"`) received `tb_100`, `tb_101`, `tb_103` (vacuum-cleaner agent percept-action table).
  2. **Writing:** Across 3 attempts, the LLM opened subpart `(b)` with scenario preambles:
     - Attempt 1: `"Consider a two-room vacuum-cleaner agent with rooms A and B..."` → `Opening verb 'consider' maps to UNKNOWN, expected L3`.
     - Attempt 2: `"Given a vacuum-cleaner agent with two locations A and B..."` → `Opening verb 'given' maps to UNKNOWN, expected L3`.
     - Attempt 3: `"Consider a two-room vacuum world with rooms A and B..."` → `Opening verb 'consider' maps to UNKNOWN, expected L3`.
- **Classification:** `WRITING_GENERATION` + `BLOOM_VALIDATION` (`backend/bloom/validator.py:121`).
- **Conclusion:** Same confirmed pattern as `BEC714A` `module_3_Q5`: scenario-first preambles (`"Consider..."`, `"Given..."`) failed `is_exact_slot_compliant()`, which requires an opening L3 verb.

---

## 4. Investigation Target 4 — `BAD601` IAT1 `module_3_Q6` (`OFF_TOPIC` → `LLM_REPAIR_FAILED`)
- **Artifact:** `workspace/runs/paper_2e1eca48044e.json` (`run_id`: `13b59767d9ec477aab6ddbe550b804b2`)
- **Reconstructed Chain:**
  1. **Planning:** Subpart `(a)` topic = `"Shallow Learning involves architectures with one or two hidden layers..."` (`tb_93`, `tb_95`, `tb_107`); Subpart `(b)` topic = `"Deep learning refers to the architectures which contain multiple \nhidden layer"` (`tb_95`, `tb_121`, `tb_102`).
  2. **Writing:** Both `(a)` and `(b)` passed local validation cleanly and were grounded in their respective evidence blocks.
  3. **Evaluation (`EvaluationAgent`):** With `evidence_text_supplied=False` (`contract_version="17C-v1-baseline"`), the batch evaluator flagged `module_3_Q6` as `OFF_TOPIC`, stating: *"Subpart (b) topic is 'Deep learning refers to the architectures which contain multiple hidden layer', which is not aligned with the parent topic 'Shallow Learning involves architectures with one or two hidden layers'."*
  4. **Refinement (`RefinementAgent._repair_question`, `backend/agents/refinement_agent.py:66`):** Executed 2 LLM attempts (`nvidia_nim_1` 4193ms HTTP 200; `nvidia_nim_2` 4028ms HTTP 200). Both returned JSON that failed `SCHEMA_VALIDATION_FAILURE` inside `_repair_question()`, leaving `module_3_Q6` unresolved (`LLM_REPAIR_FAILED`).
- **Classification:** `EVALUATION_FALSE_POSITIVE` (root trigger) + `REFINEMENT_FAILURE` (secondary failure to recover).
- **Conclusion:** **Confirmed:** `EvaluationAgent` produced a false-positive `OFF_TOPIC` verdict because it lacked source evidence (`evidence_text_supplied=False`) and penalized subpart `(b)` for covering Deep Learning when `parent_topic` was Shallow Learning. `RefinementAgent` then failed both repair attempts on `SCHEMA_VALIDATION_FAILURE`.

---

## 5. Investigation Target 5 — Solution-Truncation Cases (All 3 Cases)
- **Cases:**
  1. `paper_093d1f6f3fe7` (`BEC714A` IAT1 r2) `module_5_Q10` `(b)`: `original_solution_len=1248`, `persisted_solution_len=1214`
  2. `paper_34fc5f8d2adf` (`BEC714A` SEE) `module_5_Q10` `(a)`: `original_solution_len=1858`, `persisted_solution_len=1214`
  3. `paper_34fc5f8d2adf` (`BEC714A` SEE) `module_5_Q10` `(b)`: `original_solution_len=1438`, `persisted_solution_len=1214`
- **Classification:** `DIAGNOSTIC_TRUNCATION` (NOT `SOLUTION_INCOMPLETE`).
- **Conclusion:** All 3 solutions were complete in generation (`1248`–`1858` chars) and were truncated solely at `DEFAULT_MAX_STR_LEN = 1200` (+ `...[TRUNCATED]`) by `_serialize_questions_bounded()` in `backend/diagnostics/run_diagnostics.py`.

---

## 6. Investigation Target 6 — Recurring `INSUFFICIENT_L3_EVIDENCE` Slots
- **Cases:** `BAD601` `module_3_Q5` (4/4 runs) and `BAD402` `module_2_Q4` (4/4 runs).
- **Classification:** `SOURCE_FEASIBILITY`.
- **Conclusion:** Confirmed deterministic pre-generation feasibility blocks matching the Phase 16F cohort (`PlanningAgent` found insufficient L3 procedural/quantitative evidence in those specific modules).

---

## 7. Answers to Required Questions
1. **Infeasible slots supported?** Yes — `BAD601` `module_3_Q5` and `BAD402` `module_2_Q4` are genuinely unsupported by L3 evidence in those modules.
2. **Bloom failures genuine or lexical-validator limitations?** The validator (`is_exact_slot_compliant`) worked as specified (requiring an opening Bloom verb), while the LLM repeatedly wrote scenario-first preambles (`"A satellite..."`, `"Consider..."`, `"Given..."`) instead of imperative openings.
3. **Duplicate rejections justified?** Yes — `BEC714A` SEE `module_2_Q4` `(b)` genuinely duplicated `(a)`, caused upstream by `PlanningAgent` giving all 3 subparts identical evidence.
4. **Why did refinement fail?** `RefinementAgent` received HTTP 200 responses on both attempts (`nvidia_nim_1`, `nvidia_nim_2`) that failed `SCHEMA_VALIDATION_FAILURE` (it lacks scheme normalization and inter-attempt `validation_feedback`).
5. **Truncated solutions incomplete or diagnostic-only?** Diagnostic-only (`DIAGNOSTIC_TRUNCATION`).
6. **Provider/model telemetry matches execution?** Yes — 12/12 runs verified (`nvidia_nim` & `groq`, zero unknown records).
7. **Diagnostic trimming preserved critical evidence?** Yes — all 12 runs fit under `512 KiB` (`201–315 KiB`), and `>512 KiB` retention is verified in controlled tests.
