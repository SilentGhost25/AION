# VTU Rule Reconciliation Report (`VTU-COMPLIANCE-01`)

**Date:** 2026-12-07  
**Scope:** Strictly read-only reconciliation between official VTU 2022 Regulations, autonomous-college guidelines, official model papers, and `AION_API_SIDE_APP` source code. Zero production code modified.

---

## 1. Executive Reconciliation Summary
- **SEE Structure (`22OB 4.5.1`):** `MATCH` on duration (3 Hours), raw marks (100), question count (10 × 20M), module pairing (5 × 2), and max subparts (3). `PARTIAL` on mixed-topic enforcement (handled heuristically in `PlanningAgent`, not verified in `CheckingAgent`).
- **IAT Format (`22OB 4.2` + Institutional Policy):** The current 50-mark `IAT1`/`IAT2` blueprint (`vtu_2022_nep.json`) is **confirmed as the approved institutional format** (50 raw marks scaled 50 → 25). It is **not** flagged as a defect; only explicit metadata distinguishing raw (50) vs. scaled (25) contribution is missing.
- **Integrated Lab (`22OB 4.5.2`) & 1-Credit MCQ (`22OB 4.5.3`):** `MISSING` from `AssessmentRegistry` and `PlanningAgent`; must only be applied when `course_type` metadata establishes applicability.

---

## 2. Forensic Trace: `BAD601` `module_3_Q5` & `BAD402` `module_2_Q4` (Safeguard 2)
Tracing the exact persisted plans in `workspace/runs/paper_3df0100ed575.json` (`BAD601`) and `workspace/runs/paper_1ea8cb41fed1.json` (`BAD402`):
1. **`BAD601` `module_3_Q5`:** Assigned `CO = CO3`; `CO_BLOOM_BANDS["CO3"] = ("L3", "L4")`; `q_in_mod = 0` selected `L3`; topic `'Shallow Learning'`. **Root cause of block:** `PlanningAgent._supports_l3_application()` found **zero** topics in Module 3 with quantitative equations or multi-step procedural evidence — i.e., a genuine **source-feasibility insufficiency** for L3 in that PDF, **not** merely `CO_BLOOM_BANDS`.
2. **`BAD402` `module_2_Q4`:** Assigned `CO = CO2`; `CO_BLOOM_BANDS["CO2"] = ("L2", "L3")`; `q_in_mod = 1` selected `L3`; topic `'birth of artificial intelligence (1956)'`. **Root cause of block:** Module 2 of that PDF contained historical narrative rather than L3 procedural/quantitative material — again a **source-feasibility insufficiency** for L3.
- **Conclusion:** We **do not** attribute these two blocks to `CO_BLOOM_BANDS` alone, and we **do not** recommend downgrading Bloom demand merely to force feasibility.

---

## 3. CO–Bloom Assumption & Imperative-Opening Audit (Safeguards 3 & 4)
- **Fixed `CO_BLOOM_BANDS` (`contracts.py:9-15`):** Confirmed to be a **local implementation assumption**, not a VTU 2022 statutory requirement (official VTU model papers such as `BCS403` include `CO4`/`CO5` questions at `L2`/`L3`). Needs syllabus-CO verification in **`VTU-CO-BLOOM-02`**.
- **Imperative-Opening Validation (`validator.py:121-132`):** `is_exact_slot_compliant()` rejects valid VTU scenario-first stems (e.g., `"Consider..."`) based solely on `first_meaningful_word()`, separate from `evaluate_cognitive_demand()`. We **do not** recommend removing imperative validation wholesale; instead, `VTU-STYLE-04` should separate opening-verb checks from task-level cognitive demand.
