# Phase 17N vs. Phase 17G — Controlled Comparison

**Date:** 2026-12-06  
**Provider Pool:** Same configured `PooledAPIClient` (`nvidia_nim`: `nvidia/nemotron-3.5-super-vl-120b-a12b`, `groq`: `openai/gpt-oss-120b`).

---

## 1. Aggregate Metric Comparison (12 Runs vs. 12 Runs)

| Metric | Phase 17G (Baseline) | Phase 17N (Post-17J..17M) | Delta / Observation |
| --- | --- | --- | --- |
| IAT1 Validated Slots (All 3 Subjects) | 83 / 90 (92.2% planned) | 79 / 90 (87.8% planned) | `-4` slots (driven by `BEC714A` IAT1 dropping `30 -> 26`) |
| SEE Validated Slots (All 3 Subjects) | 25 / 30 (83.3% planned) | 27 / 30 (90.0% planned) | `+2` slots (`BEC714A` `8->9`, `BAD402` `8->9`, `BAD601` `9->9`) |
| `BEC714A` IAT1 `OK` Papers | 3 / 3 | 0 / 3 | Regression (`module_1_Q2`, `module_1_Q1`, `module_2_Q3`, `module_4_Q7`) |
| `BAD601` IAT1 Feasible Completion | 26 / 27 (96.3%) | 26 / 27 (96.3%) | `module_3_Q6` passed 3/3; `module_5_Q10` caught `UNSUPPORTED_CLAIM` in r2 |
| `BAD402` IAT1 Feasible Completion | 27 / 27 (100.0%) | 27 / 27 (100.0%) | Stable |
| `BAD402` SEE Feasible Completion | 8 / 9 (88.9%) | 9 / 9 (100.0%) | `module_3_Q5` Bloom failure eliminated |
| `BLOOM_VALIDATION_FAILURE` (All 12 Runs) | 11 rejections (2 blocked SEE slots) | 1 rejection (0 blocked slots) | Major improvement from Workstream C |
| `eval_provenance_contract` | `17C-v1-baseline` (`ev_txt=False`) | `17I-v2-evidence-aware` (`ev_txt=True`) | Full evidence provenance active |
| Solution Truncation Telemetry | Conflated `persisted_solution_len` | Separated `persisted` vs `diagnostic_preview` | Verified on 3 SEE solutions (`pers_trunc=False, prev_trunc=True`) |

---

## 2. Key Takeaway
Workstreams **C** (L3 writing compliance) and **D** (diagnostic solution integrity) produced clean, measurable improvements. Workstream **B** resolved `BEC714A` SEE `module_2_Q4`, though `module_1_Q1` duplicate topic and `module_2_Q3` fragment `"orbital period of satellite 2 is 1"` remain. Workstream **A** eliminated `BAD601` `module_3_Q6` and caught genuine `UNSUPPORTED_CLAIM` defects, but the LLM evaluator in `BEC714A` IAT1 (`module_1_Q2`, `module_4_Q7`) still treated `subpart_topic != parent_topic` as `OFF_TOPIC` despite prompt instructions, and `EvaluationAgent` also exhibited `verdict="pass"` paired with `grounding_status="UNSUPPORTED_CLAIM"` on some passing slots.
