# Phase 17H — Telemetry Integrity Audit

**Date:** 2026-12-06  
**Scope:** Read-only verification of all 12 live diagnostic JSON artifacts (`workspace/runs/paper_*.json`) from Phase 17G.  
**Verdict:** **PASS** — Telemetry is accurate, correlated, secret-redacted, and free of silent data loss across all 12 runs.

---

## 1. Per-Run Telemetry Integrity Matrix

| Course | Exam | `paper_id` | `run_id` | `llm_attempts` / `attempt_record_id`s | `call_id`s (`lcid_ok`) | `candidate_history` | Unknown Provider/Model | `evaluation_provenance` | Diag Bytes (`truncated`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BEC714A | IAT1 | `paper_fad3bf9a6078` | `441da9747be948a88c630745676546ac` | 25 / 25 unique | 24 (`True`) | 22 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 222,841 (`None`) |
| BAD601 | IAT1 | `paper_3df0100ed575` | `f1683fdc12794d36a029f0ab0117b711` | 22 / 22 unique | 19 (`True`) | 18 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 204,008 (`None`) |
| BAD402 | IAT1 | `paper_1ea8cb41fed1` | `2b16d7e319774f9c962025d087ebd46c` | 23 / 23 unique | 21 (`True`) | 20 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 206,371 (`None`) |
| BEC714A | IAT1 | `paper_093d1f6f3fe7` | `7e52aabcc676446485cca22a5e53f0f3` | 26 / 26 unique | 26 (`True`) | 25 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 229,550 (`None`) |
| BAD601 | IAT1 | `paper_e4766956969a` | `ac25ce151d2e4fc6aad7b2f42529017b` | 21 / 21 unique | 20 (`True`) | 19 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 202,107 (`None`) |
| BAD402 | IAT1 | `paper_1cedfe952341` | `13524e6d281f47028830ec1d388181db` | 23 / 23 unique | 20 (`True`) | 18 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 201,146 (`None`) |
| BEC714A | IAT1 | `paper_da967e7e78ec` | `f2030a3ccc0a41b39f638eb37fb7c6b9` | 29 / 29 unique | 29 (`True`) | 28 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 239,598 (`None`) |
| BAD601 | IAT1 | `paper_2e1eca48044e` | `13b59767d9ec477aab6ddbe550b804b2` | 27 / 27 unique | 25 (`True`) | 23 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 215,630 (`None`) |
| BAD402 | IAT1 | `paper_e882577393c0` | `2639a2e1f25b482c958b499432ea11cd` | 25 / 25 unique | 23 (`True`) | 21 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 207,768 (`None`) |
| BEC714A | SEE | `paper_34fc5f8d2adf` | `3b4b4cf9c5ce4a71ae62aa2730325ba9` | 50 / 50 unique | 42 (`True`) | 40 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 315,332 (`None`) |
| BAD601 | SEE | `paper_06845680dece` | `10b2fcfdba1b4c5ea3ddedcf6224834a` | 36 / 36 unique | 32 (`True`) | 31 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 294,622 (`None`) |
| BAD402 | SEE | `paper_5e6c96975c91` | `a89b11391cb44e5eac1df4c1914725ca` | 40 / 40 unique | 36 (`True`) | 34 | 0 / 0 | `17C-v1-baseline` (`ev_txt=False, sol=False`) | 292,506 (`None`) |

## 2. Specific Verification Findings
1. **Provider/Model Identity**: Every `LLMCallEvent` recorded actual pool execution (`nvidia_nim` / `nvidia/nemotron-3.5-super-vl-120b-a12b` and `groq` / `openai/gpt-oss-120b`); zero unknown/defaulted records.
2. **Transport vs. Semantic Retries**: Every HTTP retry (`attempt_number > 1`) retained the parent `call_id` / `logical_call_id` and received a distinct `attempt_record_id`, while semantic candidate retries received separate `candidate_record_id`s and `logical_call_id`s.
3. **Diagnostic Overflow**: All 12 live payloads ranged between `201,146` and `315,332` bytes (under the `524,288` byte ceiling), so no live payload trimming occurred.
4. **Minor Telemetry Usability Finding (Non-Blocking)**: In `WritingAgent._generate_subpart()`, `slot_id` is not passed to `telemetry_call_scope()` (only `question_label` = `"a"`, `"b"`, `"c"` is passed). While chronological ordering still allows unambiguous reconstruction, passing `slot_id=plan.slot_id` into `_generate_subpart` / `telemetry_call_scope` in a future cleanup will make per-slot filtering direct.
