# Phase 15C — BAD402 Controlled Acceptance Report

**Run ID**: `paper_da30308b264f` (`workspace/runs/paper_da30308b264f.json`)  
**Questions SHA-256**: `933d699799ba84e757e333e3889b5fc5d26d37679d0e0581fee326aea5fac179`  
**Regression Suite**: **105 passed, 0 failed** (`2.52s`)  
**Normalizer Lock**: `QuestionNormalizer()._enable_rewrite = False` (shadow mode)  
**Original `AION` Isolation**: Untouched (`HEAD` = `207e3278`, clean `git status --short`)  
**42 Pending Human Labels**: Unchanged  

---

## 1. Slot-Level Generation Results (`paper_da30308b264f`)

| Metric | Result |
| --- | --- |
| Planned Slots | **10 / 10** (`CO1`–`CO5`, Bloom `L1`–`L6` preserved — zero downgrades) |
| Generated / Validated Slots | **8 / 8** (`module_1_Q1`, `Q2`, `module_2_Q3`, `module_3_Q6`, `module_4_Q7`, `Q8`, `module_5_Q9`, `Q10`) |
| Fail-Closed Planning Insufficiency | **`module_2_Q4` (`CO2`, `L3`)** and **`module_3_Q5` (`CO3`, `L3`)** (`INSUFFICIENT_L3_EVIDENCE` — `0` LLM calls wasted, `0` Turing-machine/binary-encoding hallucinations generated) |
| Normalizer Accounting | `planned: 10`, `assessed: 8`, `by_accounting_status: {"ASSESSED": 8, "GENERATION_FAILED": 2}`, `by_status: {"ACCEPT_UNCHANGED": 8}`, `by_original_difficulty: {"D1": 1, "D2": 2, "D3": 5}` |
| Paper Status & ExportGate | **`BLOCKED`** (`export_eligible: False`, `blocked_reasons: ["WRITING_FAILURES", "MISSING_EXPECTED_SLOT:module_2_Q4", "MISSING_EXPECTED_SLOT:module_3_Q5"]`) |

---

## 2. Source / Blueprint Feasibility Limitation
This `BAD402` PDF (`workspace/uploads/f7b048af-851/original.pdf`, 16 pages) covers only introductory AI history (Module 2, pp. 4–7) and conceptual agent definitions (Module 3). Under the VTU `CO2`/`CO3` blueprint contract mandating **`L3` (Apply/Calculate)** for `module_2_Q4` and `module_3_Q5`, the source material lacks procedural or quantitative application evidence.

Per Phase 15C requirements, the system now **fails closed honestly** rather than manufacturing unsupported `12^10` Turing-machine or `2^7 = 128` binary-encoding calculations. Resolving `BAD402` exportability requires either richer `BAD402` syllabus material covering actual search/problem-solving algorithms in Modules 2–3, or a separately authorized blueprint adjustment.

---

## 3. Final Verdict

**`BLOCKED`** *(Source/Blueprint Feasibility Limitation — Fail-Closed L3 Sufficiency Verified)*
