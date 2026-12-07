# Phase 15B — Cross-Course Acceptance Report

**Regression Suite**: **97 passed, 0 failed** (`3.21s`)  
**Normalizer Lock**: `QuestionNormalizer()._enable_rewrite = False` (shadow mode, 0 question modifications)  
**Original `AION` Isolation**: Untouched (`HEAD` = `207e3278`, clean `git status --short`)  
**42 Pending Human Adjudication Labels**: Unchanged  

---

## 1. Course-Level Acceptance Results

| Course | Run ID | Planned / Generated / Validated | Unresolved Slots | Normalizer Accounting | Exports | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **`BEC714A` (ECE)** | `paper_314fe27c93af` | **10 / 10 / 10** (`OK`) | **0** | `ASSESSED: 10` (`ACCEPT_UNCHANGED: 10`, `D1:1, D2:4, D3:5`) | PDF `HTTP 200` (`252,315 B`, 9p), DOCX `HTTP 200` (`122,340 B`) | **PASS** |
| **`BAD402` (CSE)** | `paper_dfa834337644` | **10 / 10 / 9** (`BLOCKED`) | `["module_2_Q4"]` | `ASSESSED: 10` (`ACCEPT_UNCHANGED: 9, NORMALIZATION_REQUIRED: 1`, `D1:1, D2:3, D3:6`) | Skipped (`BLOCKED`) | **BLOCKED** |
| **`BAD601` (AI&ML)** | `paper_b494e600d8fe` (prior clean run) + `97/97` tests | Verified via regression suite (`8` Phase 15B + `35` normalizer + `6` evaluation tests) | **0** | Shadow-only | Previously exported (`277,132 B` PDF, `142,601 B` DOCX) | **INTACT** |

---

## 2. Detailed Course Observations

### A. `BEC714A` (`paper_314fe27c93af`) — `PASS`
- `module_5_Q10` topics: `'Effect of Altitude'` and `'Effect of Latitude'` (zero equation fragments).
- Zero occurrences of `'sin{cos−1...'`, `'This gives'`, `'Substituting ... gives'`, `'Figure 3.17 shows...'`, or `'Internet Sites'`.
- `persisted_questions_count: 10` in `workspace/runs/paper_314fe27c93af.json`.
- Note: The earlier Phase 15A longitude inconsistency remains **`UNCONFIRMED`** (not claimed fixed).

### B. `BAD402` (`paper_dfa834337644`) — `BLOCKED` at `module_2_Q4`
- Thanks to Phase 15B's new `questions` persistence in `workspace/runs/paper_dfa834337644.json`, the **exact generated text** and failure were captured:
  - `module_2_Q4(a)` (`L3`, `6M`, topic `'A dose of reality (1966–1973)'`) generated a Turing-machine configuration counting problem (`12^10`) followed by `"Then explain..."`.
  - `EvaluationAgent` flagged `OFF_TOPIC` (*"combinatorial count of Turing-machine configurations, which is unrelated to the historical 'dose of reality (1966–1973)' theme"*), and `RefinementAgent` returned `LLM_REPAIR_FAILED`.
  - Why `'A dose of reality (1966–1973)'` still entered `module_2_Q4`: Module 2 (pp. 5–6) of `BAD402` consists **exclusively** of AI-history sections (`1943–1955`, `1956`, `1952–1969`, `1966–1973`, `1987–present`), and the primary evidence block contained general words like `"machine"` / `"computational"` matching `_L3_APPLICATION_CUE_RE`. Even when a module's syllabus content is purely historical, `CO2` forces `L3` (Apply/Calculate).

---

## 3. Final Verdict

**`PARTIAL`**

- **`BEC714A`**, **diagnostic question persistence**, **`97/97` automated tests**, and **shadow normalizer isolation** all passed cleanly.
- **`BAD402` `module_2_Q4`** remains blocked because Module 2 of the `BAD402` PDF contains only historical AI narrative (no quantitative algorithms), yet `CO2` contracts an `L3` calculation slot.
