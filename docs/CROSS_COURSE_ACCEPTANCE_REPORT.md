# Cross-Course Regression Acceptance Report (`BEC714A`, `BAD402`, `BAD601`)

**Mode**: Shadow Normalizer (`enable_rewrite=False`), Fail-Closed `CheckingAgent` & `ExportGate`  
**Original `AION` Isolation**: Untouched (`HEAD` = `207e3278`, clean `git status --short`)

---

## 1. Cross-Course Summary Table

| Course (Dept) | Paper ID | Planned / Generated / Validated | Normalizer Accounting (`mode=shadow`) | Unresolved Slots | PDF Export | DOCX Export | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `BAD402` (CSE) | `paper_150099d702b1` | **10 / 10 / 10** | `ASSESSED: 10` (`ACCEPT_UNCHANGED: 10`; `D1:1, D2:4, D3:5`) | **0** | `HTTP 200` (`362,712 B`, 8p) | `HTTP 200` (`190,137 B`) | **PASSED** |
| `BEC714A` (ECE) | `paper_bdf67eeb45e7` | **10 / 10 / 10** | `ASSESSED: 10` (`ACCEPT_UNCHANGED: 10`; `D1:1, D2:4, D3:5`) | **0** | `HTTP 200` (`242,833 B`, 8p) | `HTTP 200` (`121,796 B`) | **PASSED** |
| `BAD601` (AI&ML) | `paper_0b7a248a41bd` | **10 / 10 / 9** | `ASSESSED: 10` (`ACCEPT_UNCHANGED: 10`; `D1:1, D2:4, D3:5`) | `["module_5_Q10"]` | `SKIPPED (BLOCKED)` | `SKIPPED (BLOCKED)` | **BLOCKED (9/10)** |

---

## 2. `BEC714A` (ECE) Acceptance Details — `paper_bdf67eeb45e7`
- **Status**: `OK` (`export_eligible: true`, `0` unresolved slots, `0` writing failures).
- **Normalizer**: `10/10` `ASSESSED` (`ACCEPT_UNCHANGED: 10`, `0.004s`, `0` LLM calls, `questions_sha256: f31e6f1a9d68fa9f034daf97da374ee59e922773a7654b8906d188bd651134ff`).
- **Exports**:
  - `CrossCourse_BEC714A_paper_bdf67eeb45e7.pdf`: `242,833` bytes, `8` pages, `22,816` text chars.
  - `CrossCourse_BEC714A_paper_bdf67eeb45e7.docx`: `121,796` bytes, `1` table, `1` paragraph.
- **Diagnostic Trace**: `workspace/runs/paper_bdf67eeb45e7.json`.

---

## 3. `BAD601` (AI&ML) Failure Trace — `paper_0b7a248a41bd`
- **Status**: `BLOCKED` (`9/10` validated, `UNRESOLVED_SLOT:module_5_Q10`).
- **Exact Captured Root Cause (`workspace/runs/paper_0b7a248a41bd.json`)**:
  - `EvaluationAgent` verdict for `module_5_Q10`: `reason_code: "OFF_TOPIC"`, `detail: "Topic fields are malformed sentence fragments rather than valid academic topics."`
  - `RefinementAgent` outcome: `resolved: false`, `reason_out: "LLM_REPAIR_FAILED"`.
  - Captured `SubPartPlan.topic` values for `module_5_Q10`:
    - `(a)`: `", with 16 sometimes being attempted for large models"` (from `tb_184` p.75 `"256, with 16 sometimes being attempted for large models."` after leading-number stripping in `clean_topic()`).
    - `(b)`: `"learning rate and because it takes more steps to observe the entire training set"` (from `tb_189` p.75 — mid-sentence continuation starting with lowercase).

---

## 4. Next Recommended Surgical Action (Not Yet Applied)
In `PlanningAgent.is_valid_topic()` / `clean_topic()`: reject topics that begin with punctuation (`,`) or lowercase continuation clauses (`and because`, `with ...`) so mid-sentence PDF line wraps like `BAD601` `tb_184`/`tb_189` are filtered out before question generation.
