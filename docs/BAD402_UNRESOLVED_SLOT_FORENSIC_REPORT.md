# BAD402 — Unresolved Slot & Regeneration HTTP 422 Forensic Report (READ-ONLY)

**Runs Investigated**:
- **Run 1**: `paper_f8d7db01515d` (`9/10` validated, `BLOCKED`, `UNRESOLVED_SLOT:module_4_Q7`, `/api/regenerate-slot` → `HTTP 422`, `/api/download/pdf` → `HTTP 403`)
- **Run 2**: `paper_f78855bc0992` (`8/10` validated, `BLOCKED`, `UNRESOLVED_SLOT:module_1_Q1`, `UNRESOLVED_SLOT:module_2_Q4`, `/api/download/pdf` → `HTTP 403`)

**Hard Constraints Preserved**: `enable_rewrite=False`, zero question modifications, zero validator/prompt/ExportGate changes, original `AION` untouched (`HEAD` = `207e3278`).

---

## 1. Investigation A — Failure Reconstruction & Timeline

### Important Persistence Limitation (`UNDETERMINED` In-Memory Fields)
`backend/app.py` stores `AgentContext` in `_PAPER_STORE` (in-memory dict inside the running Flask process) without persisting per-run `AgentContext` JSONs to disk and without exposing a read-only `GET /api/papers/<paper_id>` endpoint. Consequently, the exact raw LLM responses and `EvaluationAgent` `reason_code` strings from `paper_f8d7db01515d` and `paper_f78855bc0992` cannot be inspected post-hoc and are explicitly marked **`UNDETERMINED`**.

However, `PlanningAgent` is **100% deterministic** on `BAD402`'s syllabus (`workspace/derived/5f3d7a3bd561c674/artifact.json`), and `CheckingAgent` (`backend/agents/checking_agent.py` L36–40) + `RefinementAgent` (`backend/agents/refinement_agent.py` L167–195) provide exact structural timelines:

### Failure Timeline (Common Across All 3 Unresolved Slots)
1. **`PlanningAgent`**: Produced `10/10` `QuestionPlan`s deterministically.
2. **`WritingAgent`**: **Succeeded** on all `10/10` slots in both runs (`generated_slots=10`, `writing_failures=[]` — evidenced by `CheckingAgent` emitting `UNRESOLVED_SLOT:<slot>` rather than `WRITING_FAILURES` or `MISSING_EXPECTED_SLOT:<slot>`).
3. **`QuestionNormalizer` (Shadow Mode)**: Assessed `10/10` questions in both runs (`5.751s` / `3` LLM calls in Run 1; `5.627s` / `3` LLM calls in Run 2) with `enable_rewrite=False`, leaving all questions unmodified.
4. **`EvaluationAgent` → `RefinementAgent` (First Failing Pipeline Stage)**: `EvaluationAgent` flagged the slot(s), and **`RefinementAgent._repair_question`** failed to produce a passing repair within `max_attempts=2`, setting `q.is_unresolved = True` (`failure_code = "LLM_REPAIR_FAILED"` or `"CALLER_TIMEOUT"`/`"CALLER_ERROR"`).
5. **`CheckingAgent` & `ExportGate`**: Detected `q.is_unresolved == True`, emitted `UNRESOLVED_SLOT:<slot>`, set `QA status = BLOCKED`, and `ExportGate` returned `HTTP 403`.

### Reconstructed Deterministic `QuestionPlan` & `SubPartPlan` Details

| Run & Slot | Marks & Partition | CO / Bloom | Visual Contract | Subpart `(a)` Topic & Evidence | Subpart `(b)` Topic & Evidence | Structural Plan Anomaly Observed |
| --- | --- | --- | --- | --- | --- | --- |
| Run 1: `module_4_Q7` | `10M = [6, 4]` | `CO4` / `L4` | `Vis=True` (`fig_5` on `(a)`) | `'A task environment is stochastic if uncertainty about outcomes is quantified in'` (`3` ev) | **`'No need to think ahead!'`** (`3` ev, no visual) | Subpart `(b)` topic is an exclamation/slide bullet fragment assigned to `L4` (Analyze). |
| Run 2: `module_1_Q1` | `10M = [6, 4]` | `CO1` / `L1` | `Vis=True` (`fig_1` on `(a)`) | `'Views of AI fall into four categories'` (`3` ev) | **`'learning'`** (`3` ev, no visual) | Subpart `(b)` topic is a single generic word `'learning'`, easily triggering vague/duplicate/hygiene failures. |
| Run 2: `module_2_Q4` | `10M = [6, 4]` | `CO2` / `L3` | `Vis=False` | **`'AI adopts the scientific method (1987–present)'`** (`3` ev) | **`'emergence of intelligent agents (1995–present)'`** (`3` ev) | Both subparts assign **historical timeline bullets** (`1987–present`, `1995–present`) to **`L3` (Apply/Calculate)**, where `evaluate_cognitive_demand` requires numerical parameters or domain givens. |

---

## 2. Investigation B — Regeneration `HTTP 422` (`paper_f8d7db01515d` / `module_4_Q7`)

- **Request Sent (`task-23582`)**: `POST http://127.0.0.1:8100/api/regenerate-slot` with `{"paper_id": "paper_f8d7db01515d", "slot_id": "module_4_Q7"}`.
- **Exact Response Body**: `UNDETERMINED` (the ad-hoc inline probe in `task-23582` printed `STATUS: None QA: None` instead of `d.get("error")` / `d.get("failure_code")` / `d.get("blocked_reasons")`, and `app.py` does not log 422 JSON bodies to disk).
- **Route Preconditions & Execution Path (`backend/app.py` L199–300)**:
  - Route passed `paper_id` lookup (`404` not returned), slot lookup (`404` not returned), and executed **post-LLM** validation:
    1. `WritingAgent._generate_subpart(...)` (`L229`) — returns `422` if `sp is None`.
    2. `EvaluationAgent` + `RefinementAgent` (`L269–278`) — returns `422` if `final_cand.is_unresolved`.
    3. `CheckingAgent().run(check_ctx)` (`L292–299`) — returns `422` if `qa.status == "BLOCKED"`.
  - In all three 422 branches, `_PAPER_STORE[paper_id]` and `_EXPORT_REGISTRY[paper_id]` are **not** overwritten, and the original question + `HTTP 403` export block remain preserved (confirmed by subsequent `PDF: 403`, `DOCX: 403`).

---

## 3. Investigation C — Cross-Run Comparison

| Dimension | `module_4_Q7` (Run 1) | `module_1_Q1` (Run 2) | `module_2_Q4` (Run 2) | Common vs. Coincidental |
| --- | --- | --- | --- | --- |
| **Failing Pipeline Stage** | `RefinementAgent` (`is_unresolved=True`) | `RefinementAgent` (`is_unresolved=True`) | `RefinementAgent` (`is_unresolved=True`) | **Common**: All 3 failed in `RefinementAgent` after `WritingAgent` succeeded. |
| **Bloom Level** | `L4` | `L1` | `L3` | **Coincidental**: Spans `L1`, `L3`, `L4`. |
| **Visual Required** | `True` (`fig_5`) | `True` (`fig_1`) | `False` | **Coincidental**: Mix of visual and non-visual. |
| **Plan Topic Quality** | `'No need to think ahead!'` (slide fragment) | `'learning'` (1-word generic) | `'... (1987–present)'` / `'... (1995–present)'` (timeline bullets in `L3`) | **Common Root Contributor**: `PlanningAgent` selects unscreened slide-bullet/timeline fragments as `SubPartPlan.topic`, and `RefinementAgent._repair_question` attempts repair (`max_attempts=2`) **without** `sp_plan.evidence_texts`. |

---

## 4. Investigation D — Normalizer Isolation Verification

- **Config Lock**: `QuestionNormalizer()._enable_rewrite is False` verified.
- **Content Hash Integrity**: Verified in-memory on a `D5` question flagged `NORMALIZATION_REQUIRED` by `QuestionNormalizer(api_client=None)`:
  - `SHA256_BEFORE`: `bc6d44afb2b0e227...`
  - `SHA256_AFTER`: `bc6d44afb2b0e227...` (`IDENTICAL: True`)
- **Pipeline Isolation**: `QuestionNormalizer` ran in `mode: "shadow"` in both Run 1 (`ACCEPT_UNCHANGED`: 9, `SOLUTION_DEFECT`: 1) and Run 2 (`ACCEPT_UNCHANGED`: 10), and did **not** alter `CheckingAgent` or `ExportGate` decisions.

---

## 5. Verification & Smallest Justified Next Corrective Action

- **Regression Suite**: `python -m pytest tests -q` → **60 passed, 0 failed**.
- **Original `AION` Isolation**: `HEAD` = `207e3278`, clean `git status --short`.
- **Smallest Justified Next Corrective Action (Not Implemented Here)**:
  1. Persist per-run diagnostic telemetry (`plans`, `writing_failures`, `audit_report`, `refinement_report`, and `/api/regenerate-slot` error payloads) to `workspace/runs/<paper_id>.json` so failures are 100% observable without guessing.
  2. Tighten `PlanningAgent` topic selection to filter out short/exclamation/timeline-only slide fragments (e.g. `'learning'`, `'No need to think ahead!'`, `'1987–present'`) and pass `sp_plan.evidence_texts` into `RefinementAgent._repair_question`.

---

## Final Verdict

**`PARTIAL ROOT CAUSE`**

- **Identified**: All 3 unresolved slots failed at `RefinementAgent` after `WritingAgent` succeeded, and deterministic `PlanningAgent` reconstruction exposed concrete `SubPartPlan.topic` quality defects in all 3 slots (`'No need to think ahead!'`, `'learning'`, and timeline bullets in `L3`). `ExportGate` and `QuestionNormalizer` shadow isolation behaved cleanly.
- **Undetermined**: Exact per-slot `EvaluationAgent` `reason_code`, raw LLM responses, and the exact `422` JSON payload from `task-23582` were not persisted to disk by `app.py`.
