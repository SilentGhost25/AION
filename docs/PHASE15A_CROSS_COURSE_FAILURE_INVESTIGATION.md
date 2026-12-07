# Phase 15A — BAD402 & BEC714A Cross-Course Failure Investigation (READ-ONLY)

**Scope**: Strictly read-only diagnostic investigation of `paper_590c91f9226d` (`BAD402`) and `paper_723f3ce97dde` (`BEC714A`) from the latest 3-course run (`BAD601` `paper_b494e600d8fe` passed `10/10` and was not modified or rerun).  
**Invariants Verified**: Zero code/test/prompt/validator/threshold changes; `QuestionNormalizer._enable_rewrite = False`; `42` pending human labels unchanged; original `AION` untouched (`HEAD` = `207e3278`).

---

## 1. `BAD402` Failure Investigation (`paper_590c91f9226d` — `module_2_Q4`)

- **Failed Slot**: `module_2_Q4` (`CO2`, `L3`, `10M = [6, 4]`, `ExportGate: BLOCKED`).
- **Status**: **`CONFIRMED ROOT CAUSE`** (Planning + Writing interaction; Implementation + Model-Output defect).

### Evidence Trail
1. **`QuestionPlan` & `SubPartPlan` (`workspace/runs/paper_590c91f9226d.json`)**:
   - Parent `topic`: `"birth of artificial intelligence (1956)"`
   - Subpart `(a)` (`6M`, `L3`): `topic = "birth of artificial intelligence (1956)"`, evidence `tb_75` p.5 (`"2. The birth of artificial intelligence (1956)"`), `tb_76` p.5 (`"The birth of artificial intelligence (AI) in 1956 is commonly associated with the Dartmouth Conference..."`), `tb_65` p.4 (Heath Robinson, Z-3, ABC computers).
   - Subpart `(b)` (`4M`, `L3`): `topic = "Early enthusiasm, great expectations (1952–1969)"`, evidence `tb_79`, `tb_80`, `tb_74`.
2. **Source Artifact Search (`workspace/derived/5f3d7a3bd561c674/artifact.json`)**:
   - Regex search for `128`, `binary encod`, or `2^7` across all `TextBlock`s returned **`[]` (0 hits)**.
3. **Normalizer & Evaluator Findings**:
   - `EvaluationAgent` (`OFF_TOPIC`): *"Subpart (a) asks for a binary encoding calculation (2^7 = 128 patterns) that is purely combinatorial/digital logic and does not assess the topic 'birth of artificial intelligence (1956)'. It is off-topic for its own sub_questions[i].topic."*
   - `QuestionNormalizer` (`OUT_OF_SYLLABUS`, `NORMALIZATION_REQUIRED`): *"Topic is unrelated to the prescribed syllabus evidence (birth of AI/Dartmouth Conference); question tests binary encoding rather than AI history."*
   - `RefinementAgent`: `resolved: false`, `reason_out: "LLM_REPAIR_FAILED"`.

### Exact Root-Cause Mechanism
1. **Mechanism A (Planning) + D (WritingAgent)**: Module 2 (pages 4–6) of `BAD402` has fewer than 4 non-year-range topics, so `PlanningAgent` fell back to `tech + hist` and assigned a **non-quantitative historical timeline topic** (`"birth of artificial intelligence (1956)"`) to an **`L3` (Apply/Calculate)** slot.
2. `WritingAgent`'s `L3` prompt explicitly requires concrete numerical/algorithmic parameters while forbidding date arithmetic (`"NEVER ask trivial date subtraction or calendar arithmetic"`). Because `tb_75`/`tb_76` contain no mathematical formula, `WritingAgent` **hallucinated an out-of-syllabus `2^7 = 128` binary encoding problem**.
3. `RefinementAgent` could not repair it because generating a valid `L3` calculation while preserving `"topic": "birth of artificial intelligence (1956)"` is a contradictory contract.

---

## 2. `BEC714A` Failure Investigation (`paper_723f3ce97dde` — `module_5_Q10` & `Q3`–`Q9`)

- **Failed Slot**: `module_5_Q10` (`CO5`, `L6`, `10M = [6, 4]`, `ExportGate: BLOCKED`; `6/7` earlier flagged slots were repaired by `RefinementAgent`).
- **Status**:
  - **Malformed Topic Extraction (`module_5_Q10` & `Q3`–`Q9`)**: **`CONFIRMED ROOT CAUSE`** (Implementation + Source-Data extraction defect).
  - **Longitude Inconsistency (`60° E` vs `60° E`)**: **`UNCONFIRMED`** (Original generated question text not persisted in `workspace/runs/paper_723f3ce97dde.json`; evaluator's quoted reasoning is internally confused).

### Malformed Topic `TextBlock` Provenance (`workspace/derived/68c9fe0be752695b/artifact.json`)

| Slot | Malformed Topic | Source `TextBlock` | Adjacent Context | Classification |
| --- | --- | --- | --- | --- |
| `module_2_Q3(a)` | `'This gives'` | `tb_298` (p.21, `BODY`) | Precedes formula derivation | Trailing-verb sentence fragment |
| `module_2_Q3(b)` | `'orbital period of satellite 2 is 1.54 times that of satellite 1'` | `tb_304` (p.21, `BODY`) | `tb_303`: `'3/2 = 1.54'` | Worked-example prose sentence |
| `module_2_Q4(a)` | `'Substituting the value of rp from these equations gives'` | `tb_314` (p.22, `BODY`) | `tb_313`–`tb_315` equations | Worked-example step ending in `'gives'` |
| `module_2_Q4(b)` | `'Solving this quadratic equation gives two solutions'` | `tb_318` (p.22, `BODY`) | `tb_317`–`tb_319` quadratic | Worked-example step |
| `module_3_Q5(a)` | `'Internet Sites'` | `tb_534` (p.40, `HEADING`) | `tb_533` refs; `tb_535` URLs | Bibliography/navigation heading |
| `module_3_Q6(a)` | `'apogee distance ra can be computed with the help of the following expression'` | `tb_585` (p.46, `BODY`) | `tb_584`–`tb_586` equations | Equation lead-in sentence |
| `module_4_Q7(a)` | `'Figure 3.17 shows the point and direction of application of the two thrusts'` | `tb_770` (p.59, `BODY`) | `tb_771`: `'Figure 3.17 Figure for Problem 3.6'` | Figure-reference sentence |
| `module_5_Q9(b)` | `'Substituting the values of various parameters gives'` | `tb_1002` (p.83, `BODY`) | `tb_1001`–`tb_1003` equations | Equation substitution lead-in |
| **`module_5_Q10(a)`** | **`'sin{cos−1(cos 60◦cos 20◦)}'`** | **`tb_1004` (p.83, `HEADING`)** | `tb_1003`: `'E = tan−1 42164−6378 cos 60◦cos 20◦'` | **Symbolic trig equation fragment** (`clean_topic()` stripped leading `'6378'`) |
| **`module_5_Q10(b)`** | **`'sin{cos−1(cos 30◦cos 45◦)}'`** | **`tb_1026` (p.84, `HEADING`)** | `tb_1025`: `'EX = tan−1 ...'` | **Symbolic trig equation fragment** (`clean_topic()` stripped leading `'6378'`) |

**Why `PlanningAgent` let `module_5_Q10` through**: `_EQUATION_NOISE_RE` (`backend/agents/planning_agent.py` L51) only checks `[=<>±×÷]|^\s*[A-Za-z]\s*=|...\d+\s*[*/+\-]\s*\d+`. It does **not** catch trigonometric/function notation (`sin{`, `cos−1`, `tan−1`, `◦`) when `=` is on the preceding `TextBlock` (`tb_1003`).

### Exact Longitude Comparison (`BEC714A module_5_Q10(a)`)
- **Evaluator's verbatim detail**: `"Subpart (a) is also internally inconsistent: it states the station longitude is 60° E and the satellite is at 60° E (longitude difference = 0°), yet the provided elevation formula uses |60° − 60°| = 0°, which yields γ = 20° and a valid elevation, but the question framing is confused and the topic fields are nonsensical."`
- **Observation**:
  1. In `BEC714A` `tb_1003`/`tb_1004` (p.83), `cos 60° cos 20°` comes from `cos θ_l cos |θ_s − θ_L|`, where `60°` is Earth station **latitude** (`θ_l`) and `20°` is longitude difference (`|θ_s − θ_L|`).
  2. The evaluator's quoted text (`60° E` and `60° E`, `|60° − 60°| = 0°`) is **arithmetically inconsistent with `γ = 20°`** (`cos⁻¹(cos 60° · cos 0°) = 60°`, not `20°`).
  3. Because `workspace/runs/paper_723f3ce97dde.json` persists `plans` and `normalization_report` summaries **without** `context.questions` text (and the `BLOCKED` paper was not exported), the exact character-by-character generated text of `module_5_Q10(a)` cannot be inspected post-hoc. Thus the longitude contradiction claim is **`UNCONFIRMED`** (probable model-output / evaluator confusion secondary to the malformed trig topic).

---

## 3. Cross-Course Regression Check (Phase 13 & Phase 14)
- **Phase 14 Subpart-Level Topic Alignment**: Intact. In `BAD402` (`paper_590c91f9226d`), `EvaluationAgent` explicitly evaluated `module_2_Q4(a)` against `sub_questions[0].topic` (`'birth of artificial intelligence (1956)'`), and `BAD601` (`paper_b494e600d8fe`) passed `10/10` with zero false-positive `OFF_TOPIC` flags.
- **Phase 13 Filter**: Intact; neither failure is a regression from Phase 13/14.

---

## 4. Smallest Justified Corrective Actions (Not Implemented in Phase 15A)
1. **For `BEC714A` (`PlanningAgent`)**:
   - Reject symbolic trig/math-expression topics (`\b(?:sin|cos|tan|log|exp)\s*[\{\(\[]|cos−1|tan−1|◦`) in `_EQUATION_NOISE_RE`.
   - Add `"internet sites"` to `_NON_TECHNICAL_TOPICS`, reject `"Figure \d+"` lead-in sentences (`^fig(?:ure)?\.?\s*\d+`), and reject trailing-verb equation lead-ins (`\b(?:gives|yields|becomes|equals|shows)$`).
2. **For `BAD402` (`PlanningAgent` / `WritingAgent`)**:
   - Never assign historical year-range topics (`_YEAR_RANGE_RE`) to `L3` (Apply/Calculate) slots; either route `L3` slots to substantive technical/algorithmic topics in the module or allow `PlanningAgent` to pair `CO2` `L3` with non-historical topics from the module's body/headings.
3. **For Observability (`run_diagnostics.py`)**:
   - Persist `sub_questions` text (bounded) in `workspace/runs/<paper_id>.json` so blocked-paper question text is always auditable post-hoc.

---

## 5. Required Regression Tests (For Next Phase)
1. `is_valid_topic` rejects `'sin{cos−1(cos 60◦cos 20◦)}'`, `'This gives'`, `'Substituting the value of rp from these equations gives'`, `'Figure 3.17 shows...'`, `'Internet Sites'`.
2. `PlanningAgent` does not assign `_YEAR_RANGE_RE` historical topics to `L3` slots when non-historical evidence exists.
3. `persist_run_diagnostics` preserves bounded `questions` text for blocked papers.
4. Risks to previously passing runs: tightening `is_valid_topic` could reduce candidate count in sparse modules — must preserve `Core concepts (pages X-Y)` fallback and verify `BAD601`, `BAD402`, and `BEC714A` all still produce valid `10/10` plans.
