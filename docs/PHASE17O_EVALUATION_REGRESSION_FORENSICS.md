# Phase 17O — Evaluation Regression Forensics

**Date:** 2026-12-06  
**Scope:** Strictly read-only forensic investigation of `EvaluationAgent` (`17I-v2-evidence-aware`) across Phase 17N diagnostic artifacts.  
**Final Decision:** **CONFIRMED_EVALUATOR_DEFECT**

---

## 1. Investigation A & B — False-Positive Comparison

### Case 1: `BEC714A` IAT1 `module_1_Q2` (`paper_1cb75783e859`) — **False Positive**
- **Parent Topic (`sp(a)`):** `Kepler’s Second Law` (`tb_84, tb_80, tb_85`)
- **Subpart `(b)` Topic:** `Kepler’s Third Law` (`tb_93, tb_108, tb_112`, page 8)
- **Question `(b)`:** Explains Kepler's Third Law ($T^2 \propto a^3$) by equating gravitational and centripetal force.
- **Evaluator Verdict:** `fail` / `OFF_TOPIC` — *"because the parent question is titled 'Kepler's Second Law' and subpart (a) addresses the Second Law"*.
- **Forensic Finding:** Subpart `(b)` is 100% aligned with its own `subpart_topic` (`Kepler’s Third Law`) and its own evidence (`tb_93, tb_108, tb_112`). The rejection is a **confirmed false positive** caused by `EvaluationAgent` exposing `parent_topic = sp(a).topic` in the JSON payload.

### Case 2: `BEC714A` IAT1 `module_4_Q7` (`paper_4800a6eac0e1`) — **False Positive**
- **Parent Topic (`sp(a)`):** `Launch from Kourou` (`tb_783, tb_785, tb_784`)
- **Subpart `(b)` Topic:** `Launch from Cape Canaveral` (`tb_789, tb_790, tb_794`, page 62)
- **Question `(b)`:** Examines the 28.5° parking-orbit inclination at Cape Canaveral and orbital plane change to GEO.
- **Evaluator Verdict:** `fail` / `OFF_TOPIC` — *"while parent_topic is 'Launch from Kourou'; subpart_topic 'Launch from Cape Canaveral' differs from parent and evidence_texts concern Cape Canaveral, not Kourou"*.
- **Forensic Finding:** The evaluator explicitly acknowledged that `evidence_texts` concerned Cape Canaveral and matched `subpart_topic`, yet still failed the slot because `subpart_topic != parent_topic`.

### Case 3: `BAD601` IAT1 `module_3_Q6` (`paper_1cba631f2e3d`) — **Why It Passed**
- **Parent Topic (`sp(a)`):** `Shallow Learning...` (`tb_93, tb_95, tb_107`)
- **Subpart `(b)` Topic:** `Deep learning...` (`tb_121, tb_102, tb_112`)
- **Why it passed:** `sp(a)` explicitly contrasted shallow vs. deep architectures (`"shallow learning... and deep architectures..."`), and `tb_95` bridged both topics, so the LLM did not perceive `sp(b)` as contradicting `parent_topic`.

### Case 4: `BAD601` IAT1 `module_5_Q10` (`paper_e0dcccb45d2f`) — **True Positive**
- **Verdict:** `fail` / `UNSUPPORTED_CLAIM` (`grounding_status="UNSUPPORTED"`).
- **Forensic Finding:** Evidence-aware `EvaluationAgent` rightly caught an unsupported convergence guarantee (`"guarantees convergence to a stationary point"`) in `(a)` and an unsupported ReLU variance derivation in `(b)` against `tb_206/203/204`.

---

## 2. Investigation C — Refinement Interaction (All 4 Failed Repairs in 17N)
- `paper_1cb75783e859` `module_1_Q2` (triggered by false-positive `OFF_TOPIC`): `RefinementAgent` failed 2/2 attempts (`BLOOM_OR_DEMAND_FAILURE`).
- `paper_4800a6eac0e1` `module_4_Q7` (triggered by false-positive `OFF_TOPIC`): `RefinementAgent` failed 2/2 attempts (`UNPLANNED_VISUAL_REFERENCE` — `sp(a)` was visual while `sp(b)` was text-only).
- `paper_e0dcccb45d2f` `module_5_Q10` (true-positive `UNSUPPORTED_CLAIM`): `RefinementAgent` failed 2/2 attempts (`BLOOM_OR_DEMAND_FAILURE`).
- `paper_af68a3e25b51` `module_2_Q3` (fragment topic `'orbital period of satellite 2 is 1'` + `OFF_TOPIC`): `RefinementAgent` failed 2/2 attempts (`BLOOM_OR_DEMAND_FAILURE`).

---

## 3. Investigation D — Contract & Serialization Verification
- Confirmed `evaluation_agent.py:116-140` sends the exact same `evidence_texts` (bounded to `280` chars × `3`) and `evidence_refs` recorded in `evaluation_provenance`.
- Confirmed `parent_topic` is populated at `evaluation_agent.py:137` from `q_plan.topic` (`planning_agent.py:572`), which is merely `sp_plans[0].topic`.
