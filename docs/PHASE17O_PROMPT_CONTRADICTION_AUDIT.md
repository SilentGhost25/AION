# Phase 17O — Prompt & Serialization Contradiction Audit

**Date:** 2026-12-06  
**Target File:** `backend/agents/evaluation_agent.py` (lines 100–200) & `backend/agents/planning_agent.py` (line 572).

---

## 1. The Structural Contradiction

1. **What `parent_topic` actually is (`planning_agent.py:572`):**
   ```python
   topic=sp_plans[0].topic,
   ```
   `QuestionPlan.topic` is **not** a broad module-level umbrella topic; it is literally `sub_part_plans[0].topic` (subpart `(a)`'s topic).

2. **How `EvaluationAgent` serializes it (`evaluation_agent.py:135-140`):**
   ```python
   items.append({
       "slot_id": q.slot_id,
       "parent_topic": parent_topic,
       "bloom": q.bloom,
       "sub_questions": sub_items,
   })
   ```
   Every question item in the JSON sent to the LLM places `"parent_topic"` (which is just subpart `(a)`'s topic) at the top level, creating an implicit expectation that the entire question belongs to `parent_topic`.

3. **How the Prompt Instructs the LLM (`evaluation_agent.py:145-148`):**
   ```text
   For OFF_TOPIC, evaluate EACH subpart against its own sub_questions[i].topic
   (sub_questions[i].subpart_topic) and its OWN sub_questions[i].evidence_texts
   (subparts within a question may legitimately cover different topics; use parent_topic ONLY when subpart_topic is absent,
   never fail a subpart solely because subpart_topic differs from parent_topic when its evidence_texts support it).
   ```

4. **Why the LLM Still Violated the Instruction in `BEC714A`:**
   - Because `"parent_topic"` is still present in the JSON payload right above `"sub_questions"`, the LLM treated `"parent_topic"` as the authoritative question title in `paper_1cb75783e859` (`module_1_Q2`) and `paper_4800a6eac0e1` (`module_4_Q7`):
     - `module_1_Q2`: *"Subpart (b) is OFF_TOPIC relative to its own subpart_topic 'Kepler's Third Law' **because the parent question is titled 'Kepler's Second Law'** and subpart (a) addresses the Second Law."*
     - `module_4_Q7`: *"Subpart (b) is OFF_TOPIC because it asks about Cape Canaveral parking-orbit inclination and plane change, **while parent_topic is 'Launch from Kourou'; subpart_topic 'Launch from Cape Canaveral' differs from parent and evidence_texts concern Cape Canaveral, not Kourou.**"*
   - In both cases, `evidence_text_supplied=True` and the evidence supplied to the LLM matched the diagnostic artifact (`tb_93, tb_108, tb_112` for Kepler's Third Law; `tb_789, tb_790, tb_794` for Launch from Cape Canaveral).

## 2. Secondary Observation: `grounding_status` Vocabulary Drift
- The prompt requests `"GROUNDED|UNSUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE|UNVERIFIED"`, while `reason_code` lists `"UNSUPPORTED_CLAIM"`. In `BEC714A`, the LLM frequently placed `"UNSUPPORTED_CLAIM"` into `grounding_status` as well. `evaluation_agent.py:185-197` handled `verdict="fail"` cleanly, but should normalize `"UNSUPPORTED_CLAIM"` → `"UNSUPPORTED"` if strict 5-state reporting is desired.
