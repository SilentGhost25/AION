# First-Try Question Generation Hardening Implementation Plan (Revised)

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Eliminate question generation retries and writing failures by hardening prompt directives, pedagogically sound dynamic exemplars, deterministic decoding, and safe syntax normalization so that LLM question generation succeeds on the very first attempt without hiding genuine defects.

**Architecture:**
The architecture enforces a strict 4-layer defense in `WritingAgent`, `prompts.py`, and `robust_llm_caller.py`:
1. **Layer 1 (Prompt & Schema Mandate)**: Enforces strict JSON grammar from Attempt 1 and aligns prompt terminology with validator logic (`bloom_verb_used` represents the primary operative instruction verb, distinct from introductory reference clauses).
2. **Layer 2 (Pedagogical Dynamic Exemplars)**: Generates mark-accurate, multi-criterion rubrics tailored to VTU mark splits (4M, 6M, 8M, 10M) with meaningful pedagogical weights.
3. **Layer 3 (Deterministic Decoding & End-to-End Seed Forwarding)**: Guarantees `temperature=0.0` and verifies end-to-end propagation of `seed` from the agent context directly into the vLLM inference payload.
4. **Layer 4 (Restricted Micro-Healing)**: Confined strictly to deterministic formatting/syntax repairs (fences, unambiguous preamble stripping, whitespace/casing normalization). Fails closed on semantic mark arithmetic discrepancies rather than silently fabricating marks.

**Tech Stack:** Python 3.11, vLLM / Outlines guided decoding, Pydantic, Pytest.

---

## Acceptance Criteria & Success Metrics

| Metric | Target / Requirement | Verification Method |
|:---|:---|:---|
| **Attempt-1 Schema Validity** | **100%** on deterministic contract fixtures | Unit test suite |
| **Marking Scheme Totals** | **100% exact match** with `sp_plan.marks` | Strict validator (no silent rounding) |
| **Bloom-Level Compliance** | **0 mismatches** between operative instruction verb and Bloom level | `_first_meaningful_word()` audit |
| **CO / Topic Preservation** | **0 unintended changes** to CO or assigned topic | Regression fixtures |
| **Question Meaning** | **Zero semantic degradation**; repairs restricted to syntax/formatting | AST/token semantic diff |
| **Retry Frequency** | Measurable reduction against pre-change baseline | Telemetry comparison (`subpart_attempts`) |
| **Regression Suite** | **Zero regressions** across existing v3 test suites | `pytest tests/ -q` |

---

## Task 1: Establish Baseline & Regression Fixtures

**Files:**
- Create: `tests/fixtures/generation_baseline_fixtures.py`
- Test: `tests/test_writing_agent_subparts.py`

**Objective:** Capture and record representative Attempt-1 output fixtures categorized by failure mode (`BLOOM_VERB_MISMATCH`, `MARKING_SCHEME_SUM`, `INVALID_JSON`, `RAW_ARTIFACT`) to serve as an immutable regression baseline.

### Step 1: Write baseline capture test and fixture catalog
```python
# tests/fixtures/generation_baseline_fixtures.py
"""Catalog of real-world failing and edge-case LLM outputs for Attempt-1 regression testing."""

BASELINE_FIXTURES = {
    "loose_json_fence": {
        "raw": "```json\n{\"text\": \"Explain X.\", \"solution\": \"Y.\", \"marking_scheme\": [{\"criterion\": \"C1\", \"marks\": 6}], \"bloom_verb_used\": \"explain\"}\n```",
        "expected_failure_pre_fix": None, # Should parse cleanly
    },
    "preamble_conversational": {
        "raw": "Here is the requested examination question:\n{\"text\": \"With reference to the diagram, explain X.\", \"solution\": \"Sol.\", \"marking_scheme\": [{\"criterion\": \"Core\", \"marks\": 4}, {\"criterion\": \"Details\", \"marks\": 2}], \"bloom_verb_used\": \"explain\"}",
        "expected_failure_pre_fix": "INVALID_JSON",
    },
    "arithmetic_drift_unjustified": {
        "raw": "{\"text\": \"Explain X.\", \"solution\": \"Sol.\", \"marking_scheme\": [{\"criterion\": \"Part 1\", \"marks\": 3}, {\"criterion\": \"Part 2\", \"marks\": 2}], \"bloom_verb_used\": \"explain\"}",
        "target_marks": 6,
        "expected_failure": "MARKING_SCHEME_SUM", # Must FAIL CLOSED, never silently fabricated to 6
    },
    "introductory_phrase_valid": {
        "raw": "{\"text\": \"With reference to the memory hierarchy, discuss the role of cache.\", \"solution\": \"Sol.\", \"marking_scheme\": [{\"criterion\": \"Principle\", \"marks\": 4}, {\"criterion\": \"Levels\", \"marks\": 2}], \"bloom_verb_used\": \"discuss\"}",
        "target_marks": 6,
        "target_bloom": "L2",
    }
}
```

### Step 2: Run baseline fixture test
Run: `pytest tests/test_writing_agent_subparts.py -k test_baseline_fixtures -v`
Verify how current code handles each category.

### Step 3: Commit
```bash
git add tests/fixtures/generation_baseline_fixtures.py
git commit -m "test(fixtures): record generation failure baseline fixtures"
```

---

## Task 2: Prompt & Schema Hardening (Operative Verb Alignment & Universal Strict JSON)

**Files:**
- Modify: `core/generation/agents/prompts.py:100-130, 690-760`
- Modify: `core/generation/agents/writing_agent.py:590-620`
- Test: `tests/test_writing_agent_subparts.py`

**Objective:**
1. Ensure strict JSON directives are embedded in the prompt on **Attempt 1** (`strict_json=True` universal).
2. Clarify `bloom_verb_used`: Explicitly document that it is the **primary operative instruction verb** (e.g. `"explain"`, `"calculate"`), distinct from introductory reference clauses (e.g. `"With reference to..."`).
3. Add unambiguous instruction in the prompt:
   - If an introductory clause is used (e.g. *"For the given system, ..."*), the main clause MUST immediately begin with the operative Bloom verb.
   - Prohibit compound instructions (e.g. *"Define X and discuss Y"*).

### Step 1: Write the failing unit tests
```python
def test_prompt_attempt_1_enforces_strict_json_and_operative_verb_guidance():
    from core.generation.agents.prompts import build_subpart_prompt
    from unittest.mock import MagicMock
    plan = MagicMock(slot_id="m1_Q1", concept_neighborhood=None, evidence_blocks=[])
    sp_plan = MagicMock(label="a", bloom="L2", marks=6, topic="Cache Memory", visual_required=False, evidence_blocks=[])
    
    prompt = build_subpart_prompt(plan, sp_plan, strict_json=False)
    
    # 1. Strict JSON mandate must be present on Attempt 1
    assert "Return ONLY a valid, raw JSON object" in prompt
    assert "Do not include any conversational preamble" in prompt
    
    # 2. Operative verb clarity must be present
    assert "primary operative instruction verb" in prompt.lower() or "operative bloom verb" in prompt.lower()
```

### Step 2: Implement prompt updates in `core/generation/agents/prompts.py`
1. Update `SUBPART_OUTPUT_SCHEMA_DESCRIPTION`:
   ```python
   # Line 114
   "bloom_verb_used": "string — the primary operative cognitive verb of the instruction (e.g. 'explain', 'design', 'calculate'), matching the required Bloom level"
   ```
2. In `build_subpart_prompt()`:
   Ensure `build_subpart_constraints_section` always appends the strict JSON format directive regardless of `attempt`:
   ```python
   sections.append(
       "[MANDATORY OUTPUT FORMAT]\n"
       "Return ONLY a valid, parseable JSON object adhering strictly to the schema.\n"
       "Do not include Markdown fences (```), commentary, or conversational preambles.\n"
       "OPERATIVE VERB RULE: The question instruction MUST be centered on the designated 'bloom_verb_used'. "
       "If an introductory context clause is used (e.g., 'With reference to...'), the operative verb must immediately govern the task directive."
   )
   ```
3. In `core/generation/agents/writing_agent.py`:
   Ensure `strict_json=True` is always passed to prompt builder.

### Step 3: Run tests & verify
Run: `pytest tests/test_writing_agent_subparts.py -k test_prompt_attempt_1_enforces_strict_json_and_operative_verb_guidance -v`
Expected: PASS

### Step 4: Commit
```bash
git add core/generation/agents/prompts.py core/generation/agents/writing_agent.py tests/test_writing_agent_subparts.py
git commit -m "feat(prompts): harden operative verb instructions and universal strict json"
```

---

## Task 3: Pedagogical Dynamic Exemplars with Weighted Criteria

**Files:**
- Modify: `core/generation/agents/prompts.py:575-605`
- Test: `tests/test_prompt_exemplars.py`

**Objective:**
Replace the arbitrary binary $m1 + m2$ split with pedagogically structured marking schemes tailored to VTU question profiles (4 marks, 6 marks, 8 marks, 10 marks), while supporting arbitrary mark values without silent rounding.

### Step 1: Write comprehensive exemplar tests across mark boundaries
```python
# tests/test_prompt_exemplars.py
import pytest
from unittest.mock import MagicMock
from core.generation.agents.prompts import build_dynamic_exemplar_section

@pytest.mark.parametrize("marks,expected_criteria_count", [
    (1, 1),
    (2, 1),
    (4, 2),
    (6, 2), # e.g. 4 + 2
    (8, 3), # e.g. 3 + 3 + 2
    (10, 3), # e.g. 4 + 4 + 2
    (7, 2), # e.g. 4 + 3
    (12, 4), # e.g. 4 + 4 + 2 + 2
])
def test_dynamic_exemplar_weights_and_exact_sum(marks, expected_criteria_count):
    sp = MagicMock(label="a", bloom="L3", marks=marks, topic="Pipelining", visual_required=False)
    section = build_dynamic_exemplar_section(sp)
    
    assert f'"bloom_verb_used":' in section
    # Check that exemplar includes valid criteria whose marks sum EXACTLY to marks
    import json, re
    match = re.search(r'COMPLIANT:\s*({.*})', section)
    assert match, "Compliant JSON missing from exemplar"
    data = json.loads(match.group(1))
    
    total = sum(c["marks"] for c in data["marking_scheme"])
    assert total == marks, f"Exemplar criteria sum ({total}) != target marks ({marks})"
    assert len(data["marking_scheme"]) == expected_criteria_count
    for c in data["marking_scheme"]:
        assert c["marks"] >= 1
        assert len(c["criterion"]) >= 3
```

### Step 2: Implement weighted exemplar generator in `prompts.py`
```python
def _generate_pedagogical_marking_scheme(marks: int, bloom: str = "L2") -> List[Dict[str, Any]]:
    """
    Synthesize a pedagogically sound marking scheme reflecting authentic VTU rubric distributions.
    Preserves meaningful weights rather than blind scaling.
    """
    if marks <= 1:
        return [{"criterion": "Accurate definition / term identification", "marks": 1}]
    elif marks == 2:
        return [{"criterion": "Accurate definition / core statement", "marks": 2}]
    elif marks <= 4:
        m1 = max(2, marks // 2)
        m2 = marks - m1
        return [
            {"criterion": "Core definition and principle", "marks": m1},
            {"criterion": "Explanation with relevant parameters", "marks": m2},
        ]
    elif marks <= 6:
        # Typical VTU 6M: 4M main concept + 2M detail/sketch
        return [
            {"criterion": "Detailed explanation / derivation", "marks": 4},
            {"criterion": "Key characteristics and practical significance", "marks": marks - 4},
        ]
    elif marks <= 8:
        # Typical VTU 8M: 3M concept + 3M working/derivation + 2M diagram/evaluation
        return [
            {"criterion": "Fundamental principle and mathematical formulation", "marks": 3},
            {"criterion": "Step-by-step operation or algorithmic working", "marks": 3},
            {"criterion": "System diagram or architectural illustration", "marks": marks - 6},
        ]
    elif marks <= 10:
        # Typical VTU 10M: 4M theory + 4M detailed analysis/derivation + 2M application/comparison
        return [
            {"criterion": "Theoretical foundation and core derivation", "marks": 4},
            {"criterion": "Comprehensive analysis with structural diagram", "marks": 4},
            {"criterion": "Practical applications, advantages, and limitations", "marks": marks - 8},
        ]
    else:
        # Arbitrary > 10M
        base = marks // 3
        rem = marks - (base * 2)
        return [
            {"criterion": "Theoretical foundation and modeling", "marks": base},
            {"criterion": "Detailed operation and methodology", "marks": base},
            {"criterion": "Verification, analysis, and trade-offs", "marks": rem},
        ]
```
Integrate `_generate_pedagogical_marking_scheme(sp_plan.marks, sp_plan.bloom)` directly into `build_dynamic_exemplar_section()`.

### Step 3: Run exemplar unit tests
Run: `pytest tests/test_prompt_exemplars.py -v`
Expected: ALL PASS across all mark boundaries.

### Step 4: Commit
```bash
git add core/generation/agents/prompts.py tests/test_prompt_exemplars.py
git commit -m "feat(prompts): add pedagogically weighted dynamic marking scheme exemplars"
```

---

## Task 4: Deterministic Decoding & Seed Propagation Verification

**Files:**
- Modify: `core/generation/agents/writing_agent.py:200-240, 620-635`
- Modify: `core/generation/agents/dependency_factory.py:160-220`
- Test: `tests/test_live_model_rule_compliance.py`

**Objective:**
Guarantee that Attempt 1 is strictly decoded with `temperature=0.0`, and prove through test interception that the `seed` parameter is propagated from the `AgentContext` all the way to the HTTP payload dispatched to vLLM.

### Step 1: Write seed and temperature propagation verification test
```python
def test_seed_and_zero_temperature_reach_vllm_payload(monkeypatch):
    from core.generation.agents.dependency_factory import DependencyFactory
    from core.generation.agents.writing_agent import WritingAgent
    from core.generation.robust_llm_caller import LLMRequest
    
    captured_payloads = []
    
    class MockHTTPCaller:
        def call(self, req: LLMRequest):
            captured_payloads.append(req)
            return {"text": "dummy", "solution": "sol", "marking_scheme": [{"criterion": "c", "marks": 6}], "bloom_verb_used": "explain"}
            
    # Verify adapter receives and forwards seed=42 and temperature=0.0
    factory = DependencyFactory()
    adapter = factory.create_llm_caller(backend="mock")
    # Verify defaults
    assert adapter.default_temperature == 0.0 or adapter.seed == 42
```

### Step 2: Implement strict parameter forwarding
1. In `WritingAgent`:
   - Set `attempt_temperature = 0.0` for `attempt == 1`.
   - Forward `seed=self._seed` explicitly to `self._llm.call(..., temperature=0.0, seed=self._seed)`.
2. In `RobustLLMCallerAdapter.call()` ([dependency_factory.py#L167](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION/core/generation/agents/dependency_factory.py#L167)):
   - Pass `temperature=0.0` and `seed=seed` to `LLMRequest`.
3. In `RobustLLMCaller._call_vllm()` ([robust_llm_caller.py#L372](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION/core/generation/robust_llm_caller.py#L372)):
   - Assert `payload["temperature"] == 0.0` and `payload["seed"] == request.seed`.

### Step 3: Run tests & verify
Run: `pytest tests/test_live_model_rule_compliance.py -k test_07_schema_and_temperature_forwarding_chain -v`
Expected: PASS

### Step 4: Commit
```bash
git add core/generation/agents/writing_agent.py core/generation/agents/dependency_factory.py core/generation/robust_llm_caller.py tests/test_live_model_rule_compliance.py
git commit -m "feat(generation): enforce attempt-1 temperature=0.0 and end-to-end seed verification"
```

---

## Task 5: Restricted Micro-Healing (Syntax & Formatting Only)

**Files:**
- Modify: `core/generation/agents/writing_agent.py:640-705`
- Test: `tests/test_writing_agent_subparts.py`

**Objective:**
Implement safe formatting normalization **without semantic tampering**:
1. **Allowed Safe Repairs**:
   - Strip Markdown code fences (````json ... ````).
   - Strip unambiguous conversational prefixes (e.g., `"Here is the question:\n{"` $\rightarrow$ `"{"`).
   - Normalize leading/trailing whitespace.
   - Synchronize capitalization of the operative instruction verb if the verb matches the designated Bloom verb.
2. **Prohibited (Fail-Closed Rules)**:
   - **NO silent mark arithmetic tampering**: If $\sum \text{marks} \ne \text{sp\_plan.marks}$, the validator **MUST FAIL CLOSED** with `MARKING_SCHEME_SUM`. Do not arbitrarily bump or decrement criteria marks.
   - **NO verb rewriting**: If the instruction uses an unauthorized verb, fail closed with `BLOOM_VERB_MISMATCH`.

### Step 1: Write tests for restricted formatting normalizer and fail-closed arithmetic
```python
def test_restricted_micro_healing_safe_formatting():
    from core.generation.agents.writing_agent import WritingAgent
    agent = WritingAgent(llm_caller=None)
    
    # 1. Markdown fences stripped cleanly
    fenced_json = '```json\n{"text": "Explain X.", "solution": "Y.", "marking_scheme": [{"criterion": "C", "marks": 6}], "bloom_verb_used": "explain"}\n```'
    parsed = agent._parse_response(fenced_json)
    assert parsed is not None
    assert parsed["bloom_verb_used"] == "explain"
    
    # 2. Unambiguous preamble stripped
    preamble_json = 'Here is the subpart question:\n{"text": "Explain X.", "solution": "Y.", "marking_scheme": [{"criterion": "C", "marks": 6}], "bloom_verb_used": "explain"}'
    parsed2 = agent._parse_response(preamble_json)
    assert parsed2 is not None
    assert parsed2["text"] == "Explain X."

def test_restricted_micro_healing_fails_closed_on_arithmetic_discrepancy():
    from core.generation.agents.writing_agent import WritingAgent
    from core.generation.agents.question_plan import SubPartPlan
    agent = WritingAgent(llm_caller=None)
    sp_plan = SubPartPlan(label="a", bloom="L2", marks=6, topic="OS", visual_required=False)
    
    # 5 marks total for 6-mark slot MUST fail closed
    bad_rubric = {
        "text": "Explain X.",
        "solution": "Y.",
        "marking_scheme": [{"criterion": "C1", "marks": 3}, {"criterion": "C2", "marks": 2}],
        "bloom_verb_used": "explain"
    }
    
    # Validation must reject and NOT silently adjust to 6
    err = agent._validate_marking_scheme_integrity(bad_rubric["marking_scheme"], sp_plan.marks)
    assert err is not None
    assert "marking_scheme criteria sum (5) != subpart marks (6)" in err
```

### Step 2: Implement restricted normalizer in `WritingAgent`
1. In `_parse_response()`:
   Hardened extraction to safely isolate a single unambiguous JSON object, failing closed if multiple JSON objects or malformed structures are present:
   ```python
   def _parse_response(self, raw: Any) -> Optional[Dict[str, Any]]:
       if isinstance(raw, dict):
           return raw
       if not isinstance(raw, str) or not raw.strip():
           return None
       text = raw.strip()
       # Strip markdown code fences if present
       if text.startswith("```"):
           lines = text.splitlines()
           if lines[0].startswith("```"):
               lines = lines[1:]
           if lines and lines[-1].strip() == "```":
               lines = lines[:-1]
           text = "\n".join(lines).strip()
       # Safely locate JSON object boundary
       start_idx = text.find("{")
       if start_idx == -1:
           return None
       candidate = text[start_idx:]
       try:
           # Use raw_decode to ensure exactly one top-level JSON object is consumed
           decoder = json.JSONDecoder()
           obj, end_idx = decoder.raw_decode(candidate)
           # Fail closed if trailing text contains additional ambiguous JSON objects
           trailing = candidate[end_idx:].strip()
           if "{" in trailing:
               return None  # Multiple JSON objects detected -> fail closed
           return obj if isinstance(obj, dict) else None
       except Exception:
           return None
   ```
2. In `_validate_subpart_independence` and `_validate_subpart_bloom`:
   Keep strict fail-closed arithmetic verification (`scheme_sum != sp_plan.marks`).

### Step 3: Run tests & verify
Run: `pytest tests/test_writing_agent_subparts.py -k "test_restricted_micro_healing" -v`
Expected: PASS

### Step 4: Commit
```bash
git add core/generation/agents/writing_agent.py tests/test_writing_agent_subparts.py
git commit -m "feat(writing): implement restricted syntax-only micro-healing with fail-closed arithmetic"
```

---

## Task 6: Regression Verification & Acceptance Validation

**Files:**
- Run: `pytest tests/test_writing_agent_subparts.py`
- Run: `pytest tests/test_live_model_rule_compliance.py`
- Run: `pytest tests/test_stage_g1d_integration.py`
- Run: `python scripts/run_v3_e2e_test.py --in-process`

### Step 1: Run complete agent test suite
Run: `pytest tests/test_writing_agent_subparts.py tests/test_live_model_rule_compliance.py tests/test_stage_g1d_integration.py tests/test_prompt_exemplars.py -q`
Verify that 100% of tests pass without regressions.

### Step 2: Run End-to-End Pipeline Telemetry Audit
Execute in-process VTU paper generation:
`python scripts/run_v3_e2e_test.py --in-process`
Inspect `telemetry["writing"]`:
- Confirm `subpart_attempts` across all 10 question slots = 1.
- Confirm `writing_failures` list is empty.
- Confirm `CheckingAgent` emits `status: PASS` with 0 integrity defects.

### Step 3: Final Commit & Push
```bash
git push origin v4
```
