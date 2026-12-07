# Phase 16B — Evidence Reconstruction, Unicode Math Matching & L3 Recognition

**Date:** 2026-12-05  
**Scope:** Planning-layer evidence reconstruction, NFKC Unicode math tokenization, and structured multi-step procedural L3 recognition without modifying `backend/extraction/extractor.py` or weakening fail-closed validation.

---

## 1. Architectural Changes

All changes were kept narrowly in the planning and diagnostics layers:

1. **`backend/agents/contracts.py`**
   - Added optional provenance fields to `SubPartPlan`:
     - `evidence_block_ids: Tuple[Tuple[str, ...], ...] = ()`
     - `evidence_pages: Tuple[Tuple[int, ...], ...] = ()`
   - Existing `evidence_texts: Tuple[str, ...]` contract remains intact and backwards-compatible.

2. **`backend/agents/planning_agent.py`**
   - **Unicode-Aware Matching (`_normalize_for_matching`, `_tokenize_for_matching`):**
     - Applies `unicodedata.normalize("NFKC", text)` + CamelCase splitting (`TotalError` -> `Total Error`) + alpha-stem extraction (`Bias2` -> `bias`) **only** during matching/tokenization in `_select_evidence_for_topic()`, `_select_evidence_items_for_topic()`, and `_supports_l3_application()`.
     - Original `TextBlock.text` and `evidence_texts` are never overwritten or altered.
   - **Planning-Layer Procedural Reconstruction (`_extract_module_topics_and_evidence_items`, `_can_merge_procedural_block`):**
     - Operates strictly within a single module's `[p_start, p_end]` page span (never merges across modules).
     - When a `BODY` block starts a numbered procedure (`1. ...`), adjacent `BODY` blocks within `page_diff <= 1` that continue the sequential numbering (`2.`, `3.`, ...) or complete a mid-sentence continuation are reconstructed into a `_EvidenceItem(text, block_ids, pages, is_reconstructed=True)` up to `1200` chars.
     - Refuses to merge across `HEADING` blocks, bibliography/summary boundaries, or separate `Problem`/`Example` blocks (`_NON_MERGE_BOUNDARY_RE`).
     - Preserves original `artifact.text_blocks` intact and records constituent `block_ids` and `pages` on `SubPartPlan`.
   - **Structured Procedural L3 Recognition (`_has_structured_technical_procedure`):**
     - Requires either `>= 3` sequential numbered steps (`1.`, `2.`, `3.`) or an explicit procedural lead-in (`here's how it works`, `steps to`, `procedure:`, `algorithm:`) with `>= 2` sequential steps.
     - Rejects historical timelines (`_HISTORICAL_EVENT_RE`) and generic numbered lists lacking `>= 2` distinct technical execution verbs (`_TECH_EXECUTION_VERBS_RE`).

3. **`backend/diagnostics/run_diagnostics.py`**
   - Updated `_map_evidence_refs()` to emit `block_id`, `constituent_block_ids`, `page`, and `pages` from `SubPartPlan.evidence_block_ids` and `SubPartPlan.evidence_pages` when present, falling back to substring matching when absent.

---

## 2. Regression Test Verification

**Command:** `python -m pytest tests -q`  
**Result:** **`124 passed`** (`0` failed, `0` skipped; `111` existing + `13` new tests in [test_phase16b_evidence_reconstruction.py](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/tests/test_phase16b_evidence_reconstruction.py)):

1. `BAD601` Module 2 K-fold procedure (`tb_82`–`tb_85`, `p. 28`) reconstructed and accepted by `PlanningAgent`.
2. Unicode bold `TotalError` equation (`𝐓𝐨𝐭𝐚𝐥𝐄𝐫𝐫𝐨𝐫= 𝐁𝐢𝐚𝐬𝟐+ 𝐕𝐚𝐫𝐢𝐚𝐧𝐜𝐞+ 𝐈𝐫𝐫𝐞𝐝𝐮𝐜𝐢𝐛𝐥𝐞𝐄𝐫𝐫𝐨𝐫`) matched via NFKC without mutating source text.
3. KNN `K=3` example recognized as L3 evidence.
4. Numbered technical procedure qualifies when substantively grounded.
5. Numbered historical narrative (`1943`, `1956`, `1969`) rejected.
6. Generic numbered list without technical execution verbs rejected.
7. Unrelated adjacent `TextBlock`s (`HEADING` separator) not merged.
8. Cross-module evidence never merged.
9. Original `TextBlock` IDs and page provenance preserved in `_map_evidence_refs()`.
10. `BAD601` Module 3 remains `planning_insufficient=True`.
11. `BAD402` Module 2 remains `planning_insufficient=True`.
12. `BAD402` Module 3 remains `planning_insufficient=False`.
13. `BEC714A` topic selection (`Effect of Altitude` / `Effect of Latitude`) remains intact (`insufficient_l3_evidence_slots == []`).
