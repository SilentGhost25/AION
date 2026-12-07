# Phase 15B — Topic Suitability & Candidate Quality Fix Report

## 1. Changed Files
- `backend/agents/planning_agent.py`
- `tests/test_phase15b_planning_suitability.py` (`8` new focused tests)

---

## 2. Root-Cause-to-Fix Mapping

| Phase 15A Finding | Fix Implemented (`backend/agents/planning_agent.py`) |
| --- | --- |
| **Adjacent split equation fragments** (`tb_1004` `'6378 sin{cos−1(cos 60◦cos 20◦)}'` where `=` was in `tb_1003`) | Added `_is_split_equation_block(prev_blk, blk)` inspecting only the immediately preceding `TextBlock` on the same page, plus `_SYMBOLIC_EXPR_RE` to reject trig/symbolic fragments while preserving valid mathematical headings (`"Kepler's First Law"`, `"Cosine Similarity Metric"`). |
| **Trailing-verb lead-ins & worked-example prose** (`'This gives'`, `'Substituting the value of rp from these equations gives'`, `'Solving this quadratic equation gives two solutions'`) | Extended `_TRAILING_FRAGMENT_RE` with `gives\|yields\|becomes\|equals\|shows\|states\|implies\|obtains` and added `_WORKED_EXAMPLE_PROSE_RE`. |
| **Figure sentences & bibliography headings** (`'Figure 3.17 shows...'`, `'Internet Sites'`) | Added `_FIGURE_SENTENCE_RE` (`^fig(?:ure)?\.?\s*\d+`) and added `'internet sites'`, `'web links'`, `'further study'`, `'online resources'` to `_NON_TECHNICAL_TOPICS`. |
| **L3 topic-to-Bloom suitability** (`BAD402` timeline-only topic in `L3` slot) | Added `_supports_l3_application(topic, ev_texts)` checking `topic` + primary evidence for quantitative/procedural/algorithmic cues (`_L3_APPLICATION_CUE_RE`). Prefers suitable L3 topics when available and records `insufficient_l3_evidence_slots` and `fallback_modules` in telemetry instead of inventing parameters or downgrading Bloom. |

---

## 3. Focused Tests (`tests/test_phase15b_planning_suitability.py`)
All **8** focused tests pass:
1. `test_01_historical_timeline_only_rejected_for_l3_when_technical_exists`
2. `test_02_historical_topic_with_genuine_technical_evidence_allowed_for_l3`
3. `test_03_conceptual_topic_without_application_evidence_not_forced_into_l3`
4. `test_04_no_suitable_l3_topic_reports_insufficient_l3_evidence_explicitly`
5. `test_05_split_equation_across_adjacent_textblocks_rejected_preserving_evidence`
6. `test_06_bec714a_trailing_verbs_figure_sentences_and_internet_sites_rejected`
7. `test_07_valid_mathematical_and_technical_topics_preserved`
8. `test_08_no_suitable_candidate_triggers_explicit_fallback_telemetry`
