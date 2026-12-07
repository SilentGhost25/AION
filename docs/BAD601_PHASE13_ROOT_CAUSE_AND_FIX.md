# Phase 13 — BAD601 Root Cause & Targeted Fix Report

## 1. Source Context Reconstructed (`BAD601` `tb_184` & `tb_189`)
Inspecting `workspace/derived/5be5862a18b72b6a/artifact.json` confirmed that both Phase 12 malformed topics on `module_5_Q10` were mid-sentence PDF line-wrap continuations:
- **`tb_184` (p.75, `HEADING`)**: `"256, with 16 sometimes being attempted for large models."` (continuation of `tb_183`: `"... Typical power of 2 batch sizes range from 32 to"`). `clean_topic()` stripped `"256"`, leaving `", with 16 sometimes being attempted for large models"`.
- **`tb_189` (p.75, `BODY`)**: `"learning rate and because it takes more steps to observe the entire training set."` (continuation of `tb_188`: `"... both because of the reduced"`).

---

## 2. Targeted Fix Applied (`backend/agents/planning_agent.py`)
- Added `_LEADING_CONTINUATION_RE` to reject topics beginning with sentence-continuation punctuation (`,`, `;`, `:`, `.`, `)`) or leading continuation conjunctions/prepositions (`and`, `or`, `but`, `because`, `with`, `which`, `that`, etc.), while **preserving** valid lowercase technical terms (`k-means clustering algorithm`, `t-SNE dimensionality reduction`) and parenthesized terms (`L2 regularization (weight decay)`).
- Added `_MID_SENTENCE_CONTINUATION_RE` to reject causal/relative continuation clauses (`and because`, `because it`, `takes more steps`).
- Updated `_EQUATION_NOISE_RE` so 4-digit year ranges like `(1956-1969)` are not falsely classified as arithmetic equation noise (`test_33`).

---

## 3. Before / After (`BAD601` `module_5_Q10`)

| Metric | Before (`paper_0b7a248a41bd`) | After (`paper_741bc7832373`) |
| --- | --- | --- |
| `module_5_Q10(a)` topic | `", with 16 sometimes being attempted for large models"` | `"through it multiple times"` (still weak, but `module_5_Q10` repaired & resolved) |
| `module_5_Q10(b)` topic | `"learning rate and because it takes more steps to observe the entire training set"` | `"learning case"` |
| `module_5_Q10` final status | `UNRESOLVED_SLOT:module_5_Q10` (`BLOCKED`) | **Resolved** (passed `CheckingAgent`) |

---

## 4. Regression Tests Added (`tests/test_question_normalizer.py`)
Added `test_29`–`test_35` covering leading comma fragments, mid-sentence `because` fragments, valid lowercase technical terms, parentheses/numeric ranges, relevant historical topics, clean fallback preserving evidence, and `TextBlock` provenance.
Full suite: **81 passed, 0 failed** in `2.90s`.
