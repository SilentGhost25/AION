# VTU Question Normalizer — 30-Question Live Assessment-Only Benchmark

## 1. Benchmark Configuration
- **Mode**: Shadow / Assessment-Only (`enable_rewrite=False`, `always_semantic_assess=True`) — **0 questions modified**.
- **Dataset**: 30 exported questions (10 per paper, 2 subparts each = 60 subparts):
  - `BEC714A` (*Satellite Communication*): `workspace/milestone2_e2e/BEC714A.pdf` + `workspace/derived/68c9fe0be752695b/artifact.json`
  - `BAD402` (*Artificial Intelligence*): `workspace/generated_papers/Pooled_BAD402.pdf` + `workspace/derived/5f3d7a3bd561c674/artifact.json`
  - `BAD601` (*Deep Learning & Reinforcement Learning*): `workspace/generated_papers/Pooled_BAD601.pdf` + `workspace/derived/5be5862a18b72b6a/artifact.json`
- **LLM Pool**: Live 4-key `PooledAPIClient` (`pool_config.json`), `60` semantic assessment calls total.

---

## 2. Aggregate Summary

| Metric | Value |
| --- | --- |
| Total Questions Assessed | 30 |
| Total Semantic LLM Calls | 60 (1 per subpart) |
| Difficulty `D1` | 3 |
| Difficulty `D2` | 17 |
| Difficulty `D3` | 7 |
| Difficulty `D4` | 3 (`BEC714A module_5_Q10`, `BAD601 module_4_Q8`, `BAD601 module_5_Q10`) |
| Difficulty `D5` | 0 |
| `ACCEPT_UNCHANGED` | 29 |
| `NORMALIZATION_REQUIRED` | 1 (`BEC714A module_2_Q3`) |

---

## 3. Key Findings

1. **Zero False Positives on Valid `D4` (`L5`/`L6`) Questions**:
   - `BEC714A module_5_Q10` (`L6`, `D4`, confidence `0.93`)
   - `BAD601 module_4_Q8` (`L5`, `D4`, confidence `0.94`)
   - `BAD601 module_5_Q10` (`L6`, `D4`, confidence `0.94`)
   All three were assessed as appropriately challenging undergraduate `L5`/`L6` questions (`normalization_required=False`, `ACCEPT_UNCHANGED`).

2. **Accurate Semantic Bloom Drift Detection (`BEC714A module_2_Q3`)**:
   - Subpart `(a)` (`6M`, contracted `L2`): *"With reference to the given diagram, explain how the velocity of satellite A at points X and Y is determined using the vis-viva equation."*
   - **Normalizer Verdict**: `verified_bloom = L3` (`MISMATCH(L3!=contracted:L2)`), `syllabus_relevance = PARTIAL_EXTRAPOLATION`, `normalization_required = True`, `status = NORMALIZATION_REQUIRED`, confidence `0.88`.
   - **Why it matters**: Lexical checking alone saw `"explain how"` and passed `L2`, whereas semantic evaluation detected that determining velocity at specific points `X` and `Y` using the vis-viva equation is an `L3` application task not explicitly grounded in the retrieved orbital-inclination/angular-momentum evidence snippets.

---

## 4. Full 30-Question Assessment Table

| Paper | Slot ID | Marks | Contracted Bloom | Verified Bloom | Difficulty | Confidence | Evidence Examined | Status | Norm Required | Subpart (a) Preview |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BEC714A | `module_1_Q1` | 10M | L1 | L1 | D1 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, state the definition of an orbit... |
| BEC714A | `module_1_Q2` | 10M | L2 | L2 | D2 | 0.94 | 6 snippets | `ACCEPT_UNCHANGED` | False | Describe the orbital conditions under which a satellite experiences an ecli... |
| BEC714A | `module_2_Q3` | 10M | L2 | **L3** | D2 | 0.88 | 6 snippets | **`NORMALIZATION_REQUIRED`** | **True** | With reference to the given diagram, explain how the velocity of satellite... |
| BEC714A | `module_2_Q4` | 10M | L3 | L3 | D2 | 0.97 | 6 snippets | `ACCEPT_UNCHANGED` | False | Calculate the velocity of a satellite at a point in an elliptical orbit... |
| BEC714A | `module_3_Q5` | 10M | L3 | L3 | D2 | 0.94 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, calculate the orbital period of a sun-... |
| BEC714A | `module_3_Q6` | 10M | L4 | L4 | D2 | 0.96 | 6 snippets | `ACCEPT_UNCHANGED` | False | Analyse the relationship between orbital period and semi-major axis... |
| BEC714A | `module_4_Q7` | 10M | L4 | L4 | D3 | 0.89 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, analyse the structural relationship... |
| BEC714A | `module_4_Q8` | 10M | L5 | L5 | D3 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | Evaluate the suitability of applying a perigee-raising thrust at perigee... |
| BEC714A | `module_5_Q9` | 10M | L5 | L5 | D3 | 0.85 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, evaluate the suitability of operating... |
| BEC714A | `module_5_Q10` | 10M | L6 | L6 | **D4** | 0.93 | 6 snippets | `ACCEPT_UNCHANGED` | False | Design a link-budget model for a geostationary satellite downlink... |
| BAD402 | `module_1_Q1` | 10M | L1 | L1 | D1 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, state the four categories of views... |
| BAD402 | `module_1_Q2` | 10M | L2 | L2 | D2 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | Describe the capabilities a computer must possess to exhibit intelligent... |
| BAD402 | `module_2_Q3` | 10M | L2 | L2 | D2 | 0.91 | 6 snippets | `ACCEPT_UNCHANGED` | False | Describe the evolution of artificial intelligence from 1952 to 1979... |
| BAD402 | `module_2_Q4` | 10M | L3 | L3 | D2 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | Determine the minimum number of independent experimental trials required... |
| BAD402 | `module_3_Q5` | 10M | L3 | L3 | D2 | 0.92 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, construct the complete agent function... |
| BAD402 | `module_3_Q6` | 10M | L4 | L4 | D2 | 0.93 | 6 snippets | `ACCEPT_UNCHANGED` | False | Compare the rationality of a utility based agent and a goal based agent... |
| BAD402 | `module_4_Q7` | 10M | L4 | L4 | D2 | 0.88 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, analyse the structural relationship... |
| BAD402 | `module_4_Q8` | 10M | L5 | L5 | D3 | 0.96 | 6 snippets | `ACCEPT_UNCHANGED` | False | Evaluate the suitability of a simple reflex agent for a static and discrete... |
| BAD402 | `module_5_Q9` | 10M | L5 | L5 | D3 | 0.85 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, evaluate the suitability of the model... |
| BAD402 | `module_5_Q10` | 10M | L6 | L6 | D3 | 0.93 | 6 snippets | `ACCEPT_UNCHANGED` | False | Design a utility based agent architecture for an autonomous delivery drone... |
| BAD601 | `module_1_Q1` | 10M | L1 | L1 | D1 | 0.96 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, state the defining characteristic... |
| BAD601 | `module_1_Q2` | 10M | L2 | L2 | D2 | 0.93 | 6 snippets | `ACCEPT_UNCHANGED` | False | Explain how a semi supervised learning algorithm can use a small labeled... |
| BAD601 | `module_2_Q3` | 10M | L2 | L2 | D2 | 0.92 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, explain how high variance in a model... |
| BAD601 | `module_2_Q4` | 10M | L3 | L3 | D2 | 0.98 | 6 snippets | `ACCEPT_UNCHANGED` | False | Calculate the bias and variance of a regression model for a single data... |
| BAD601 | `module_3_Q5` | 10M | L3 | L3 | D2 | 0.95 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, calculate the precision and recall... |
| BAD601 | `module_3_Q6` | 10M | L4 | L4 | D3 | 0.96 | 6 snippets | `ACCEPT_UNCHANGED` | False | Analyse the effect of varying minibatch size on gradient variance... |
| BAD601 | `module_4_Q7` | 10M | L4 | L4 | D2 | 0.91 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, analyse the relationship between... |
| BAD601 | `module_4_Q8` | 10M | L5 | L5 | **D4** | 0.94 | 6 snippets | `ACCEPT_UNCHANGED` | False | Evaluate the suitability of Adam optimization for training deep neural... |
| BAD601 | `module_5_Q9` | 10M | L5 | L5 | D2 | 0.93 | 6 snippets | `ACCEPT_UNCHANGED` | False | With reference to the given diagram, evaluate the suitability of treating... |
| BAD601 | `module_5_Q10` | 10M | L6 | L6 | **D4** | 0.94 | 6 snippets | `ACCEPT_UNCHANGED` | False | Design a minibatch sizing policy for training a deep convolutional neural... |

---

## 5. Recommendation
The 30-question shadow benchmark demonstrates strong calibration accuracy (`0` false positives on `D4` `L5`/`L6` questions, `1` genuine semantic Bloom drift caught on `BEC714A module_2_Q3`). Keep `enable_rewrite=False` as the default until you have reviewed this evaluation and explicitly authorize enabling bounded active normalization (`AION_NORMALIZER_REWRITE=true`).
