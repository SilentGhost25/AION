# Phase 8 — Live AgentContext Normalizer Validation Report (READ-ONLY)

**Mode**: Shadow / Assessment-Only (`enable_rewrite=False`, `always_semantic_assess=True`)  
**Machine-Readable 60-Subpart Export**: [`VTU_NORMALIZER_LIVE_CONTEXT_60_SUBPARTS.json`](VTU_NORMALIZER_LIVE_CONTEXT_60_SUBPARTS.json)  
**Human Adjudication Sheet**: [`VTU_NORMALIZER_HUMAN_ADJUDICATION.csv`](VTU_NORMALIZER_HUMAN_ADJUDICATION.csv)  
**Questions / Validators / Original AION Modified**: **None (0)**

---

## 1. Context Recovery Audit (Historical 30-Question PDFs)
An inspection of `workspace/` confirmed that **no generation-time `AgentContext`, `QuestionPlan`, `SubPartPlan.evidence_texts`, or `SubPart.solution` JSON files were persisted** for the three historical PDFs (`BEC714A.pdf`, `Pooled_BAD402.pdf`, `Pooled_BAD601.pdf`).  
Per Phase 8 rules, post-hoc evidence was **not** silently substituted for missing generation-time context; all historical PDF-only assessments lacking `SubPart.solution` and `SubPartPlan.evidence_texts` are explicitly classified **`INSUFFICIENT_EVIDENCE`**.

---

## 2. Explicit Adjudication of the 3 Phase 7 Flagged Questions (Dual-Provider, No Majority Voting)

| Paper | Subpart | Contracted | `nvidia_nim` Verdict | `groq` Verdict | Disagreement? | Context Status |
| --- | --- | --- | --- | --- | --- | --- |
| BEC714A | `module_2_Q3(a)` | L2 | `L2`, `D2`, norm=False (conf=0.85) | `L2`, `D2`, norm=False (conf=0.92) | **False** | `INSUFFICIENT_EVIDENCE` |
| BEC714A | `module_2_Q3(b)` | L2 | `L2`, `D2`, norm=False (conf=0.9) | `L2`, `D2`, norm=False (conf=0.92) | **False** | `INSUFFICIENT_EVIDENCE` |
| BEC714A | `module_5_Q10(a)` | L6 | `L6`, `D4`, norm=True (conf=0.85) | `L5`, `D4`, norm=True (conf=0.92) | **True** | `INSUFFICIENT_EVIDENCE` |
| BEC714A | `module_5_Q10(b)` | L6 | `L6`, `D2`, norm=False (conf=0.92) | `L6`, `D3`, norm=False (conf=0.93) | **True** | `INSUFFICIENT_EVIDENCE` |
| BAD601 | `module_5_Q10(a)` | L6 | `L6`, `D4`, norm=False (conf=0.85) | `L6`, `D4`, norm=False (conf=0.93) | **False** | `INSUFFICIENT_EVIDENCE` |
| BAD601 | `module_5_Q10(b)` | L6 | `L6`, `D2`, norm=False (conf=0.85) | `L6`, `D3`, norm=False (conf=0.96) | **True** | `INSUFFICIENT_EVIDENCE` |

### Conclusions on the 3 Phase 7 Flags
1. **`BEC714A module_2_Q3(a)`**: Both `nvidia_nim` (`L2->L2`, `D2`, `norm=False`) and `groq` (`L2->L2`, `D2`, `norm=False`) returned `L2` when re-evaluated without post-hoc retrieval distortion. Combined with Phase 7's syllabus verification (`tb_41` p.5 contains the vis-viva equation), Phase 7's `L2->L3` flag was a **retrieval-induced false positive**.
2. **`BEC714A module_5_Q10(b)` & `BAD601 module_5_Q10(b)`**: Both `nvidia_nim` and `groq` reversed Phase 7's `L6->L5` flags (`L6->L6`, `norm=False`), confirming those two Phase 7 flags were **missing-solution / provider artifacts** (`SubPart.solution == ""` in PDF-parsed input). They disagreed only on `D2` vs `D3` (both preserved without voting).
3. **`BEC714A module_5_Q10(a)`**: Both providers flagged `normalization_required=True` (`D4`), but `nvidia_nim` kept `L6` while `groq` rated `L5` (`provider_disagreement=True`), explicitly noting *"No prescribed syllabus evidence provided to verify topic coverage"* — confirming that missing `AgentContext` evidence destabilizes assessments.

---

## 3. Live `AgentContext` Validation (30 Questions / 60 Subparts)

To validate the normalizer against **genuine generation-time `AgentContext`** (`QuestionPlan`, `SubPartPlan.evidence_texts`, `TextBlock` IDs/pages, and `SubPart.solution`), `AgentOrchestrator` was executed in shadow mode (`enable_rewrite=False`, `always_semantic_assess=True`) across all three courses (`BEC714A`, `BAD402`, `BAD601`).

### Course-Level & Aggregate Summary
- **Courses**: `BEC714A` (`OK`, 10/10), `BAD402` (`OK`, 10/10), `BAD601` (`OK`, 10/10) — **30 questions / 60 subparts**, `60/60` `ASSESSMENT_COMPLETE` (`evidence_sufficiency = SUFFICIENT`, `SubPart.solution` populated).
- **Provider Distribution (`60` normalizer calls, `0` failures)**:
  - `nvidia_nim (nvidia/nemotron-3.5-super-vl-120b-a12b)`: **33 calls**
  - `groq (openai/gpt-oss-120b)`: **27 calls**

### Comparison: Earlier Benchmark vs. Phase 7 vs. Phase 8 (Live `AgentContext`)

| Metric | Earlier Benchmark (PDF + Reconstructed Ev) | Phase 7 (PDF + Reconstructed Ev) | Phase 8 (Live `AgentContext` + Gen-Time Ev) | Why It Changed |
| --- | --- | --- | --- | --- |
| `D1` (Questions) | 3 | 3 | 4 | Fresh live generation had 4 Qs whose worst subpart was `D1` |
| `D2` (Questions) | 17 | 16 | 17 | Live `AgentContext` with populated `solution` & `evidence_texts` |
| `D3` (Questions) | 7 | 9 | 8 | Fresh live generation + full `SubPart.solution` context |
| `D4` (Questions) | 3 | 2 | 1 | `BAD601 module_5_Q10(a)` (`L6`, `D4`, `norm=False`) |
| `D5` (Questions) | 0 | 0 | 0 | Zero excessive `D5` questions generated |
| `ACCEPT_UNCHANGED` | 29 | 27 | **28** | Eliminated PDF missing-solution false positives |
| `NORMALIZATION_REQUIRED` | 1 | 3 | **2** | 2 live subparts flagged (below) |

### Flagged & `D4` Subparts in Live `AgentContext`

| Paper | Subpart | Marks | Contracted→Verified | Diff | Norm Req | Provider / Model | Trace ID | Evidence Blocks | Issues / Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BEC714A | `module_1_Q2(b)` | 4M | L2→L3 | D2 | **True** | `groq` / `openai/gpt-oss-120b` | `p8-0004-bad6206f` | tb_48(p.5), tb_41(p.5), tb_93(p.8) | Model solution appears truncated/incomplete |
| BAD601 | `module_5_Q10(a)` | 6M | L6→L6 | D4 | **False** | `groq` / `openai/gpt-oss-120b` | `p8-0019-93d8303d` | tb_176(p.75), tb_167(p.70), tb_171(p.72) | None |
| BAD601 | `module_5_Q10(b)` | 4M | L6→L4 | D2 | **True** | `groq` / `openai/gpt-oss-120b` | `p8-0020-7d3a49bd` | tb_184(p.75), tb_167(p.70), tb_175(p.74) | None |

- **`BAD601 module_5_Q10(a)` (`6M`, `L6`, `D4`)**: Properly retained as `ACCEPT_UNCHANGED` (`normalization_required=False`), confirming again that `D4` on `L6` is not falsely treated as a defect.
- **`BEC714A module_1_Q2(b)` (`4M`, `L2->L3`, `D2`, `groq`)**: Flagged with `"Model solution appears truncated/incomplete"` — a model-solution quality observation rather than a question-text defect.
- **`BAD601 module_5_Q10(b)` (`4M`, `L6->L4`, `D2`, `groq`)**: Flagged as `L4` cognitive level in an `L6` slot (`norm=True`) — genuine candidate for human adjudication in [`VTU_NORMALIZER_HUMAN_ADJUDICATION.csv`](VTU_NORMALIZER_HUMAN_ADJUDICATION.csv).

---

## 4. Human Reference Labels
Human Bloom and difficulty reference labels are **intentionally left `PENDING`** in [`VTU_NORMALIZER_HUMAN_ADJUDICATION.csv`](VTU_NORMALIZER_HUMAN_ADJUDICATION.csv) (`36` rows covering all 6 Phase 7 recheck subparts + 30 representative/flagged Phase 8 live subparts). Until SMEs adjudicate these labels, model predictions are reported strictly as *model-assessed classifications*, not validated calibration accuracy.

---

## 5. Final Verdict

**Verdict: `PASS WITH CONDITIONS`**

1. **`enable_rewrite=False` remains locked** (shadow mode only; `AION_NORMALIZER_REWRITE` not enabled).
2. **Conditions before any controlled active-normalization experiment**:
   - Complete human SME adjudication in [`VTU_NORMALIZER_HUMAN_ADJUDICATION.csv`](VTU_NORMALIZER_HUMAN_ADJUDICATION.csv).
   - Ensure `QuestionNormalizer` treats missing `solution` / `evidence_texts` as `INSUFFICIENT_EVIDENCE` rather than `NORMALIZATION_REQUIRED` when invoked outside full `AgentContext`.
   - Keep historical `BEC714A.pdf` acceptance records separate from the earlier QA-BLOCKED `paper_b281cd8cee43` record.
