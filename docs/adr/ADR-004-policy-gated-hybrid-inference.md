# Architecture Decision Record (ADR-004)
# Policy-Gated Hybrid Inference & Data Disclosure Boundaries

* **Status:** Proposed / Under Architectural Review
* **Date:** 2026-11-30
* **Author:** DeepMind Agent (Antigravity) & User Architecture Review
* **Deciders:** Core Engineering Team, Institutional Compliance
* **Supersedes:** `docs/plans/2026-11-29-first-try-generation-hardening.md` (hybrid expansion scope)

---

## 1. Context & Problem Statement

AION currently employs a local-first generation architecture running on an on-premise GPU host via vLLM (`Qwen/Qwen2.5-14B-Instruct-AWQ`). While the five-agent pipeline (`PlanningAgent` $\rightarrow$ `WritingAgent` $\rightarrow$ `EvaluationAgent` $\rightarrow$ `RefinementAgent` $\rightarrow$ `CheckingAgent`) and validation gates are functional and robust, asking a quantized 14B model to simultaneously handle creative problem formulation, complex mathematical reasoning, strict Bloom taxonomy adherence, JSON grammar compliance, and multi-part rubric arithmetic introduces generation bottlenecks on Attempt 1.

External cloud reasoning models (e.g., Llama-3.3-70B on Groq, Mistral Large on NVIDIA NIM, Gemini) demonstrate higher zero-shot instructional adherence and pedagogical rubric partitioning. However, routing generation to external providers introduces severe institutional compliance, legal, and operational risks:
1. **Confidentiality & IP Risk:** Proprietary question banks, unpublished exam items, model answer keys, syllabus course packs, and institutional metadata must not be disclosed to third-party providers.
2. **False Assumptions of Anonymization:** Simply stripping college names, course codes (`BCS303`), or university titles does not anonymize proprietary institutional problems, specialized lab scenarios, or unique numerical parameters.
3. **Retention vs. Authorization:** A commercial Zero Data Retention (ZDR) agreement is merely a technical retention guarantee—it does **not** constitute legal authorization from university boards (VTU) to transmit academic assets.
4. **Grounding Void:** A cloud model that never receives confidential local source material cannot ground its output in that material. Passing structural validation does not equal source provenance.

We require an architectural policy that preserves the local-first default, establishes clear data disclosure boundaries, and treats external cloud reasoning strictly as an optional, policy-controlled provider without rewriting or bypassing AION's five-agent pipeline.

---

## 2. Decision: Policy-Gated Hybrid Architecture

We will retain the **local-first AION architecture as the mandatory production baseline**. Cloud inference will not be enabled as a default generation path. Instead, cloud reasoning will be integrated strictly as a **policy-controlled, provider-independent reasoning layer** governed by a fail-closed Data Disclosure Policy Gate.

```
                     [ Planning & Evidence Layer ]
         QuestionPlan · CO/RBTL · KnowledgeUnits · EvidencePlanner
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │   DATA DISCLOSURE POLICY GATE    │
                 │   - Classify Payload             │
                 │   - Verify Disclosure Boundary   │
                 │   - Enforce Prohibited Denials   │
                 └──────────────────────────────────┘
                       │                     │
      [POLICY: PROHIBITED]                 [POLICY: APPROVED]
                       │                     │
                       ▼                     ▼
       ┌────────────────────────┐   ┌────────────────────────┐
       │   Local Provider       │   │ Approved Cloud Provider│
       │   (vLLM 14B / 32B)     │   │ (Groq / NIM / Azure)   │
       │   Confidential/Airgap  │   │ Abstract Reasoning ONLY│
       └────────────────────────┘   └────────────────────────┘
                       │                     │
                       │             (Untrusted Payload)
                       │                     │
                       ▼                     ▼
                 ┌──────────────────────────────────┐
                 │ Local Evidence & Solving Layer   │
                 │ - Local Evidence Binding         │
                 │ - Deterministic SymPy Solver     │
                 │ - Provenance Verification Gate   │
                 │ - Academic Rubric Synthesizer    │
                 │ - CheckingAgent Fail-Closed Gate │
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │ Local Document Assembly & Export │
                 │ DOCX / PDF / Audit Certification │
                 └──────────────────────────────────┘
```

---

## 3. Data Classification & Disclosure Policy

Every request entering the inference dispatch pipeline must be classified according to three strict tiers:

| Tier | Classification | Content Definitions | Permitted Inference Provider |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **Strictly Confidential** | Institutional question banks, unpublished exam papers, official answer keys, internal textbook excerpts, student/faculty data, syllabus source PDFs, proprietary lab setups. | **Local Provider ONLY** (`vLLM`). Transmission to any cloud endpoint is strictly prohibited. |
| **Tier 2** | **Abstract Academic** | Generalized problem scaffolding, standard mathematical problem structures, open theoretical concept queries without institutional grounding or proprietary scenarios. | **Cloud Provider Eligible** (only when explicitly enabled via configuration and verified under institutional authorization). |
| **Tier 3** | **Public Domain** | Standard Bloom taxonomy definitions, generic grammar rules, public syllabus titles, standard Python/JSON schemas. | **Local or Cloud Eligible**. |

### The Non-Bypassable Policy Gate
1. The Policy Gate is placed upstream of all network dispatching in `core/api/policy_gate.py`.
2. The provider selection layer (`APIRouter` / `RobustLLMCallerAdapter`) has **no authority** to override the Policy Gate.
3. If a request contains Tier 1 data, or if its classification cannot be conclusively determined as Tier 2/3, the gate **fails closed** to the Local Provider.
4. **No Automatic Cloud Fallback:** If the Local Provider fails or times out, the system **must not** silently forward the request to an external cloud model.

---

## 4. Contractual Separation: Abstract Scaffolding vs. Deterministic Local Solving

To solve the dual problems of LLM arithmetic hallucinations and external data leakage, numerical and analytical generation is separated into two decoupled stages:

### Phase 1: Abstract Problem Formulation (Cloud or Local Reasoning)
* The reasoning provider proposes only an **abstract structural problem template** (e.g., protocol rules, parameters to be solved, formula relationships).
* The reasoning provider is **prohibited** from inventing unverified numerical ground truths.

### Phase 2: Local Deterministic Solving & Evidence Binding (Strictly Local)
* **Local Numerical Engine (`core/numerical_engine.py`):** Selects valid parameter values, verifies convergence, and computes the exact mathematical answer using `SymPy`.
* **Local Evidence Binding:** The local pipeline queries local `KnowledgeUnits` and verifies whether the proposed problem statements are supported by curriculum materials.
* **Untrusted Input Invariant:** Cloud-generated output is classified as **untrusted candidate text**. It is never assigned local evidence provenance (`evidence_block_ids`) simply because it passed JSON syntax validation.
* **Deterministic Rubrics:** Marking schemes are synthesized and balanced locally using `_generate_pedagogical_marking_scheme()` to ensure integer sums match slot mark contracts ($6=2+2+2$, $4=1+1+1+1$).

---

## 5. Mandatory Operational & Security Controls

1. **Audit Logging Without Data Leakage:**
   * Prompts and responses sent to external providers must be audited locally, but **confidential local source content must never be logged to external observability platforms** (e.g., third-party trace collectors).
2. **Provider-Specific Terms Verification:**
   * Cloud endpoints are not authorized merely by setting an environment variable. Each provider configuration must record verified contractual parameters:
     * Contractual Zero Data Retention (ZDR) status and eligible endpoints.
     * Applicable data residency regulations (e.g., India-resident data centers where required).
     * Subprocessor audit commitments.
3. **Institutional Authority Check:**
   * A configuration flag `AION_ALLOW_EXTERNAL_REASONING=false` is enforced by default. Enabling cloud routing requires written sign-off from the examination authority.

---

## 6. Implementation & Sequencing Roadmap

We adopt an evidence-based, incremental execution roadmap:

| Phase | Milestone | Objective | Success Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Server Handshake & Local Baseline** | Execute the authorized 15-probe baseline telemetry capture on `AIML1@testing` via vLLM. | Measure actual local Attempt-1 pass rate, rejection categories, and latency across Modules 1–5. |
| **Phase 2** | **Threat Modeling & Policy Gate Specification** | Implement `core/api/policy_gate.py` with the 3-tier classification and fail-closed rules. | Unit tests prove 100% interception of proprietary content and zero silent fallbacks. |
| **Phase 3** | **Abstract Scaffolding Prototype** | Prototype Strategy B (Abstract scaffolding + Local SymPy solving) using public synthetic benchmarks only. | Deterministic numerical accuracy reaches 100% on complex engineering questions. |
| **Phase 4** | **Comparative Quality Benchmark** | Evaluate Quality, Grounding, and Latency across: (1) Baseline Local 14B, (2) Prompt-Hardened Local 14B, (3) Hybrid Scaffolded Model. | Data-driven decision on whether hybrid routing delivers statistically significant improvement. |
| **Phase 5** | **Local Distillation / LoRA (Deferred)** | If cloud scaffolding proves superior, use synthetic pairs to fine-tune the local 14B model for pure offline operation. | Offline fine-tuned model matches cloud structural compliance. |

---

## 7. Consequences & Trade-offs

### Positive
* **Zero Disruption to Existing Pipeline:** The 5-agent orchestrator, `WritingAgent`, and `CheckingAgent` remain unchanged.
* **Guaranteed Institutional Confidentiality:** Raw curriculum PDFs, exam keys, and student data are physically quarantined to the local server.
* **Deterministic Correctness:** Math calculations are removed from LLMs and governed by formal algebraic solvers (`SymPy`).
* **Verifiable Compliance:** Provides auditable proof for university boards (VTU) that no confidential items are held in external caches.

### Negative / Trade-offs
* **Local Model Limitations Remain on Baseline:** Until parameter synthesis and prompt hardening are tuned, local-only 14B generation will require careful retry budgets on complex slots.
* **Development Overhead:** Requires building and maintaining formal classification rules in the Policy Gate rather than simply routing all calls to cloud APIs.
