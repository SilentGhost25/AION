#!/usr/bin/env python3
"""
scripts/capture_live_attempt1_telemetry.py

Empirical Attempt-1 Telemetry Capture Script for AION.
Captures real-world Attempt-1 LLM generation outputs and records their exact
validation verdicts using production validation components, with zero retries
and zero modifications to production code.

Scope & Invariants:
1. READ-ONLY: Does not modify WritingAgent, prompts, contracts, or production files.
2. STRICT SINGLE INFERENCE DISCIPLINE: RobustLLMCaller performs exactly one HTTP post
   per call (no internal retries). Verified by inspection of core/generation/robust_llm_caller.py.
3. EXACT EVIDENCE LOGGING: Records raw string, redacted prompt_used, schema_used, model
   identifier, seed, temperature, and validator rejection category.
4. PER-PROBE FAULT ISOLATION: Each inference call is wrapped in exception handling;
   transport errors or socket drops are recorded as CALLER_ERROR without terminating the run.
5. UNIFORM DATA PROTECTION: Applies recursive redaction across raw outputs, prompts,
   parsed trees, and schema objects, stripping credentials, API tokens, and userinfo.
6. COMPLETE BACKEND METADATA: Queries and records engine version (/version), active
   model catalog (/v1/models or /api/tags), and roundtrip handshake latency.
7. CONTROLLED DIAGNOSTIC SAMPLE (LIMITATION): Evaluates 15 balanced diagnostic slots
   across all 5 VTU modules (L1-L4, 4M, 6M, 8M, 10M). Documented as a controlled sample,
   not an unbounded general workload.
8. SIBLING INDEPENDENCE LIMITATION: Isolated probes pass an empty sibling list ([]).
   Cross-subpart reference and chaining detection across multiple real subparts
   (e.g. 'Referring to part (a)...') are NOT exercised by isolated single-slot probes.
9. PRODUCTION VALIDATOR FIDELITY: Directly invokes WritingAgent._generate_structured_subparts()
   with max_attempts=1. Exercises the complete production validation sequence (JSON parsing,
   marking scheme criteria & integer checks & sum, raw artifacts, opening verb consistency,
   Bloom verbs, cognitive depth, single topic, text cleaning, projections, and structural
   invariants) without any duplicated or reconstructed validator logic.
"""

import argparse
import datetime
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.generation.robust_llm_caller import RobustLLMCaller, LLMRequest
from core.generation.agents.writing_agent import (
    WritingAgent,
    GenerationFailed,
)
from core.generation.agents.question_plan import QuestionPlan, SubPartPlan, PlanStatus
from core.generation.assessment_config import capture_rule_snapshot


def _redact_sensitive(text: str) -> str:
    """Redact API keys, tokens, or credentials from raw strings and URLs."""
    if not isinstance(text, str):
        return text
    # Redact URL userinfo like http://user:pass@host
    redacted = re.sub(r"://([^:]+):([^@]+)@", r"://[REDACTED]:[REDACTED]@", text)
    # Redact common bearer tokens or keys
    redacted = re.sub(r"(bearer\s+)[a-zA-Z0-9_\-\.]{8,}", r"\1[REDACTED]", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"(key=)[a-zA-Z0-9_\-\.]{8,}", r"\1[REDACTED]", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"(token=)[a-zA-Z0-9_\-\.]{8,}", r"\1[REDACTED]", redacted, flags=re.IGNORECASE)
    return redacted


def _redact_sensitive_obj(obj: Any) -> Any:
    """Recursively redact sensitive tokens across dictionary, list, and string structures."""
    if isinstance(obj, str):
        return _redact_sensitive(obj)
    elif isinstance(obj, dict):
        return {_redact_sensitive(str(k)): _redact_sensitive_obj(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_redact_sensitive_obj(item) for item in obj]
    return obj


def _probe_server_metadata(backend: str, host: str) -> Dict[str, Any]:
    """
    Explicitly capture backend engine metadata: server version, available model catalog,
    and roundtrip ping latency.
    """
    import urllib.request
    import urllib.error

    meta: Dict[str, Any] = {
        "reachable": False,
        "endpoint_sanitized": _redact_sensitive(host),
        "backend": backend,
        "server_version": "unknown",
        "models_available": [],
        "latency_ms": None,
        "error": None,
    }

    t0 = time.monotonic()
    try:
        # 1. Version probe
        try:
            v_req = urllib.request.Request(f"{host}/version", headers={"User-Agent": "AION-Telemetry"})
            with urllib.request.urlopen(v_req, timeout=4) as vr:
                if vr.status == 200:
                    v_data = json.loads(vr.read().decode("utf-8"))
                    meta["server_version"] = str(v_data.get("version") or "unknown")
        except Exception:
            pass

        # 2. Models probe
        m_req = urllib.request.Request(f"{host}/v1/models", headers={"User-Agent": "AION-Telemetry"})
        with urllib.request.urlopen(m_req, timeout=4) as mr:
            if mr.status == 200:
                meta["reachable"] = True
                m_data = json.loads(mr.read().decode("utf-8"))
                meta["models_available"] = [m.get("id") for m in m_data.get("data", [])]

        meta["latency_ms"] = round((time.monotonic() - t0) * 1000, 2)
    except Exception as e:
        meta["error"] = _redact_sensitive(str(e))

    return meta


class SingleAttemptTelemetryAdapter:
    """
    Adapter bridging RobustLLMCaller to WritingAgent for empirical telemetry capture.
    Guarantees strict single-inference execution:
    - Wraps RobustLLMCaller.call() which executes exactly 1 HTTP POST (0 retries).
    - Records prompt, schema, raw response string, latency, and caller status.
    - If resp.success is False, raises TimeoutError or RuntimeError so WritingAgent
      classifies the caller failure without routing the payload to question validators.
    """

    def __init__(
        self,
        caller: Any,
        model: str,
        temperature: float,
        seed: int,
    ) -> None:
        self._caller = caller
        self._model = model
        self._temperature = temperature
        self._seed = seed
        self.last_prompt: Optional[str] = None
        self.last_schema: Optional[Dict[str, Any]] = None
        self.last_raw: str = ""
        self.last_parsed: Optional[Dict[str, Any]] = None
        self.last_resp: Optional[Any] = None
        self.last_elapsed: float = 0.0
        self.last_caller_exception: Optional[str] = None

    def call(
        self,
        prompt: str,
        schema: Optional[dict] = None,
        image_path: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> str:
        self.last_prompt = prompt
        self.last_schema = schema
        effective_seed = self._seed if seed is None else seed

        req = LLMRequest(
            model=self._model,
            prompt=prompt,
            schema=schema,
            temperature=self._temperature,
            seed=effective_seed,
            max_tokens=2048,
        )

        t0 = time.monotonic()
        try:
            resp = self._caller.call(req)
        except Exception as exc:
            self.last_elapsed = round(time.monotonic() - t0, 3)
            self.last_caller_exception = str(exc)
            raise RuntimeError(f"caller exception: {exc}") from exc

        self.last_elapsed = round(time.monotonic() - t0, 3)
        self.last_resp = resp

        raw_str = resp.text if hasattr(resp, "text") and resp.text else (resp.raw if hasattr(resp, "raw") else "")
        if not raw_str and getattr(resp, "parsed", None):
            raw_str = json.dumps(resp.parsed)
        self.last_raw = raw_str

        # If the caller was unsuccessful, FAIL IMMEDIATELY so WritingAgent marks CALLER_ERROR / CALLER_TIMEOUT
        # and NEVER passes an error payload into question validation.
        if not resp.success:
            if getattr(resp, "timed_out", False):
                raise TimeoutError(resp.error or "Inference call timed out")
            raise RuntimeError(resp.error or "Inference caller returned success=False")

        # Record parsed structure if cleanly parseable JSON
        try:
            self.last_parsed = json.loads(raw_str)
        except Exception:
            self.last_parsed = None

        return raw_str


def classify_rejection_reason(detail: str, code: str) -> str:
    """
    Deterministically maps WritingAgent's failure detail and code to the standard taxonomy.
    """
    detail_lower = detail.lower()
    if code == "TIMEOUT" or "timeout" in detail_lower or "timed out" in detail_lower:
        return "CALLER_TIMEOUT"
    if "caller raised:" in detail_lower or "caller exception:" in detail_lower:
        return "CALLER_ERROR"
    if "marking_scheme criteria sum" in detail_lower:
        return "MARKING_SCHEME_SUM"
    if "marking_scheme" in detail_lower:
        return "MARKING_SCHEME_TYPE"
    if "multiple directives" in detail_lower or "multiple questions" in detail_lower:
        return "MULTIPLE_DIRECTIVES"
    if "leaked source tag" in detail_lower:
        return "SOURCE_TAG_LEAK"
    if "cognitive demand" in detail_lower:
        return "COGNITIVE_DEMAND_MISMATCH"
    if (
        "opening verb" in detail_lower
        or "classified as" in detail_lower
        or "not in approved verbs" in detail_lower
        or "bloom_verb" in detail_lower
    ):
        return "BLOOM_VERB_MISMATCH"
    if "multiple topics" in detail_lower:
        return "MULTIPLE_TOPICS"
    if "raw artifact" in detail_lower or "template fragment" in detail_lower:
        return "RAW_ARTIFACT"
    if "chaining" in detail_lower or "sibling" in detail_lower:
        return "SIBLING_CHAINING"
    if "visual-required" in detail_lower or "figure reference" in detail_lower:
        return "VISUAL_REFERENCE_MISSING"
    if "subpart text was empty after cleaning" in detail_lower:
        return "EMPTY_AFTER_CLEANING"
    if (
        "missing required keys" in detail_lower
        or "not valid json" in detail_lower
        or "subpart 'text' must be a non-empty string" in detail_lower
        or "subpart 'solution' must be a non-empty string" in detail_lower
    ):
        return "INVALID_JSON"
    if code == "PROJECTION_INCONSISTENCY" or "projection" in detail_lower:
        return "PROJECTION_INCONSISTENCY"
    if code == "INVALID_STRUCTURE" or "structural validation" in detail_lower:
        return "INVALID_STRUCTURE"
    return "SUBPART_GENERATION_FAILED"


def execute_probe(
    agent: WritingAgent,
    adapter: SingleAttemptTelemetryAdapter,
    plan: QuestionPlan,
    sp_plan: SubPartPlan,
) -> Tuple[str, Optional[str], Optional[Dict[str, Any]], float]:
    """
    Executes a single-slot attempt-1 probe directly through WritingAgent._generate_structured_subparts(),
    exercising the FULL production validation pipeline (JSON parsing, marking scheme criteria & sum,
    raw artifacts, opening verb consistency, Bloom verbs, cognitive depth, single topic, text cleaning,
    projections, and structural verification).

    Returns:
        (status: 'ACCEPTED' | 'REJECTED', category: Optional[str], parsed: Optional[dict], elapsed_sec: float)
    """
    t0 = time.monotonic()
    try:
        gq, attempts = agent._generate_structured_subparts(plan)
        elapsed = adapter.last_elapsed or round(time.monotonic() - t0, 3)
        # Attempt succeeded on Attempt 1
        parsed = adapter.last_parsed
        if parsed is None and adapter.last_raw:
            try:
                parsed = json.loads(adapter.last_raw)
            except Exception:
                pass
        return "ACCEPTED", None, parsed, elapsed
    except GenerationFailed as gf:
        elapsed = adapter.last_elapsed or round(time.monotonic() - t0, 3)
        category = classify_rejection_reason(gf.detail, gf.code)
        return "REJECTED", category, adapter.last_parsed, elapsed
    except Exception as exc:
        elapsed = adapter.last_elapsed or round(time.monotonic() - t0, 3)
        category = "CALLER_ERROR"
        return "REJECTED", category, None, elapsed


def _build_representative_slots() -> List[Tuple[QuestionPlan, SubPartPlan]]:
    """
    Construct a controlled diagnostic sample of 15 slots across all 5 modules
    strictly conforming to established VTU Module -> CO -> Bloom mappings:
      - Module 1 -> CO1: Bloom levels {L1, L2}
      - Module 2 -> CO2: Bloom level {L3}
      - Module 3 -> CO3: Bloom level {L4}
      - Module 4 -> CO4: Bloom level {L5}
      - Module 5 -> CO5: Bloom level {L6}
    All Bloom levels strictly satisfy CO_BLOOM_BANDS in core/generation/agents/question_plan.py,
    with realistic VTU mark splits across 4M, 6M, 8M, and 10M.
    """
    specs = [
        # Module 1 (CO1: Permitted Blooms L1, L2)
        {"mod": 1, "slot": "m1_Q1", "label": "a", "marks": 4, "bloom": "L1", "topic": "OS Dual-Mode Operation",
         "ev": "Dual-mode operation provides user mode and kernel mode protected by a hardware mode bit."},
        {"mod": 1, "slot": "m1_Q1", "label": "b", "marks": 6, "bloom": "L2", "topic": "System Calls and Traps",
         "ev": "System calls provide the programmatic interface to services provided by the operating system."},
        {"mod": 1, "slot": "m1_Q2", "label": "a", "marks": 10, "bloom": "L2", "topic": "Process State Transitions",
         "ev": "Process states include new, ready, running, waiting, and terminated managed by PCB queues."},

        # Module 2 (CO2: Permitted Bloom L3)
        {"mod": 2, "slot": "m2_Q3", "label": "a", "marks": 6, "bloom": "L3", "topic": "CPU Scheduling Criteria",
         "ev": "Scheduling criteria include CPU utilization, throughput, turnaround time, waiting time, and response time."},
        {"mod": 2, "slot": "m2_Q3", "label": "b", "marks": 8, "bloom": "L3", "topic": "Round Robin and Multi-Level Queue",
         "ev": "Round Robin scheduling assigns a fixed time quantum. Average turnaround time depends on quantum length."},
        {"mod": 2, "slot": "m2_Q4", "label": "a", "marks": 6, "bloom": "L3", "topic": "Dining Philosophers and Deadlock",
         "ev": "Deadlock characterization requires mutual exclusion, hold and wait, no preemption, and circular wait."},

        # Module 3 (CO3: Permitted Bloom L4)
        {"mod": 3, "slot": "m3_Q5", "label": "a", "marks": 4, "bloom": "L4", "topic": "Contiguous Memory Allocation",
         "ev": "Dynamic storage allocation strategies include First-Fit, Best-Fit, and Worst-Fit memory algorithms."},
        {"mod": 3, "slot": "m3_Q5", "label": "b", "marks": 6, "bloom": "L4", "topic": "Paging and Address Translation",
         "ev": "Paging divides logical memory into pages and physical memory into frames using a page table."},
        {"mod": 3, "slot": "m3_Q6", "label": "a", "marks": 10, "bloom": "L4", "topic": "Virtual Memory and Demand Paging",
         "ev": "Demand paging brings a page into physical memory only when an execution reference occurs."},

        # Module 4 (CO4: Permitted Bloom L5)
        {"mod": 4, "slot": "m4_Q7", "label": "a", "marks": 8, "bloom": "L5", "topic": "Disk Scheduling Algorithms",
         "ev": "Disk scheduling algorithms include FCFS, SSTF, SCAN, C-SCAN, LOOK, and C-LOOK to optimize head movement."},
        {"mod": 4, "slot": "m4_Q7", "label": "b", "marks": 6, "bloom": "L5", "topic": "File Allocation Methods",
         "ev": "File allocation methods comprise contiguous, linked, and indexed allocation trade-offs."},
        {"mod": 4, "slot": "m4_Q8", "label": "a", "marks": 6, "bloom": "L5", "topic": "Directory Structures and Protection",
         "ev": "Directory structures range from single-level, two-level, tree-structured to acyclic-graph directories."},

        # Module 5 (CO5: Permitted Bloom L6)
        {"mod": 5, "slot": "m5_Q9", "label": "a", "marks": 6, "bloom": "L6", "topic": "Protection Domains and Access Matrix",
         "ev": "Protection domains define access rights across system objects modeled as an access matrix."},
        {"mod": 5, "slot": "m5_Q9", "label": "b", "marks": 8, "bloom": "L6", "topic": "Access Control Lists and Capabilities",
         "ev": "Access Control Lists define authorized operations per object. Capabilities associate rights per domain."},
        {"mod": 5, "slot": "m5_Q10", "label": "a", "marks": 6, "bloom": "L6", "topic": "Cryptography and Digital Signatures",
         "ev": "Public key cryptography ensures confidentiality, authenticity, and non-repudiation using asymmetric keys."},
    ]

    slots = []
    for s in specs:
        mod_id = f"module_{s['mod']}"
        co_val = f"CO{s['mod']}"
        sp = SubPartPlan(
            label=s["label"],
            marks=s["marks"],
            topic=s["topic"],
            bloom=s["bloom"],
            co=co_val,
            canonical_concept_id=s["topic"].lower().replace(" ", "_"),
            visual_required=False,
            evidence_blocks=[
                {"id": f"blk_m{s['mod']}_{s['label']}", "text": s["ev"], "page": s["mod"] * 10, "module_id": mod_id}
            ],
        )
        plan = QuestionPlan(
            slot_id=s["slot"],
            module_id=mod_id,
            module_idx=s["mod"],
            slot_idx=0,
            global_q_idx=s["mod"] * 2 - 1,
            partition=[s["marks"]],
            total_marks=s["marks"],
            co=co_val,
            bloom=s["bloom"],
            topic=s["topic"],
            sub_part_plans=[sp],
            status=PlanStatus.LEGACY_UNVALIDATED,
            assessment_identity=("VTU_2022_NEP", "ENGINEERING_THEORY", "SEE", "VTU_SEE_100M"),
            module_page_start=1,
            module_page_end=100,
            evidence_blocks=sp.evidence_blocks,
        )
        slots.append((plan, sp))
    return slots


def run_capture(
    backend: str,
    host: str,
    model: str,
    temperature: float,
    seed: int,
    output_path: Path,
    trials: int = 1,
) -> None:
    print("=" * 80)
    print("AION Empirical Attempt-1 Telemetry Capture")
    print("Controlled Diagnostic Sample (15 slots across Modules 1-5)")
    print("=" * 80)
    print(f"Backend     : {backend}")
    print(f"Host        : {_redact_sensitive(host)}")
    print(f"Model       : {model}")
    print(f"Temperature : {temperature} (Attempt 1 default)")
    print(f"Seed        : {seed}")
    print(f"Trials      : {trials}")
    print(f"Output File : {output_path}")
    print("-" * 80)
    print("Note: Single-attempt execution guaranteed by RobustLLMCaller architecture")
    print("      (each call() dispatches exactly one HTTP POST with 0 internal retries).")
    print("Note: Isolated-slot diagnostic does NOT cover multi-subpart sibling chaining.")
    print("Note: Exercises WritingAgent._generate_structured_subparts() directly (production path).")
    print("=" * 80)

    # 1. Capture comprehensive backend engine metadata
    server_meta = _probe_server_metadata(backend, host)
    print(f"Server Reachability : {server_meta.get('reachable')}")
    print(f"Engine Version      : {server_meta.get('server_version')}")
    print(f"Available Models    : {server_meta.get('models_available')}")
    print(f"Probe Latency       : {server_meta.get('latency_ms')} ms")
    if not server_meta.get("reachable"):
        print(f"\n[ERROR] Inference server is unreachable at {_redact_sensitive(host)}: {server_meta.get('error')}")
        print("Please verify that the model server is running before executing live capture.")
        sys.exit(1)

    caller = RobustLLMCaller(backend=backend, host=host)
    adapter = SingleAttemptTelemetryAdapter(
        caller=caller,
        model=model,
        temperature=temperature,
        seed=seed,
    )
    # WritingAgent initialized with max_attempts=1 to strictly enforce Attempt-1 behavior
    agent = WritingAgent(llm_caller=adapter, seed=seed, max_attempts=1)
    slots = _build_representative_slots()

    records: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {}
    accepted_count = 0
    total_probes = len(slots) * max(1, trials)

    print(f"\nExecuting {total_probes} single-attempt generation probes across 5 modules ({len(slots)} slots x {trials} trial(s))...\n")

    probe_counter = 0
    for trial_idx in range(1, max(1, trials) + 1):
        if trials > 1:
            print(f"--- Starting Trial {trial_idx}/{trials} ---")
        for slot_idx, (plan, sp_plan) in enumerate(slots, 1):
            probe_counter += 1
            local_cap_id = f"cap_probe_{int(time.time())}_t{trial_idx}_{slot_idx:02d}_{uuid.uuid4().hex[:6]}"

            status, category, parsed, elapsed = execute_probe(
                agent=agent,
                adapter=adapter,
                plan=plan,
                sp_plan=sp_plan,
            )

            if status == "ACCEPTED":
                accepted_count += 1
                print(f"[{probe_counter:02d}/{total_probes}] Slot {plan.slot_id} ({sp_plan.bloom}, {sp_plan.marks}M) -> ACCEPTED ({elapsed:.2f}s)")
            else:
                category_counts[category] = category_counts.get(category, 0) + 1
                print(f"[{probe_counter:02d}/{total_probes}] Slot {plan.slot_id} ({sp_plan.bloom}, {sp_plan.marks}M) -> REJECTED: {category} ({elapsed:.2f}s)")

            # Recursively redact all sensitive items before recording
            record = {
                "local_capture_id": local_cap_id,
                "trial": trial_idx,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "slot_id": plan.slot_id,
                "module": plan.module_idx,
                "co": sp_plan.co,
                "target_marks": sp_plan.marks,
                "target_bloom": sp_plan.bloom,
                "target_topic": sp_plan.topic,
                "sibling_independence": "NOT_TESTED",
                "model": model,
                "backend": backend,
                "temperature": temperature,
                "seed": seed,
                "elapsed_sec": elapsed,
                "status": status,
                "rejection_category": category,
                "prompt_used": _redact_sensitive(adapter.last_prompt or ""),
                "raw_output": _redact_sensitive(adapter.last_raw or ""),
                "parsed": _redact_sensitive_obj(parsed),
                "schema_used": _redact_sensitive_obj(adapter.last_schema or {}),
            }
            records.append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "capture_metadata": {
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "sample_type": f"controlled_diagnostic_{total_probes}_probes",
                    "disclaimer": "Diagnostic sample across 5 modules and VTU mark/Bloom splits; not an unbounded general production workload distribution.",
                    "sibling_independence_validation": "NOT_TESTED",
                    "sibling_independence_limitation": "Isolated single-slot probes pass sibling_questions=[]; multi-part cross-referencing is explicitly marked NOT_TESTED and is not counted as a successful validation.",
                    "single_attempt_guarantee": "WritingAgent configured with max_attempts=1; RobustLLMCaller dispatches exactly 1 HTTP POST with 0 internal retries.",
                    "validator_fidelity": "Direct invocation of WritingAgent._generate_structured_subparts(); no duplicated or mirrored validator logic.",
                    "server_metadata": _redact_sensitive_obj(server_meta),
                    "total_probes": total_probes,
                    "trials": trials,
                    "accepted_count": accepted_count,
                    "rejected_count": total_probes - accepted_count,
                    "first_attempt_pass_rate": round(accepted_count / total_probes * 100, 2),
                    "model": model,
                    "backend": backend,
                    "temperature": temperature,
                    "seed": seed,
                },
                "category_distribution": category_counts,
                "records": records,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("EMPIRICAL ATTEMPT-1 CAPTURE SUMMARY (Controlled Diagnostic Sample)")
    print("=" * 80)
    print(f"Total Attempt-1 Probes : {total_probes}")
    print(f"Accepted (First Try)   : {accepted_count} ({accepted_count / total_probes * 100:.1f}%)")
    print(f"Rejected (First Try)   : {total_probes - accepted_count} ({(total_probes - accepted_count) / total_probes * 100:.1f}%)")
    print("-" * 80)
    print("Rejection Category Breakdown:")
    if category_counts:
        for cat, cnt in sorted(category_counts.items(), key=lambda x: -x[1]):
            print(f"  - {cat:<26}: {cnt:>2} ({cnt / total_probes * 100:.1f}%)")
    else:
        print("  (None — 100% of Attempt-1 probes were accepted)")
    print("=" * 80)
    print(f"Full empirical dataset saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Capture live Attempt-1 telemetry for AION")
    parser.add_argument("--backend", default="vllm", choices=["vllm"])
    parser.add_argument("--host", default=os.environ.get("AION_LLM_HOST", "http://localhost:8000"))
    parser.add_argument("--port", type=int, default=None, help="Inference server port (e.g. 8000)")
    parser.add_argument("--trials", type=int, default=1, help="Number of trials per slot (default: 1)")
    parser.add_argument("--model", default=os.environ.get("AION_MODEL", "Qwen/Qwen2.5-14B-Instruct-AWQ"))
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(REPO_ROOT / "tests" / "fixtures" / "live_attempt1_capture.json"))
    args = parser.parse_args()

    host = args.host.strip()
    if not host.startswith("http://") and not host.startswith("https://"):
        host = f"http://{host}"
    if args.port is not None:
        from urllib.parse import urlparse, urlunparse
        parsed = urlparse(host)
        netloc = parsed.hostname or "127.0.0.1"
        netloc = f"{netloc}:{args.port}"
        host = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)).rstrip("/")

    run_capture(
        backend=args.backend,
        host=host,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        trials=args.trials,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
