"""Phase 17F Observability Acceptance Tests."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.agents.contracts import (
    AgentContext,
    AuditReport,
    GeneratedQuestion,
    SlotVerdict,
    SubPart,
    SubPartPlan,
)
from backend.agents.refinement_agent import RefinementAgent
from backend.agents.writing_agent import WritingAgent
from backend.diagnostics.run_diagnostics import (
    RunTelemetrySink,
    persist_run_diagnostics,
    record_candidate_attempt,
    record_llm_call_event,
    run_telemetry_scope,
    telemetry_call_scope,
)
from backend.llm.api_client import APIClient, APIConfig
from backend.llm.key_pool import PooledAPIClient, ProviderEndpoint


def _fake_http_response(status_code: int, payload: dict, headers: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.headers = headers or {}
    resp.text = json.dumps(payload)
    resp.json.return_value = payload
    return resp


def test_1_provider_selection_records_actual_endpoint_provider_model():
    ep1 = ProviderEndpoint(
        name="nim_primary",
        provider="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-testsecretkey12345",
        model="meta/llama-3.3-70b-instruct",
        min_interval_sec=0.0,
    )
    pool = PooledAPIClient([ep1])
    pool._session = MagicMock()
    pool._session.post.return_value = _fake_http_response(
        200, {"choices": [{"message": {"content": '{"ok": true}'}}]}
    )

    with run_telemetry_scope("run-prov") as sink:
        with telemetry_call_scope(agent="writing", question_label="1a", attempt_index=1):
            out = pool.call("test prompt", schema={"type": "object"})

    assert '"ok": true' in out
    snap = sink.snapshot()
    events = snap["llm_call_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["endpoint_name"] == "nim_primary"
    assert ev["provider"] == "nvidia_nim"
    assert ev["model_id"] == "meta/llama-3.3-70b-instruct"
    assert ev["outcome"] == "success"
    assert ev["http_status"] == 200
    assert snap["summary"]["providers_used"] == ["nvidia_nim"]
    assert snap["summary"]["models_used"] == ["meta/llama-3.3-70b-instruct"]


def test_2_http_retries_share_logical_call_id_with_distinct_attempt_record_ids():
    ep1 = ProviderEndpoint(
        name="groq_1",
        provider="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_testsecretkey123456",
        model="llama-3.3-70b-versatile",
        min_interval_sec=0.0,
    )
    ep2 = ProviderEndpoint(
        name="openrouter_2",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-testsecret123456",
        model="qwen/qwen3-32b",
        min_interval_sec=0.0,
    )
    pool = PooledAPIClient([ep1, ep2], max_attempts_per_call=3)
    pool._session = MagicMock()
    pool._session.post.side_effect = [
        _fake_http_response(429, {"error": "rate limit"}, headers={"Retry-After": "1"}),
        _fake_http_response(200, {"choices": [{"message": {"content": '{"ok": true}'}}]}),
    ]

    with run_telemetry_scope("run-retry") as sink:
        with telemetry_call_scope(agent="writing", question_label="1a", attempt_index=1) as lcid:
            pool.call("hello")

    events = sink.snapshot()["llm_call_events"]
    assert len(events) == 2
    assert events[0]["logical_call_id"] == lcid
    assert events[1]["logical_call_id"] == lcid
    assert events[0]["attempt_record_id"] != events[1]["attempt_record_id"]
    assert events[0]["outcome"] == "rate_limit_429"
    assert events[1]["outcome"] == "success"
    assert events[1]["fallback_from_endpoint"] == "groq_1"


def test_3_semantic_retries_record_separate_candidate_attempts():
    class _SemanticRetryClient:
        def __init__(self):
            self.calls = 0

        def call(self, **kwargs):
            self.calls += 1
            record_llm_call_event(
                endpoint_name="mock_ep",
                provider="mock_provider",
                model_id="mock-model",
                attempt_number=1,
                http_status=200,
                outcome="success",
            )
            if self.calls == 1:
                return "not valid json"
            return json.dumps({
                "text": "Explain how backpropagation updates weights in a multi-layer perceptron during supervised training.",
                "solution": "Backpropagation computes gradients via the chain rule and updates weights opposite to the gradient.",
                "marking_scheme": [
                    {"criterion": "Chain rule gradient computation", "marks": 3},
                    {"criterion": "Weight update step", "marks": 3},
                ],
            })

    sp_plan = SubPartPlan(
        label="1a",
        marks=6,
        bloom="L2",
        co="CO1",
        topic="Backpropagation",
        evidence_block_ids=(("c1",),),
        evidence_texts=("Backpropagation computes gradients.",),
    )
    agent = WritingAgent(api_client=_SemanticRetryClient(), max_attempts=3)
    with run_telemetry_scope("run-semantic") as sink:
        sp, err_code, _ = agent._generate_subpart(sp_plan, subject="Deep Learning")

    assert sp is not None
    assert err_code is None
    snap = sink.snapshot()
    cands = snap["candidate_history"]
    assert len(cands) == 2
    assert cands[0]["attempt_index"] == 1
    assert cands[0]["status"] == "rejected"
    assert cands[0]["rejection_reason"] == "JSON_PARSE_FAILURE"
    assert cands[1]["attempt_index"] == 2
    assert cands[1]["status"] == "accepted"
    assert cands[0]["logical_call_id"] != cands[1]["logical_call_id"]


def test_4_concurrent_requests_have_no_cross_run_telemetry_leakage():
    results = {}

    def _worker(run_name: str, count: int):
        with run_telemetry_scope(run_name) as sink:
            for i in range(count):
                with telemetry_call_scope(agent="writing", question_label=f"{run_name}-{i}"):
                    record_llm_call_event(
                        endpoint_name=f"ep_{run_name}",
                        provider="groq",
                        model_id=f"model_{run_name}",
                        attempt_number=1,
                        http_status=200,
                        outcome="success",
                    )
                    time.sleep(0.005)
            results[run_name] = sink.snapshot()

    t1 = threading.Thread(target=_worker, args=("runA", 4))
    t2 = threading.Thread(target=_worker, args=("runB", 5))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(results["runA"]["llm_call_events"]) == 4
    assert all(e["endpoint_name"] == "ep_runA" for e in results["runA"]["llm_call_events"])
    assert len(results["runB"]["llm_call_events"]) == 5
    assert all(e["endpoint_name"] == "ep_runB" for e in results["runB"]["llm_call_events"])


def test_5_generation_survives_telemetry_failures(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("telemetry sink failure")

    monkeypatch.setattr(RunTelemetrySink, "record_llm_call", _boom)
    monkeypatch.setattr(RunTelemetrySink, "record_candidate", _boom)

    cfg = APIConfig(
        provider="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_testsecretkey123456",
        model="llama-3.3-70b-versatile",
        vlm_model="llama-3.3-70b-versatile",
    )
    client = APIClient(cfg)
    client._session = MagicMock()
    client._session.post.return_value = _fake_http_response(
        200, {"choices": [{"message": {"content": '{"answer": 42}'}}]}
    )

    with run_telemetry_scope("run-resilient"):
        with telemetry_call_scope(agent="writing", question_label="1a"):
            out = client.call("hello")
            record_candidate_attempt(agent="writing", question_label="1a", attempt_index=1, status="accepted")

    assert '"answer": 42' in out


def test_6_secret_redaction_in_telemetry_and_persisted_diagnostics(tmp_path: Path):
    with run_telemetry_scope("run-redact") as sink:
        record_llm_call_event(
            endpoint_name="ep1",
            provider="groq",
            model_id="llama",
            attempt_number=1,
            http_status=401,
            outcome="http_error",
            error_detail="Invalid key gsk_abcdefghijklmnop1234 and Bearer tok_secret_987654",
        )
        tel = sink.snapshot()

    ctx = AgentContext(
        request={"subject": "OS", "api_key": "nvapi-should-be-redacted-12345"},
        blueprint=None,
        artifact=None,
        marks_split=[],
        telemetry=tel,
    )
    target, err = persist_run_diagnostics(
        paper_id="paper_redact",
        context=ctx,
        runs_dir=tmp_path,
    )
    assert err is None
    assert target is not None
    raw = target.read_text(encoding="utf-8")
    assert "gsk_abcdefghijklmnop1234" not in raw
    assert "tok_secret_987654" not in raw
    assert "nvapi-should-be-redacted-12345" not in raw
    assert "[REDACTED]" in raw


def test_7_diagnostic_overflow_retains_critical_events_and_records_dropped_counts(tmp_path: Path):
    events = []
    for i in range(80):
        events.append({
            "attempt_record_id": f"ok-{i}",
            "logical_call_id": f"lc-{i}",
            "endpoint_name": "groq_1",
            "provider": "groq",
            "model_id": "llama-3.3-70b-versatile",
            "attempt_number": 1,
            "http_status": 200,
            "outcome": "success",
            "padding": "X" * 100,
        })
    events.append({
        "attempt_record_id": "crit-fail-1",
        "logical_call_id": "lc-fail",
        "endpoint_name": "nim_1",
        "provider": "nvidia_nim",
        "model_id": "meta/llama-3.3-70b-instruct",
        "attempt_number": 2,
        "http_status": 429,
        "outcome": "rate_limit_429",
        "fallback_from_endpoint": "groq_1",
    })
    cands = [
        {"candidate_record_id": f"acc-{i}", "status": "accepted", "attempt_index": 1, "padding": "Y" * 100}
        for i in range(30)
    ] + [
        {"candidate_record_id": "rej-1", "status": "rejected", "rejection_reason": "BLOOM_VALIDATION_FAILURE", "attempt_index": 1}
    ]
    ctx = AgentContext(
        request={"subject": "ML"},
        blueprint=None,
        artifact=None,
        marks_split=[],
        telemetry={"llm_call_events": events, "candidate_history": cands},
    )

    target, err = persist_run_diagnostics(
        paper_id="paper_overflow",
        context=ctx,
        runs_dir=tmp_path,
        max_bytes=4096,
    )
    assert err is None
    assert target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["payload_truncated"] is True
    assert data["truncated"] is True
    assert data["original_bytes"] > data["persisted_bytes"]
    assert "truncation_indicators" in data
    assert "dropped_telemetry_counts" in data
    assert data["dropped_telemetry_counts"]["llm_call_events_dropped"] > 0

    kept_ids = {e["attempt_record_id"] for e in data["telemetry"]["llm_call_events"]}
    assert "crit-fail-1" in kept_ids
    kept_cand_ids = {c["candidate_record_id"] for c in data["telemetry"]["candidate_history"]}
    assert "rej-1" in kept_cand_ids


def test_8_solution_truncation_records_original_and_persisted_lengths(tmp_path: Path):
    long_sol = "S" * 1600
    sp = SubPart(
        label="1a",
        marks=6,
        text="Explain virtual memory page replacement algorithms in detail.",
        topic="Virtual Memory",
        solution=long_sol,
        marking_scheme=[{"criterion": "FIFO & LRU", "marks": 6}],
        bloom="L2",
        co="CO1",
    )
    q = GeneratedQuestion(
        slot_id="Q1",
        module_idx=1,
        module_id="M1",
        global_q_idx=1,
        marks=6,
        bloom="L2",
        co="CO1",
        topic="Virtual Memory",
        sub_questions=[sp],
    )
    ctx = AgentContext(request={"subject": "OS"}, blueprint=None, artifact=None, marks_split=[], questions=[q])

    target, err = persist_run_diagnostics(
        paper_id="paper_sol_trunc",
        context=ctx,
        runs_dir=tmp_path,
    )
    assert err is None
    assert target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["questions_truncated"] is True
    sp_data = data["questions"][0]["sub_questions"][0]
    assert sp_data["solution_truncated"] is True
    assert sp_data["diagnostic_preview_truncated"] is True
    assert sp_data["original_solution_len"] == 1600
    assert sp_data["persisted_solution_len"] == 1600
    assert sp_data["persisted_solution_truncated"] is False
    assert sp_data["diagnostic_preview_len"] == len(sp_data["solution"])
    assert sp_data["diagnostic_preview_len"] < 1600


def test_9_unknown_provider_and_model_recorded_explicitly():
    with run_telemetry_scope("run-unknown") as sink:
        record_llm_call_event(
            endpoint_name="",
            provider=None,
            model_id="",
            attempt_number=1,
            outcome="http_error",
            http_status=503,
        )
        events = sink.snapshot()["llm_call_events"]
    assert len(events) == 1
    assert events[0]["endpoint_name"] == "unknown"
    assert events[0]["provider"] == "unknown"
    assert events[0]["model_id"] == "unknown"


def test_10_timeout_and_5xx_retries_under_single_logical_call_id():
    import requests as _req

    cfg = APIConfig(
        provider="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-testsecret123456",
        model="meta/llama-3.3-70b-instruct",
        vlm_model="meta/llama-3.3-70b-instruct",
        max_retries=2,
    )
    client = APIClient(cfg)
    client._session = MagicMock()
    client._session.post.side_effect = [
        _req.Timeout("read timed out"),
        _fake_http_response(503, {"error": "unavailable"}),
        _fake_http_response(200, {"choices": [{"message": {"content": '{"ok": true}'}}]}),
    ]
    with run_telemetry_scope("run-5xx-timeout") as sink:
        with telemetry_call_scope(agent="writing", question_label="2a") as lcid:
            out = client.call("prompt")
    assert '"ok": true' in out
    events = sink.snapshot()["llm_call_events"]
    assert [e["outcome"] for e in events] == ["timeout", "transient_http_error", "success"]
    assert all(e["call_id"] == lcid and e["logical_call_id"] == lcid for e in events)
    assert len({e["attempt_record_id"] for e in events}) == 3


def test_11_duplicate_rejection_records_prefix_and_preview():
    class _DupThenOkClient:
        def __init__(self):
            self.calls = 0

        def call(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return json.dumps({
                    "text": "Explain how backpropagation updates weights in a multi-layer perceptron network.",
                    "solution": "Gradient descent with chain rule.",
                    "marking_scheme": [{"criterion": "Chain rule", "marks": 6}],
                })
            return json.dumps({
                "text": "Explain the vanishing gradient problem in deep sigmoid neural networks and how ReLU mitigates it.",
                "solution": "Sigmoid derivatives saturate near 0; ReLU has unit derivative for positive inputs.",
                "marking_scheme": [{"criterion": "Vanishing gradient and ReLU", "marks": 6}],
            })

    sp_plan = SubPartPlan(
        label="1b",
        marks=6,
        bloom="L2",
        co="CO1",
        topic="Neural Networks",
        evidence_block_ids=(("c2",),),
        evidence_texts=("Vanishing gradient problem and ReLU activation.",),
    )
    agent = WritingAgent(api_client=_DupThenOkClient(), max_attempts=3)
    siblings = ["Explain how backpropagation updates weights in a multi-layer perceptron network."]
    with run_telemetry_scope("run-dup") as sink:
        sp, err_code, _ = agent._generate_subpart(sp_plan, subject="Deep Learning", sibling_texts=siblings)

    assert sp is not None and err_code is None
    cands = sink.snapshot()["candidate_history"]
    assert len(cands) == 2
    assert cands[0]["status"] == "rejected"
    assert cands[0]["rejection_reason"] == "DUPLICATE_QUESTION"
    assert cands[0]["duplicate_detected"] is True
    assert cands[0]["matched_duplicate_prefix"].startswith("Explain how backpropagation")
    assert cands[1]["status"] == "accepted"
    assert cands[1]["duplicate_detected"] is False


def test_12_evaluation_provenance_documents_evidence_limitations():
    from backend.agents.evaluation_agent import EvaluationAgent

    sp = SubPart(
        label="1a",
        marks=6,
        text="Explain supervised learning with a suitable example.",
        topic="Supervised Learning",
        solution="Supervised learning maps labeled inputs to outputs.",
        marking_scheme=[{"criterion": "Definition and example", "marks": 6}],
        bloom="L2",
        co="CO1",
    )
    q = GeneratedQuestion(
        slot_id="Q1",
        module_idx=1,
        module_id="M1",
        global_q_idx=1,
        marks=6,
        bloom="L2",
        co="CO1",
        topic="Supervised Learning",
        sub_questions=[sp],
    )
    ctx = AgentContext(request={"subject": "ML"}, blueprint=None, artifact=None, marks_split=[], questions=[q])
    fake_eval_client = MagicMock()
    fake_eval_client.call.return_value = json.dumps({"verdicts": [{"slot_id": "Q1", "verdict": "pass"}]})

    with run_telemetry_scope("run-eval-prov"):
        res = EvaluationAgent(api_client=fake_eval_client).run(ctx)

    prov = res.telemetry["evaluation_provenance"]
    assert prov["contract_version"] == "17C-v1-baseline"
    assert prov["agent_identity"] == "evaluation"
    assert prov["evidence_text_supplied"] is False
    assert prov["solutions_supplied"] is False
    assert len(prov["evaluated_slots"]) == 1
    assert prov["evaluated_slots"][0]["slot_id"] == "Q1"
    assert prov["evaluated_slots"][0]["verdict"] == "pass"


def test_13_malformed_diagnostic_recovery(tmp_path: Path):
    from backend.diagnostics.run_diagnostics import append_regeneration_diagnostic

    corrupt_path = tmp_path / "paper_corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    target, err = append_regeneration_diagnostic(
        paper_id="paper_corrupt",
        record={"slot_id": "Q1", "reason": "test"},
        runs_dir=tmp_path,
    )
    assert err is None and target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["previous_file_corrupt"] is True
    assert len(data["regeneration_attempts"]) == 1
