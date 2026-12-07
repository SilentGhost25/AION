"""Phase 17G Stage 4 — Controlled Failure and Recovery Validation Tests."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from backend.agents.checking_agent import CheckingAgent
from backend.agents.contracts import (
    AgentContext,
    AuditReport,
    GeneratedQuestion,
    QuestionPlan,
    SlotVerdict,
    SubPart,
    SubPartPlan,
)
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.refinement_agent import RefinementAgent
from backend.agents.writing_agent import WritingAgent
from backend.diagnostics.run_diagnostics import (
    DEFAULT_MAX_BYTES,
    persist_run_diagnostics,
    run_telemetry_scope,
    telemetry_call_scope,
)
from backend.llm.api_client import APIClient, APIConfig, APIError
from backend.llm.key_pool import PooledAPIClient, ProviderEndpoint


def _resp(status: int, payload: dict, headers: dict | None = None):
    r = MagicMock()
    r.status_code = status
    r.ok = 200 <= status < 300
    r.headers = headers or {}
    r.text = json.dumps(payload)
    r.json.return_value = payload
    return r


def test_c1_http_429_and_retry_after():
    ep1 = ProviderEndpoint("ep1", "groq", "https://api.groq.com/openai/v1", "gsk_1234567890abcd", "m1", min_interval_sec=0.0)
    ep2 = ProviderEndpoint("ep2", "nvidia_nim", "https://integrate.api.nvidia.com/v1", "nvapi-1234567890abcd", "m2", min_interval_sec=0.0)
    pool = PooledAPIClient([ep1, ep2], max_attempts_per_call=3)
    pool._session = MagicMock()
    pool._session.post.side_effect = [
        _resp(429, {"error": "rate limit"}, headers={"Retry-After": "2"}),
        _resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]}),
    ]
    with run_telemetry_scope("c1") as sink:
        with telemetry_call_scope(agent="writing", question_label="1a") as cid:
            out = pool.call("hi")
    assert '"ok": true' in out
    evs = sink.snapshot()["llm_call_events"]
    assert len(evs) == 2 and evs[0]["http_status"] == 429 and evs[1]["http_status"] == 200
    assert evs[0]["call_id"] == evs[1]["call_id"] == cid


def test_c2_timeout_followed_by_successful_retry():
    cfg = APIConfig("groq", "https://api.groq.com/openai/v1", "gsk_1234567890abcd", "m1", "m1", max_retries=2)
    cli = APIClient(cfg)
    cli._session = MagicMock()
    cli._session.post.side_effect = [
        requests.Timeout("timed out"),
        _resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]}),
    ]
    with run_telemetry_scope("c2") as sink:
        with telemetry_call_scope(agent="writing", question_label="1a"):
            cli.call("hi")
    evs = sink.snapshot()["llm_call_events"]
    assert [e["outcome"] for e in evs] == ["timeout", "success"]


def test_c3_endpoint_failure_followed_by_fallback():
    ep1 = ProviderEndpoint("primary", "groq", "https://api.groq.com/openai/v1", "gsk_1234567890abcd", "m1", min_interval_sec=0.0)
    ep2 = ProviderEndpoint("backup", "nvidia_nim", "https://integrate.api.nvidia.com/v1", "nvapi-1234567890abcd", "m2", min_interval_sec=0.0)
    pool = PooledAPIClient([ep1, ep2], max_attempts_per_call=2)
    pool._session = MagicMock()
    pool._session.post.side_effect = [
        _resp(502, {"error": "bad gateway"}),
        _resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]}),
    ]
    with run_telemetry_scope("c3") as sink:
        pool.call("hi")
    evs = sink.snapshot()["llm_call_events"]
    assert evs[0]["endpoint_name"] == "primary" and evs[0]["outcome"] == "transient_http_error"
    assert evs[1]["endpoint_name"] == "backup" and evs[1]["fallback_from_endpoint"] == "primary"


def test_c4_all_available_providers_failing_preserves_fail_closed():
    ep1 = ProviderEndpoint("ep1", "groq", "https://api.groq.com/openai/v1", "gsk_1234567890abcd", "m1", min_interval_sec=0.0)
    pool = PooledAPIClient([ep1], max_attempts_per_call=2)
    pool._session = MagicMock()
    pool._session.post.return_value = _resp(503, {"error": "down"})

    sp_plan = SubPartPlan("1a", 6, "L2", "CO1", "Topic", ("Evidence.",), (("b1",),))
    agent = WritingAgent(api_client=pool, max_attempts=1)
    with run_telemetry_scope("c4") as sink:
        sp, code, _ = agent._generate_subpart(sp_plan, subject="Test")
    assert sp is None and code == "CALLER_ERROR"
    snap = sink.snapshot()
    assert len(snap["llm_call_events"]) == 2
    assert all(e["outcome"] == "transient_http_error" for e in snap["llm_call_events"])
    assert snap["candidate_history"][0]["status"] == "error"


def test_c5_candidate_rejected_as_semantic_duplicate():
    class _DupClient:
        def call(self, **kwargs):
            return json.dumps({
                "text": "Explain how backpropagation updates weights in a multi-layer perceptron network.",
                "solution": "Chain rule gradient descent.",
                "marking_scheme": [{"criterion": "Chain rule", "marks": 6}],
            })

    sp_plan = SubPartPlan("1b", 6, "L2", "CO1", "Backprop", ("Backprop updates weights.",), (("b1",),))
    agent = WritingAgent(api_client=_DupClient(), max_attempts=1)
    with run_telemetry_scope("c5") as sink:
        sp, code, _ = agent._generate_subpart(
            sp_plan,
            subject="DL",
            sibling_texts=["Explain how backpropagation updates weights in a multi-layer perceptron network."],
        )
    assert sp is None and code == "DUPLICATE_QUESTION"
    cand = sink.snapshot()["candidate_history"][0]
    assert cand["duplicate_detected"] is True
    assert cand["matched_duplicate_prefix"].startswith("Explain how backpropagation")


def test_c6_refinement_attempt_failing():
    class _BadRefineClient:
        def call(self, **kwargs):
            return "invalid json"

    sp = SubPart("1a", 6, "Explain AI agents.", "AI", "Agents perceive and act.", [{"criterion": "Def", "marks": 6}], "L2", "CO1")
    q = GeneratedQuestion("Q1", 1, "M1", 1, 6, "L2", "CO1", "AI", [sp])
    verdict = SlotVerdict("Q1", "fail", "api", "OFF_TOPIC", "Off topic")
    ref = RefinementAgent(api_client=_BadRefineClient(), max_attempts=2)
    with run_telemetry_scope("c6") as sink:
        repaired, err = ref._repair_question(q, verdict)
    assert repaired is None and err is None
    cands = sink.snapshot()["candidate_history"]
    assert len(cands) == 2
    assert all(c["agent"] == "refinement" and c["status"] == "rejected" for c in cands)


def test_c7_incomplete_solution_detection(tmp_path: Path):
    class _EmptySolClient:
        def call(self, **kwargs):
            return json.dumps({
                "text": "Explain supervised learning with a suitable example.",
                "solution": "",
                "marking_scheme": [{"criterion": "Def", "marks": 6}],
            })

    sp_plan = SubPartPlan("1a", 6, "L2", "CO1", "ML", ("Supervised learning.",), (("b1",),))
    agent = WritingAgent(api_client=_EmptySolClient(), max_attempts=1)
    with run_telemetry_scope("c7") as sink:
        sp_out, code, _ = agent._generate_subpart(sp_plan, subject="ML")
    assert sp_out is None and code == "SCHEMA_VALIDATION_FAILURE"
    assert sink.snapshot()["candidate_history"][0]["rejection_reason"] == "SCHEMA_VALIDATION_FAILURE"

    # Also verify solution-length telemetry for empty & truncated solutions in diagnostics
    sp_empty = SubPart("1a", 6, "Explain supervised learning.", "ML", "", [{"criterion": "Def", "marks": 6}], "L2", "CO1")
    sp_long = SubPart("1b", 4, "Explain overfitting.", "ML", "S" * 1600, [{"criterion": "Def", "marks": 4}], "L2", "CO1")
    q = GeneratedQuestion("Q1", 1, "M1", 1, 10, "L2", "CO1", "ML", [sp_empty, sp_long])
    ctx = AgentContext({"subject": "ML"}, None, None, [[6, 4]], questions=[q])
    target, err = persist_run_diagnostics("paper_c7", ctx, runs_dir=tmp_path)
    assert err is None and target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    subs = data["questions"][0]["sub_questions"]
    assert subs[0]["original_solution_len"] == 0 and subs[0]["solution_truncated"] is False
    assert subs[1]["original_solution_len"] == 1600 and subs[1]["solution_truncated"] is True
    assert len(sp_long.solution) == 1600  # Original in-memory solution unaltered


def test_c8_diagnostic_payload_exceeding_512_kib(tmp_path: Path):
    big_events = [
        {
            "attempt_record_id": f"ok-{i}",
            "logical_call_id": f"lc-{i}",
            "endpoint_name": "groq_1",
            "provider": "groq",
            "model_id": "llama",
            "attempt_number": 1,
            "http_status": 200,
            "outcome": "success",
            "padding": "A" * 1000,
        }
        for i in range(600)
    ]
    big_events.append({
        "attempt_record_id": "crit-512k",
        "logical_call_id": "lc-crit",
        "endpoint_name": "nim_1",
        "provider": "nvidia_nim",
        "model_id": "nemotron",
        "attempt_number": 2,
        "http_status": 503,
        "outcome": "transient_http_error",
        "fallback_from_endpoint": "groq_1",
    })
    ctx = AgentContext(
        request={"subject": "SatCom"},
        blueprint=None,
        artifact=None,
        marks_split=[],
        telemetry={"llm_call_events": big_events, "candidate_history": []},
    )
    target, err = persist_run_diagnostics("paper_512k", ctx, runs_dir=tmp_path, max_bytes=DEFAULT_MAX_BYTES)
    assert err is None and target is not None
    assert target.stat().st_size <= DEFAULT_MAX_BYTES
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["payload_truncated"] is True
    assert data["original_bytes"] > DEFAULT_MAX_BYTES
    assert data["dropped_telemetry_counts"]["llm_call_events_dropped"] > 0
    assert "crit-512k" in {e["attempt_record_id"] for e in data["telemetry"]["llm_call_events"]}


def test_c9_telemetry_sink_unavailable():
    cfg = APIConfig("groq", "https://api.groq.com/openai/v1", "gsk_1234567890abcd", "m1", "m1")
    cli = APIClient(cfg)
    cli._session = MagicMock()
    cli._session.post.return_value = _resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]})
    # Outside run_telemetry_scope(): sink is None, must succeed cleanly
    assert '"ok": true' in cli.call("hello")


def test_c10_concurrent_generation_requests_isolated():
    outcomes = {}

    def _run(tag: str, topic: str):
        class _Client:
            def call(self, **kwargs):
                return json.dumps({
                    "text": f"Explain {topic} architecture and core mechanism in detail.",
                    "solution": f"{topic} detailed solution.",
                    "marking_scheme": [{"criterion": "Core", "marks": 6}],
                })

        sp_plan = SubPartPlan("1a", 6, "L2", "CO1", topic, (f"{topic} evidence.",), (("b1",),))
        q_plan = QuestionPlan("Q1", 1, "M1", 1, 6, [6], "CO1", "L2", topic, [sp_plan])
        orch = AgentOrchestrator(api_client=_Client(), max_write_attempts=1)
        orch.planning = MagicMock()
        orch.planning.run.return_value = SimpleNamespace(success=True, payload=[q_plan], telemetry={})
        orch.normalizer = MagicMock()
        orch.normalizer.run.return_value = SimpleNamespace(payload=None, telemetry={})
        orch.evaluation = MagicMock()
        orch.evaluation.run.return_value = SimpleNamespace(payload=AuditReport([]), telemetry={})
        orch.refinement = MagicMock()
        orch.refinement.run.return_value = SimpleNamespace(payload=None, telemetry={})
        ctx = AgentContext({"subject": topic}, SimpleNamespace(spec=SimpleNamespace(expected_slots=1)), None, [[6]])
        res = orch.run(ctx)
        outcomes[tag] = res.telemetry

    t1 = threading.Thread(target=_run, args=("A", "Satellite Link Budget"))
    t2 = threading.Thread(target=_run, args=("B", "Q-Learning"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert outcomes["A"]["run_id"] != outcomes["B"]["run_id"]
    assert len(outcomes["A"]["candidate_history"]) == 1
    assert "Satellite Link Budget" in outcomes["A"]["candidate_history"][0]["candidate_preview"]
    assert len(outcomes["B"]["candidate_history"]) == 1
    assert "Q-Learning" in outcomes["B"]["candidate_history"][0]["candidate_preview"]
