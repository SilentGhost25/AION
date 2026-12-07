from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.agents.checking_agent import CheckingAgent
from backend.agents.contracts import AgentContext, GeneratedQuestion, SlotVerdict, SubPart
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.refinement_agent import RefinementAgent
from backend.assessment.registry import resolve_blueprint
from backend.export.export_gate import ExportGate
from backend.extraction.artifact import DocumentArtifact, TextBlock
from backend.llm import api_client as api_mod
from backend.llm.api_client import APIClient, APIConfig, APIError, APITimeoutError


def _mock_resp(status: int, content: str = '{"ok": true}', headers: dict | None = None):
    r = MagicMock()
    r.status_code = status
    r.ok = 200 <= status < 300
    r.headers = headers or {}
    r.text = content
    r.json.return_value = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 10}}
    return r


def _make_client(monkeypatch, max_retries: int = 2, max_total_sec: float = 120.0, min_interval: str = "0") -> APIClient:
    monkeypatch.setenv("AION_API_MIN_INTERVAL", min_interval)
    api_mod._NEXT_ALLOWED_BY_URL.clear()
    cfg = APIConfig(
        provider="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="test-key",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        vlm_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        timeout_sec=10,
        vlm_timeout_sec=10,
        max_retries=max_retries,
        max_total_sec=max_total_sec,
    )
    return APIClient(cfg)


def test_429_followed_by_success(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch)
    resps = [_mock_resp(429, "rate limited"), _mock_resp(200, '{"ans": 1}')]
    client._session.post = MagicMock(side_effect=resps)

    out = client.call("hello", schema={"type": "object"})
    assert out == '{"ans": 1}'
    assert client.stats["request_count"] == 2
    assert client.stats["status_429_count"] == 1
    assert client.stats["retry_count"] == 1
    assert len(sleeps) == 1


def test_repeated_429_followed_by_success(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch)
    resps = [
        _mock_resp(429, "rate limited 1"),
        _mock_resp(429, "rate limited 2"),
        _mock_resp(429, "rate limited 3"),
        _mock_resp(200, '{"ans": "recovered"}'),
    ]
    client._session.post = MagicMock(side_effect=resps)

    out = client.call("hello", schema={"type": "object"})
    assert out == '{"ans": "recovered"}'
    assert client.stats["request_count"] == 4
    assert client.stats["status_429_count"] == 3
    assert client.stats["retry_count"] == 3
    assert sleeps == [12.0, 24.0, 30.0]


def test_retry_after_numeric_header(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch)
    resps = [_mock_resp(429, "rate limited", headers={"Retry-After": "7"}), _mock_resp(200, '{"ok": 1}')]
    client._session.post = MagicMock(side_effect=resps)

    client.call("hello")
    assert sleeps == [7.0]


def test_retry_after_http_date_header(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch)
    target_dt = datetime.now(timezone.utc) + timedelta(seconds=9)
    hdr = format_datetime(target_dt, usegmt=True)
    resps = [_mock_resp(429, "rate limited", headers={"Retry-After": hdr}), _mock_resp(200, '{"ok": 1}')]
    client._session.post = MagicMock(side_effect=resps)

    client.call("hello")
    assert len(sleeps) == 1
    assert 6.0 <= sleeps[0] <= 10.5


def test_retry_after_missing_or_malformed(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch)
    resps = [
        _mock_resp(429, "rate limited", headers={}),
        _mock_resp(429, "rate limited", headers={"Retry-After": "not-a-valid-date"}),
        _mock_resp(200, '{"ok": 1}'),
    ]
    client._session.post = MagicMock(side_effect=resps)

    client.call("hello")
    assert sleeps == [12.0, 24.0]


def test_429_retry_exhaustion_and_deadline_bound(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))
    client = _make_client(monkeypatch, max_total_sec=2.0)
    client._session.post = MagicMock(return_value=_mock_resp(429, "still limited"))

    with pytest.raises(APIError, match="HTTP 429"):
        client.call("hello")
    assert client.stats["status_429_count"] == 4
    # Every sleep is capped to remaining deadline (<= 2.0s)
    assert all(s <= 2.0 for s in sleeps)


def test_concurrent_clients_share_rate_limiter(monkeypatch):
    sleeps = []
    lock = threading.Lock()
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: lock.acquire() and (sleeps.append(s), lock.release()))
    c1 = _make_client(monkeypatch, min_interval="0.5")
    c2 = _make_client(monkeypatch, min_interval="0.5")
    c1._session.post = MagicMock(return_value=_mock_resp(200, '{"ok": 1}'))
    c2._session.post = MagicMock(return_value=_mock_resp(200, '{"ok": 2}'))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(c1.call, "p1"), ex.submit(c2.call, "p2"), ex.submit(c1.call, "p3"), ex.submit(c2.call, "p4")]
        results = [f.result() for f in futs]

    assert len(results) == 4
    # Across 4 concurrent calls sharing _NEXT_ALLOWED_BY_URL with 0.5s spacing, at least 3 waits must be scheduled
    assert len(sleeps) >= 3


def test_timeout_and_5xx_retry_policy_unchanged(monkeypatch):
    sleeps = []
    monkeypatch.setattr(api_mod.time, "sleep", lambda s: sleeps.append(s))

    c_5xx = _make_client(monkeypatch, max_retries=2)
    c_5xx._session.post = MagicMock(return_value=_mock_resp(503, "unavailable"))
    with pytest.raises(APIError, match="HTTP 503"):
        c_5xx.call("hello")
    assert c_5xx.stats["request_count"] == 3  # max_retries + 1 = 3 (not 4)
    assert sleeps == [1, 2]

    sleeps.clear()
    c_to = _make_client(monkeypatch, max_retries=2)
    c_to._session.post = MagicMock(side_effect=requests.Timeout("read timeout"))
    with pytest.raises(APITimeoutError):
        c_to.call("hello")
    assert c_to.stats["request_count"] == 3
    assert sleeps == [1, 2]


def test_transient_api_failure_preserves_validated_slots_and_blocks_export():
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    topics = [
        "Kinematics", "Statics", "Dynamics", "Friction",
        "Thermodynamics", "Entropy", "Enthalpy", "Carnot Cycle",
        "Fluid Mechanics", "Bernoulli Theorem", "Viscosity", "Pipe Flow",
        "Heat Transfer", "Conduction", "Convection", "Radiation",
        "Control Systems", "Stability", "Feedback", "Bode Plots",
    ]
    blocks = [TextBlock(id=f"tb_{i}", text=topics[i], page=(i // 4) + 1, block_role="HEADING") for i in range(len(topics))]
    artifact = DocumentArtifact(source_pdf_sha256="abc", source_pdf_path="dummy.pdf", page_count=5, text_blocks=blocks, figures=[])

    domains = [
        "aerospace", "marine", "automotive", "robotics", "avionics",
        "biomedical", "photonics", "cryogenic", "acoustic", "hydraulic",
        "magnetic", "seismic", "orbital", "subsea", "turbine",
        "ceramic", "composite", "polymer", "quantum", "nuclear",
    ]

    class FlakyOnQ5Client:
        idx = 0

        def call(self, prompt, schema=None, image_path=None, seed=None, temperature=None):
            if "Audit these exam questions" in prompt:
                return json.dumps({"verdicts": [{"slot_id": f"module_{(i // 2) + 1}_Q{i + 1}", "verdict": "pass"} for i in range(10)]})
            if "Topic: Fluid Mechanics" in prompt:
                raise APIError("nvidia_nim transient HTTP 429: Too Many Requests")
            dom = domains[self.idx % len(domains)]
            self.idx += 1
            tline = [ln for ln in prompt.splitlines() if ln.startswith("Topic:")][0].split(":", 1)[1].strip()
            is_a = "(a)" in prompt
            if "L1-level" in prompt:
                txt = f"Define {dom} {tline} terminology." if is_a else f"List {dom} physical units for {tline}."
            elif "L2-level" in prompt:
                txt = f"Explain {dom} {tline} behavior." if is_a else f"Illustrate {dom} {tline} steady-state operation."
            elif "L3-level" in prompt:
                txt = f"Calculate {dom} {tline} response for load 10." if is_a else f"Solve {dom} {tline} for a 5-step load."
            elif "L4-level" in prompt:
                txt = f"Compare {dom} {tline} efficiency against baseline." if is_a else f"Analyze {dom} structural trade-offs in {tline}."
            elif "L5-level" in prompt:
                txt = f"Evaluate {dom} {tline} against reliability criteria." if is_a else f"Justify {dom} {tline} under safety requirements."
            else:
                txt = f"Design a {dom} {tline} architecture with constraints." if is_a else f"Formulate a {dom} {tline} controller topology."
            m_val = 6 if is_a else 4
            return json.dumps({"text": txt, "solution": "Step-by-step answer.", "marking_scheme": [{"criterion": "C", "marks": m_val}]})

    ctx = AgentContext(request={"subject": "Engineering", "include_visuals": False}, blueprint=cfg, artifact=artifact, marks_split=splits)
    res = AgentOrchestrator(api_client=FlakyOnQ5Client()).run(ctx)

    # Q5 failed with CALLER_ERROR, but all 9 other validated slots are preserved without duplicates
    assert res.paper_status == "BLOCKED"
    assert len(res.questions) == 9
    assert all(q.slot_id != "module_3_Q5" for q in res.questions)
    assert len({q.slot_id for q in res.questions}) == 9
    assert "WRITING_FAILURES" in res.qa_report.blocked_reasons
    assert "MISSING_EXPECTED_SLOT:module_3_Q5" in res.qa_report.blocked_reasons

    # ExportGate blocks incomplete paper
    paper_dict = {
        "status": res.paper_status,
        "exam_type": "IAT1",
        "max_marks": 50,
        "modules": [{"module_index": m, "questions": [q.to_dict() for q in res.questions if q.module_idx == m]} for m in range(1, 6)],
    }
    dec = ExportGate.evaluate_dict(paper_dict)
    assert dec.passed is False


def test_refinement_rejects_sibling_duplicate_and_preserves_original():
    sp_a = SubPart(label="a", marks=6, text="Explain neural network backpropagation.", topic="Backprop", solution="S1", marking_scheme=[{"criterion": "C", "marks": 6}], bloom="L2", co="CO1")
    sp_b = SubPart(label="b", marks=4, text="Illustrate vanishing gradient behavior.", topic="Gradients", solution="S2", marking_scheme=[{"criterion": "C", "marks": 4}], bloom="L2", co="CO1")
    gq = GeneratedQuestion(slot_id="module_1_Q1", module_idx=1, module_id="module_1", global_q_idx=1, marks=10, bloom="L2", co="CO1", topic="Backprop", sub_questions=[sp_a, sp_b])

    class DuplicateRepairClient:
        def call(self, prompt, schema=None, image_path=None, seed=None, temperature=None):
            return json.dumps({
                "sub_parts": [
                    {"label": "a", "text": "Explain neural network backpropagation in multilayer perceptrons.", "solution": "S1", "marking_scheme": [{"criterion": "C", "marks": 6}]},
                    {"label": "b", "text": "Explain neural network backpropagation in multilayer perceptrons.", "solution": "S2", "marking_scheme": [{"criterion": "C", "marks": 4}]},
                ]
            })

    from backend.agents.contracts import AuditReport
    ctx = AgentContext(
        request={},
        blueprint=None,
        artifact=None,
        marks_split=[],
        plans=[],
        questions=[gq],
        audit_report=AuditReport(verdicts=[SlotVerdict(slot_id="module_1_Q1", verdict="fail", source="llm", reason_code="CLARITY", detail="Improve clarity")]),
    )
    ref_res = RefinementAgent(api_client=DuplicateRepairClient(), max_attempts=1).run(ctx)
    repaired = ref_res.payload.repaired_questions[0]
    # Duplicate repair was rejected; original structure/marks/bloom/topic preserved
    assert repaired.is_unresolved is True
    assert repaired.marks == 10
    assert repaired.bloom == "L2"
    assert repaired.topic == "Backprop"
    assert [sp.text for sp in repaired.sub_questions] == [sp_a.text, sp_b.text]

    chk = CheckingAgent().run(ctx)
    assert chk.payload.status == "BLOCKED"
