from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.llm import key_pool as pool_mod
from backend.llm.api_client import APIError
from backend.llm.key_pool import PooledAPIClient, ProviderEndpoint, load_pool_from_env


def _mock_resp(status: int, content: str = '{"ok": true}', headers: dict | None = None):
    r = MagicMock()
    r.status_code = status
    r.ok = 200 <= status < 300
    r.headers = headers or {}
    r.text = content
    r.json.return_value = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 5}}
    return r


def test_pool_failover_on_429_rotates_immediately():
    eps = [
        ProviderEndpoint(name="nim_1", provider="nvidia_nim", base_url="https://api1/v1", api_key="k1", model="m1", min_interval_sec=0.0),
        ProviderEndpoint(name="groq_1", provider="groq", base_url="https://api2/v1", api_key="k2", model="m2", min_interval_sec=0.0),
    ]
    client = PooledAPIClient(eps)
    called_urls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        called_urls.append(url)
        if "api1" in url:
            return _mock_resp(429, "rate limited")
        return _mock_resp(200, '{"text": "from_groq"}')

    client._session.post = fake_post
    out = client.call("hello", schema={"type": "object"})
    assert out == '{"text": "from_groq"}'
    assert called_urls == ["https://api1/v1/chat/completions", "https://api2/v1/chat/completions"]
    assert client.stats["status_429_count"] == 1
    assert client.stats["failover_count"] == 1


def test_pool_skips_text_only_key_when_image_present(tmp_path):
    img = tmp_path / "diag.png"
    from PIL import Image
    Image.new("RGB", (32, 32), color="white").save(img)

    eps = [
        ProviderEndpoint(name="text_only", provider="deepseek", base_url="https://ds/v1", api_key="k1", model="ds", supports_vlm=False, min_interval_sec=0.0),
        ProviderEndpoint(name="vlm_ok", provider="gemini", base_url="https://gem/v1", api_key="k2", model="gem", vlm_model="gem", supports_vlm=True, min_interval_sec=0.0),
    ]
    client = PooledAPIClient(eps)
    called_urls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        called_urls.append(url)
        return _mock_resp(200, '{"text": "vlm_ok"}')

    client._session.post = fake_post
    out = client.call("describe diagram", image_path=str(img))
    assert out == '{"text": "vlm_ok"}'
    assert called_urls == ["https://gem/v1/chat/completions"]


def test_pool_raises_when_all_keys_exhausted(monkeypatch):
    monkeypatch.setattr(pool_mod.time, "sleep", lambda s: None)
    eps = [
        ProviderEndpoint(name="k1", provider="nvidia_nim", base_url="https://api1/v1", api_key="k1", model="m1", min_interval_sec=0.0),
    ]
    client = PooledAPIClient(eps, max_total_sec=0.05, max_attempts_per_call=2)
    client._session.post = MagicMock(return_value=_mock_resp(429, "limit"))
    with pytest.raises(APIError, match=r"429|cooldown|exhausted"):
        client.call("hello")


def test_load_pool_from_env_and_json(tmp_path, monkeypatch):
    cfg_file = tmp_path / "pool.json"
    cfg_file.write_text(json.dumps([
        {"name": "custom_or", "provider": "openrouter", "api_key": "sk-or-123"}
    ]), encoding="utf-8")
    monkeypatch.setenv("AION_API_KEYS", "nvapi-111, nvapi-222")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-333")
    eps = load_pool_from_env(cfg_file)
    names = [e.provider for e in eps]
    assert "openrouter" in names
    assert names.count("nvidia_nim") >= 2
    assert "groq" in names
