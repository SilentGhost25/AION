"""Thread-safe multi-provider, multi-key API pool with 429 cooldown rotation."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from ..diagnostics.run_diagnostics import get_current_call_context, record_llm_call_event
from .api_client import APIClient, APIConfig, APIError, APITimeoutError, _encode_image_data_url, _extract_json_text, _parse_retry_after


@dataclass
class ProviderEndpoint:
    """Single API key + provider endpoint entry in the pool."""

    name: str
    provider: str
    base_url: str
    api_key: str
    model: str
    vlm_model: str = ""
    supports_vlm: bool = True
    min_interval_sec: float = 0.5
    timeout_sec: int = 60
    max_tokens: int = 4096
    extra_body: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.vlm_model:
            self.vlm_model = self.model


@dataclass
class _SlotState:
    endpoint: ProviderEndpoint
    next_available_at: float = 0.0
    cooldown_until: float = 0.0
    requests: int = 0
    successes: int = 0
    rate_limits_429: int = 0
    errors: int = 0


_PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "nvidia_nim": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "vlm_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "supports_vlm": True,
        "min_interval_sec": 1.0,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "vlm_model": "",
        "supports_vlm": False,
        "min_interval_sec": 0.4,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "vlm_model": "qwen/qwen2.5-vl-72b-instruct:free",
        "supports_vlm": True,
        "min_interval_sec": 0.5,
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "vlm_model": "gpt-4o-mini",
        "supports_vlm": True,
        "min_interval_sec": 0.2,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "vlm_model": "gemini-2.5-flash",
        "supports_vlm": True,
        "min_interval_sec": 0.5,
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "vlm_model": "meta-llama/Llama-3.2-11B-Vision-Instruct-Turbo",
        "supports_vlm": True,
        "min_interval_sec": 0.3,
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "vlm_model": "",
        "supports_vlm": False,
        "min_interval_sec": 0.3,
    },
}


def load_pool_from_env(config_path: Optional[Path] = None) -> List[ProviderEndpoint]:
    """Load ProviderEndpoints from a JSON file, AION_API_POOL_JSON, and/or env vars."""
    endpoints: List[ProviderEndpoint] = []

    raw_json = ""
    if config_path and Path(config_path).exists():
        raw_json = Path(config_path).read_text(encoding="utf-8")
    elif os.getenv("AION_API_POOL_JSON"):
        raw_json = os.getenv("AION_API_POOL_JSON", "")
    elif os.getenv("AION_API_POOL_FILE") and Path(os.getenv("AION_API_POOL_FILE", "")).exists():
        raw_json = Path(os.getenv("AION_API_POOL_FILE", "")).read_text(encoding="utf-8")

    if raw_json.strip():
        data = json.loads(raw_json)
        if not isinstance(data, list):
            raise ValueError("Pool JSON must be a list of provider endpoint objects.")
        for idx, item in enumerate(data):
            key = str(item.get("api_key") or "").strip()
            if not key:
                continue
            prov = str(item.get("provider") or "custom").strip()
            preset = _PROVIDER_PRESETS.get(prov, {})
            endpoints.append(
                ProviderEndpoint(
                    name=str(item.get("name") or f"{prov}_{idx + 1}"),
                    provider=prov,
                    base_url=str(item.get("base_url") or preset.get("base_url") or ""),
                    api_key=key,
                    model=str(item.get("model") or preset.get("model") or ""),
                    vlm_model=str(item.get("vlm_model") or preset.get("vlm_model") or item.get("model") or ""),
                    supports_vlm=bool(item.get("supports_vlm", preset.get("supports_vlm", True))),
                    min_interval_sec=float(item.get("min_interval_sec", preset.get("min_interval_sec", 0.5))),
                    timeout_sec=int(item.get("timeout_sec", 60)),
                    max_tokens=int(item.get("max_tokens", 4096)),
                    extra_body=dict(item.get("extra_body") or {}),
                )
            )

    # Multi-key env vars per provider
    env_sources = [
        ("nvidia_nim", ["AION_API_KEYS", "NVIDIA_API_KEYS", "AION_API_KEY", "NVIDIA_API_KEY"]),
        ("groq", ["GROQ_API_KEYS", "GROQ_API_KEY"]),
        ("openrouter", ["OPENROUTER_API_KEYS", "OPENROUTER_API_KEY"]),
        ("gemini", ["GEMINI_API_KEYS", "GEMINI_API_KEY"]),
        ("openai", ["OPENAI_API_KEYS", "OPENAI_API_KEY"]),
        ("together", ["TOGETHER_API_KEYS", "TOGETHER_API_KEY"]),
        ("deepseek", ["DEEPSEEK_API_KEYS", "DEEPSEEK_API_KEY"]),
    ]
    seen_keys = {(e.base_url, e.api_key) for e in endpoints}
    for prov, var_names in env_sources:
        preset = _PROVIDER_PRESETS[prov]
        idx_counter = 0
        for var in var_names:
            val = os.getenv(var, "")
            for tok in re_split_keys(val):
                idx_counter += 1
                base_url = (
                    os.getenv("AION_API_BASE_URL", preset["base_url"]).rstrip("/")
                    if prov == "nvidia_nim"
                    else preset["base_url"]
                )
                if (base_url, tok) in seen_keys:
                    continue
                seen_keys.add((base_url, tok))
                model = (
                    os.getenv("AION_API_MODEL", preset["model"])
                    if prov == "nvidia_nim"
                    else preset["model"]
                )
                vlm_model = (
                    os.getenv("AION_API_VLM_MODEL", preset["vlm_model"])
                    if prov == "nvidia_nim"
                    else preset["vlm_model"]
                )
                endpoints.append(
                    ProviderEndpoint(
                        name=f"{prov}_{idx_counter}",
                        provider=prov,
                        base_url=base_url,
                        api_key=tok,
                        model=model,
                        vlm_model=vlm_model,
                        supports_vlm=bool(preset["supports_vlm"]),
                        min_interval_sec=float(preset["min_interval_sec"]),
                    )
                )

    return endpoints


def re_split_keys(raw: str) -> List[str]:
    if not raw:
        return []
    out: List[str] = []
    for part in raw.replace("\n", ",").replace(";", ",").split(","):
        s = part.strip()
        if s:
            out.append(s)
    return out


class PooledAPIClient:
    """
    Drop-in replacement for APIClient that rotates across multiple API keys and providers.
    On HTTP 429 or transient error, puts that key into cooldown and immediately fails over
    to the next available healthy key in the pool.
    """

    TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        endpoints: List[ProviderEndpoint],
        max_total_sec: float = 120.0,
        max_attempts_per_call: int = 8,
    ) -> None:
        if not endpoints:
            raise APIError("API pool is empty. Provide at least one API key/provider.")
        self._lock = threading.Lock()
        self._slots: List[_SlotState] = [_SlotState(ep) for ep in endpoints]
        self._cursor = 0
        self._max_total_sec = max_total_sec
        self._max_attempts_per_call = max_attempts_per_call
        self._session = requests.Session()
        self.last_provider_name = endpoints[0].provider
        self.last_usage: Dict[str, Any] = {}
        self.stats: Dict[str, Any] = {
            "request_count": 0,
            "status_429_count": 0,
            "failover_count": 0,
            "total_wait_sec": 0.0,
            "last_error_detail": None,
        }

    def pool_summary(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": s.endpoint.name,
                    "provider": s.endpoint.provider,
                    "supports_vlm": s.endpoint.supports_vlm,
                    "requests": s.requests,
                    "successes": s.successes,
                    "rate_limits_429": s.rate_limits_429,
                    "errors": s.errors,
                }
                for s in self._slots
            ]

    def _acquire_slot(self, require_vlm: bool, deadline: float) -> _SlotState:
        while True:
            now = time.monotonic()
            with self._lock:
                candidates = [
                    (idx, s)
                    for idx, s in enumerate(self._slots)
                    if (not require_vlm or (s.endpoint.supports_vlm and s.endpoint.vlm_model))
                ]
                if not candidates:
                    raise APIError("No VLM-capable endpoint available in API pool.")

                # Pick round-robin among immediately ready (not in cooldown, past pacing)
                n = len(self._slots)
                ready = []
                for offset in range(n):
                    idx = (self._cursor + offset) % n
                    s = self._slots[idx]
                    if require_vlm and not (s.endpoint.supports_vlm and s.endpoint.vlm_model):
                        continue
                    ready_at = max(s.cooldown_until, s.next_available_at)
                    ready.append((ready_at, idx, s))

                ready.sort(key=lambda item: item[0])
                earliest_at, best_idx, best_slot = ready[0]
                wait_s = max(0.0, earliest_at - now)
                if wait_s == 0.0:
                    best_slot.next_available_at = now + best_slot.endpoint.min_interval_sec
                    best_slot.requests += 1
                    self._cursor = (best_idx + 1) % n
                    return best_slot

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise APIError("API pool deadline exceeded while all keys are in cooldown.")
            sleep_s = min(wait_s, remaining, 5.0)
            time.sleep(sleep_s)
            with self._lock:
                self.stats["total_wait_sec"] += sleep_s

    def _mark_cooldown(self, slot: _SlotState, cooldown_sec: float, is_429: bool) -> None:
        now = time.monotonic()
        with self._lock:
            slot.cooldown_until = max(slot.cooldown_until, now + cooldown_sec)
            if is_429:
                slot.rate_limits_429 += 1
                self.stats["status_429_count"] += 1
            else:
                slot.errors += 1
            self.stats["failover_count"] += 1

    def call(
        self,
        prompt: str,
        schema: Optional[dict] = None,
        image_path: Optional[str] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        is_vision = bool(image_path)
        deadline = time.monotonic() + self._max_total_sec
        last_exc: Optional[Exception] = None

        data_url = _encode_image_data_url(str(image_path)) if is_vision else None
        max_tries = max(self._max_attempts_per_call, len(self._slots) * 2)
        logical_call_id = get_current_call_context().get("logical_call_id") or uuid.uuid4().hex
        prev_endpoint_name: Optional[str] = None

        for attempt_idx in range(1, max_tries + 1):
            if time.monotonic() >= deadline:
                break
            slot = self._acquire_slot(require_vlm=is_vision, deadline=deadline)
            ep = slot.endpoint
            model_id = ep.vlm_model if is_vision else ep.model
            eff_temp = 0.1 if temperature is None else float(temperature)
            fallback_from = prev_endpoint_name if (prev_endpoint_name and prev_endpoint_name != ep.name) else None
            t0 = time.monotonic()

            if is_vision and data_url:
                messages: List[Dict[str, Any]] = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ]
            else:
                messages = [{"role": "user", "content": prompt}]

            body: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": eff_temp,
                "max_tokens": ep.max_tokens,
            }
            if seed is not None:
                body["seed"] = int(seed)
            if schema is not None:
                body["response_format"] = {"type": "json_object"}
            if "nemotron-3.5" in model_id.lower():
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if ep.extra_body:
                body.update(ep.extra_body)

            headers = {
                "Authorization": f"Bearer {ep.api_key}",
                "Content-Type": "application/json",
            }
            endpoint_url = f"{ep.base_url}/chat/completions"

            with self._lock:
                self.stats["request_count"] += 1

            try:
                resp = self._session.post(endpoint_url, headers=headers, json=body, timeout=ep.timeout_sec)
            except requests.Timeout as exc:
                last_exc = APITimeoutError(f"{ep.name} timed out after {ep.timeout_sec}s: {exc}")
                self.stats["last_error_detail"] = str(last_exc)
                self._mark_cooldown(slot, cooldown_sec=3.0, is_429=False)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    outcome="timeout",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue
            except requests.RequestException as exc:
                last_exc = APIError(f"{ep.name} connection error: {exc}")
                self.stats["last_error_detail"] = str(last_exc)
                self._mark_cooldown(slot, cooldown_sec=5.0, is_429=False)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    outcome="connection_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue

            if resp.status_code == 429:
                last_exc = APIError(f"{ep.name} HTTP 429: {resp.text[:250]}")
                self.stats["last_error_detail"] = str(last_exc)
                cd = _parse_retry_after(resp.headers.get("Retry-After"), fallback_sec=15.0)
                self._mark_cooldown(slot, cooldown_sec=max(2.0, min(cd, 45.0)), is_429=True)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    http_status=429,
                    outcome="rate_limit_429",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue

            if resp.status_code in self.TRANSIENT_STATUSES:
                last_exc = APIError(f"{ep.name} HTTP {resp.status_code}: {resp.text[:250]}")
                self.stats["last_error_detail"] = str(last_exc)
                self._mark_cooldown(slot, cooldown_sec=5.0, is_429=False)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    http_status=resp.status_code,
                    outcome="transient_http_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue

            if not resp.ok:
                last_exc = APIError(f"{ep.name} HTTP {resp.status_code}: {resp.text[:300]}")
                self.stats["last_error_detail"] = str(last_exc)
                self._mark_cooldown(slot, cooldown_sec=10.0, is_429=False)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    http_status=resp.status_code,
                    outcome="http_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue

            try:
                payload = resp.json()
                choices = payload.get("choices") or []
                content = (choices[0].get("message") or {}).get("content") if choices else None
                if content is None or not str(content).strip():
                    raise ValueError("empty content")
            except Exception as exc:
                last_exc = APIError(f"{ep.name} invalid JSON/choices: {exc}")
                self.stats["last_error_detail"] = str(last_exc)
                self._mark_cooldown(slot, cooldown_sec=3.0, is_429=False)
                record_llm_call_event(
                    endpoint_name=ep.name,
                    provider=ep.provider,
                    model_id=model_id,
                    attempt_number=attempt_idx,
                    http_status=resp.status_code,
                    outcome="invalid_response",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    fallback_from_endpoint=fallback_from,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                prev_endpoint_name = ep.name
                continue

            with self._lock:
                slot.successes += 1
                self.last_provider_name = ep.provider
                self.last_usage = payload.get("usage") or {}
            record_llm_call_event(
                endpoint_name=ep.name,
                provider=ep.provider,
                model_id=model_id,
                attempt_number=attempt_idx,
                http_status=resp.status_code,
                outcome="success",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                fallback_from_endpoint=fallback_from,
                logical_call_id=logical_call_id,
            )
            return _extract_json_text(str(content))

        if last_exc is not None:
            raise last_exc
        raise APIError("API pool exhausted all attempts before completion.")
