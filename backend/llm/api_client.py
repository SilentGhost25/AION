"""
Single-provider OpenAI-compatible API-only LLM & VLM client.

No Ollama, no vLLM, no local fallback, no hidden provider switching.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from PIL import Image

from ..diagnostics.run_diagnostics import get_current_call_context, record_llm_call_event

_PACE_LOCK = threading.Lock()
_NEXT_ALLOWED_BY_URL: Dict[str, float] = {}


def _parse_retry_after(header_val: Optional[str], fallback_sec: float) -> float:
    """Parse numeric seconds or RFC 7231 HTTP-date Retry-After header."""
    if not header_val:
        return fallback_sec
    raw = header_val.strip()
    if not raw:
        return fallback_sec
    try:
        val = float(raw)
        return max(0.0, val)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return fallback_sec


class APIError(RuntimeError):
    """Raised on non-recoverable external API failure."""


class APITimeoutError(TimeoutError, APIError):
    """Raised when the external API request times out."""


@dataclass(frozen=True)
class APIConfig:
    provider: str
    base_url: str
    api_key: str
    model: str
    vlm_model: str
    timeout_sec: int = 60
    vlm_timeout_sec: int = 60
    max_retries: int = 2
    max_tokens: int = 4096
    max_total_sec: float = 120.0

    @classmethod
    def from_env(cls) -> "APIConfig":
        provider = os.getenv("AION_API_PROVIDER", "nvidia_nim").strip()
        base_url = os.getenv("AION_API_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
        api_key = (
            os.getenv("AION_API_KEY")
            or os.getenv("NVIDIA_API_KEY")
            or ""
        ).strip()
        model = os.getenv("AION_API_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip()
        vlm_model = os.getenv("AION_API_VLM_MODEL", model).strip()
        return cls(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            vlm_model=vlm_model,
            timeout_sec=int(os.getenv("AION_API_TIMEOUT", "60")),
            vlm_timeout_sec=int(os.getenv("AION_VLM_TIMEOUT", "60")),
            max_retries=int(os.getenv("AION_API_MAX_RETRIES", "2")),
            max_tokens=int(os.getenv("AION_API_MAX_TOKENS", "4096")),
            max_total_sec=float(os.getenv("AION_API_MAX_TOTAL_SEC", "120")),
        )


def _extract_json_text(raw: str) -> str:
    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def _encode_image_data_url(image_path: str, max_side: int = 1024) -> str:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Visual asset not found: {image_path}")
    with Image.open(p) as img:
        img = img.convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class APIClient:
    """Clean, bounded, API-only LLM and VLM client."""

    TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

    def __init__(self, config: Optional[APIConfig] = None) -> None:
        self.config = config or APIConfig.from_env()
        self._session = requests.Session()
        self.last_provider_name = self.config.provider
        self.last_usage: Dict[str, Any] = {}
        self._min_interval_sec = float(os.getenv("AION_API_MIN_INTERVAL", "0.35"))
        self.stats: Dict[str, Any] = {
            "request_count": 0,
            "status_429_count": 0,
            "retry_count": 0,
            "total_wait_sec": 0.0,
            "last_error_detail": None,
        }

    def _pace_shared(self, deadline: float) -> None:
        if self._min_interval_sec <= 0:
            return
        with _PACE_LOCK:
            now = time.monotonic()
            next_allowed = _NEXT_ALLOWED_BY_URL.get(self.config.base_url, 0.0)
            wait_s = max(0.0, next_allowed - now)
            reserved_at = max(now, next_allowed)
            _NEXT_ALLOWED_BY_URL[self.config.base_url] = reserved_at + self._min_interval_sec
        if wait_s > 0:
            remaining = max(0.0, deadline - time.monotonic())
            capped = min(wait_s, remaining)
            if capped > 0:
                time.sleep(capped)
                self.stats["total_wait_sec"] += capped

    def call(
        self,
        prompt: str,
        schema: Optional[dict] = None,
        image_path: Optional[str] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        if not self.config.api_key:
            raise APIError(
                f"API key missing for provider '{self.config.provider}'. "
                "Set AION_API_KEY (or NVIDIA_API_KEY) in environment."
            )

        is_vision = bool(image_path)
        model_id = self.config.vlm_model if is_vision else self.config.model
        timeout = self.config.vlm_timeout_sec if is_vision else self.config.timeout_sec
        eff_temp = 0.1 if temperature is None else float(temperature)

        if is_vision:
            data_url = _encode_image_data_url(str(image_path))
            messages = [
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
            "max_tokens": self.config.max_tokens,
        }
        if seed is not None:
            body["seed"] = int(seed)
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
        if "nemotron-3.5" in model_id.lower():
            body["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        endpoint = f"{self.config.base_url}/chat/completions"

        last_exc: Optional[Exception] = None
        attempts = max(1, self.config.max_retries + 1)
        max_429_attempts = max(attempts, 4)
        deadline = time.monotonic() + max(1.0, float(self.config.max_total_sec))
        attempt = 0
        logical_call_id = get_current_call_context().get("logical_call_id") or uuid.uuid4().hex
        model_id = str(body.get("model") or self.config.model)

        def _sleep_bounded(wait_s: float) -> bool:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            capped = min(max(0.0, wait_s), remaining)
            if capped > 0:
                time.sleep(capped)
                self.stats["total_wait_sec"] += capped
            return True

        while attempt < max_429_attempts:
            attempt += 1
            self._pace_shared(deadline)
            self.stats["request_count"] += 1
            t0 = time.monotonic()
            try:
                resp = self._session.post(endpoint, headers=headers, json=body, timeout=timeout)
            except requests.Timeout as exc:
                last_exc = APITimeoutError(f"{self.config.provider} timed out after {timeout}s: {exc}")
                self.stats["last_error_detail"] = str(last_exc)
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    outcome="timeout",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                if attempt < attempts and _sleep_bounded(min(2 ** (attempt - 1), 4)):
                    self.stats["retry_count"] += 1
                    continue
                raise last_exc from exc
            except requests.RequestException as exc:
                last_exc = APIError(f"{self.config.provider} connection error: {exc}")
                self.stats["last_error_detail"] = str(last_exc)
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    outcome="connection_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                if attempt < attempts and _sleep_bounded(min(2 ** (attempt - 1), 4)):
                    self.stats["retry_count"] += 1
                    continue
                raise last_exc from exc

            if resp.status_code == 429:
                self.stats["status_429_count"] += 1
                last_exc = APIError(
                    f"{self.config.provider} transient HTTP 429: {resp.text[:300]}"
                )
                self.stats["last_error_detail"] = str(last_exc)
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=429,
                    outcome="rate_limit_429",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                if attempt < max_429_attempts:
                    raw_wait = _parse_retry_after(
                        resp.headers.get("Retry-After"),
                        fallback_sec=min(12.0 * attempt, 30.0),
                    )
                    wait_s = max(1.0, min(raw_wait, 35.0))
                    if _sleep_bounded(wait_s):
                        self.stats["retry_count"] += 1
                        continue
                raise last_exc

            if resp.status_code in self.TRANSIENT_STATUSES:
                last_exc = APIError(
                    f"{self.config.provider} transient HTTP {resp.status_code}: {resp.text[:300]}"
                )
                self.stats["last_error_detail"] = str(last_exc)
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=resp.status_code,
                    outcome="transient_http_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                if attempt < attempts and _sleep_bounded(min(2 ** (attempt - 1), 4)):
                    self.stats["retry_count"] += 1
                    continue
                raise last_exc

            if not resp.ok:
                last_exc = APIError(
                    f"{self.config.provider} HTTP {resp.status_code}: {resp.text[:400]}"
                )
                self.stats["last_error_detail"] = str(last_exc)
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=resp.status_code,
                    outcome="http_error",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail=str(last_exc),
                    logical_call_id=logical_call_id,
                )
                raise last_exc

            try:
                payload = resp.json()
            except ValueError as exc:
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=resp.status_code,
                    outcome="invalid_response",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail="non-JSON body",
                    logical_call_id=logical_call_id,
                )
                raise APIError(f"{self.config.provider} returned non-JSON body") from exc

            choices = payload.get("choices") or []
            if not choices:
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=resp.status_code,
                    outcome="invalid_response",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail="empty choices",
                    logical_call_id=logical_call_id,
                )
                raise APIError(f"{self.config.provider} returned empty choices")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if content is None or not str(content).strip():
                record_llm_call_event(
                    endpoint_name=self.config.provider,
                    provider=self.config.provider,
                    model_id=model_id,
                    attempt_number=attempt,
                    http_status=resp.status_code,
                    outcome="invalid_response",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    error_detail="empty message content",
                    logical_call_id=logical_call_id,
                )
                raise APIError(f"{self.config.provider} returned empty message content")

            self.last_provider_name = self.config.provider
            self.last_usage = payload.get("usage") or {}
            record_llm_call_event(
                endpoint_name=self.config.provider,
                provider=self.config.provider,
                model_id=model_id,
                attempt_number=attempt,
                http_status=resp.status_code,
                outcome="success",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                logical_call_id=logical_call_id,
            )
            return _extract_json_text(str(content))

        if last_exc is not None:
            raise last_exc
        raise APIError(f"{self.config.provider} failed after {attempts} attempts")
