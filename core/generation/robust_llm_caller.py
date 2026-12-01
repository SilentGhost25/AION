# core/generation/robust_llm_caller.py

import os, time, json, logging, re
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple

LOG = logging.getLogger("aion.llm")


def _default_seed() -> int:
    try:
        return int(os.environ.get("AION_SEED", "42"))
    except (ValueError, TypeError):
        return 42


@dataclass
class LLMRequest:
    model         : str
    prompt        : str
    schema        : Optional[dict] = None
    temperature   : float = 0.1
    seed          : int = field(default_factory=_default_seed)
    timeout_sec   : int = 45
    max_tokens    : int = 4096
    subject       : str = ""


@dataclass
class LLMResponse:
    success     : bool
    text        : Optional[str]
    parsed      : Optional[dict]
    elapsed_sec : float
    error       : Optional[str] = None
    timed_out   : bool = False


def _parse_json_response(raw_text: str) -> dict:
    """
    Extract and parse JSON object from raw LLM output.
    Recovers valid JSON even if model wraps in markdown code fences,
    prepends conversational intro text, or appends commentary.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("empty response from LLM")

    # If wrapped in markdown code fence (``` or ```json)
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        for block in blocks:
            b_clean = block.strip()
            s = b_clean.find("{")
            e = b_clean.rfind("}")
            if s != -1 and e != -1 and e >= s:
                try:
                    return json.loads(b_clean[s : e + 1])
                except Exception:
                    pass

    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")

    # First attempt: parse first valid JSON object via raw_decode (tolerates trailing text/tokens)
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Second attempt: extract between first '{' and last '}'
    end = text.rfind("}")
    if end == -1 or end < start:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")

    return json.loads(text[start : end + 1])


class RobustLLMCaller:
    """
    ONE inference request per call.
    Does NOT own retry logic — SlotOrchestrator owns all retries.
    Supports both Ollama and vLLM backends.
    """


    def __init__(self, backend: Optional[str] = None, host: Optional[str] = None):
        env_b = backend or os.environ.get("AION_BACKEND") or os.environ.get("LLM_BACKEND") or os.environ.get("BACKEND")
        if not env_b:
            import requests as req
            try:
                if req.get("http://localhost:8000/v1/models", timeout=0.3).status_code == 200:
                    env_b = "vllm"
            except Exception:
                pass
        self.backend = (env_b or "ollama").lower().strip()
        if host:
            self.host = host.rstrip("/")
        else:
            if self.backend in ("api", "groq", "nim", "nvidia_nim"):
                self.host = "api"
            elif self.backend == "vllm":
                self.host = (os.environ.get("AION_LLM_HOST") or os.environ.get("LLM_BASE_URL") or os.environ.get("LLM_HOST") or os.environ.get("VLLM_URL") or "http://localhost:8000").rstrip("/")
            else:
                raw_host = (os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_HOST") or os.environ.get("AION_LLM_HOST") or "http://localhost:11434").strip()
                if not raw_host.startswith(("http://", "https://")):
                    raw_host = f"http://{raw_host}"
                raw_host = raw_host.replace("://0.0.0.0", "://127.0.0.1")
                self.host = raw_host.rstrip("/")

    def check_health(self) -> bool:
        """
        Pre-flight readiness probe verifying that the server is reachable AND
        is serving the expected model. Includes a retry policy for PRODUCTION warmup.
        """
        import requests as req
        import time
        from core.config.production_model import get_production_model
        model = os.environ.get("AION_MODEL") or get_production_model()

        if self.backend in ("api", "groq", "nim", "nvidia_nim"):
            return True
        elif self.backend == "vllm":
            last_err = None
            for attempt in range(1, 4):
                try:
                    res = req.get(f"{self.host}/v1/models", timeout=4)
                    if not res.ok:
                        raise RuntimeError(f"vLLM server at {self.host} returned HTTP {res.status_code}")
                    available = [m.get("id") for m in res.json().get("data", [])]
                    if model not in available:
                        for cand in available:
                            if "qwen" in str(cand).lower() and ("14b" in str(cand).lower() or "instruct" in str(cand).lower()):
                                LOG.warning(f"[LLM AUTO-ALIGN] Remapping model '{model}' -> '{cand}' from active vLLM engine")
                                os.environ["AION_MODEL"] = str(cand)
                                model = str(cand)
                                break
                        if model not in available and available:
                            LOG.warning(f"[LLM AUTO-ALIGN] Remapping model '{model}' -> '{available[0]}' from active vLLM engine")
                            os.environ["AION_MODEL"] = str(available[0])
                            model = str(available[0])
                    if model not in available:
                        raise RuntimeError(
                            f"[LLM STARTUP GATE] vLLM is running but does not serve model '{model}'.\n"
                            f"Available models: {available}\n"
                            f"Either update AION_MODEL or restart vLLM with the correct --model flag."
                        )
                    return True
                except Exception as e:
                    last_err = str(e)
                    if "[LLM STARTUP GATE]" in last_err:
                        raise
                if attempt < 3:
                    time.sleep(5)

            # If all 3 attempts failed
            from runtime.profiles import get_active_profile
            try:
                prof = get_active_profile().name.value if hasattr(get_active_profile().name, "value") else str(get_active_profile().name)
            except Exception:
                prof = os.environ.get("AION_PROFILE", "LAPTOP_FAST")

            if prof == "PRODUCTION" or os.environ.get("AION_PROFILE") == "PRODUCTION":
                raise RuntimeError(
                    "[AION-FATAL] Production profile requires an active vLLM engine at http://localhost:8000/v1/models.\n"
                    f"  Attempted: GET {self.host}/v1/models (Failed after 3 attempts: {last_err})\n"
                    "  Ensure vLLM is running:\n"
                    "    python -m vllm.entrypoints.openai.api_server \\\n"
                    "      --model Qwen/Qwen2.5-14B-Instruct-AWQ \\\n"
                    "      --port 8000 --gpu-memory-utilization 0.85\n"
                    "  To run in local developer mode, start with: AION_PROFILE=LAPTOP_FAST"
                )
            else:
                LOG.warning(f"[LLM HEALTH] vLLM health check failed after 3 retries ({last_err}); falling back to Ollama.")
                return False
        else:
            try:
                res = req.get(f"{self.host}/api/tags", timeout=3)
                if not res.ok:
                    raise RuntimeError(f"Ollama server at {self.host} returned HTTP {res.status_code}")
                available = [m.get("name") for m in res.json().get("models", [])]
                if not any(model == m or model in m for m in available if m):
                    LOG.warning(f"[LLM HEALTH] Model '{model}' not found in Ollama tags {available}")
                return True
            except Exception as e:
                LOG.error(f"[LLM HEALTH] Ollama health check failed: {e}")
                raise

    def call(self, request: LLMRequest) -> LLMResponse:
        start = time.monotonic()
        try:
            if self.backend in ("api", "groq", "nim", "nvidia_nim"):
                return self._call_api(request, start)
            elif self.backend == "ollama":
                return self._call_ollama(request, start)
            elif self.backend == "vllm":
                return self._call_vllm(request, start)
            raise ValueError(f"Unknown backend: {self.backend}")
        except TimeoutError:
            elapsed = time.monotonic() - start
            LOG.warning(f"[LLM] Timeout after {elapsed:.1f}s for {request.model}")
            return LLMResponse(
                success=False, text=None, parsed=None,
                elapsed_sec=elapsed, timed_out=True,
                error="LLM_TIMEOUT"
            )
        except Exception as e:
            elapsed = time.monotonic() - start
            LOG.error(f"[LLM] Error: {e}")
            return LLMResponse(
                success=False, text=None, parsed=None,
                elapsed_sec=elapsed, error=str(e)
            )

    def _call_api(self, request: LLMRequest, start: float) -> LLMResponse:
        from core.generation.agents.dependency_factory import default_api_caller_factory
        caller = default_api_caller_factory()
        if caller is None:
            raise RuntimeError("API backend requested but no API caller could be constructed")
        try:
            raw = caller.call(
                prompt=request.prompt,
                schema=request.schema,
                temperature=request.temperature,
                seed=request.seed,
            )
        except TypeError:
            raw = caller.call(prompt=request.prompt, schema=request.schema)
        elapsed = time.monotonic() - start
        if isinstance(raw, dict):
            import json
            return LLMResponse(success=True, text=json.dumps(raw), parsed=raw, elapsed_sec=elapsed)
        elif isinstance(raw, str):
            try:
                parsed = _parse_json_response(raw)
            except Exception:
                parsed = None
            return LLMResponse(success=True, text=raw, parsed=parsed, elapsed_sec=elapsed)
        return LLMResponse(success=False, text=str(raw), parsed=None, elapsed_sec=elapsed, error="Unknown API response format")

    def _call_ollama(self, request: LLMRequest, start: float) -> LLMResponse:
        import requests as req
        payload: Dict[str, Any] = {
            "model"  : request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "stream"  : False,
            "options" : {
                "temperature": request.temperature,
                "seed"       : request.seed,
                "num_ctx"    : 8192,
                "num_thread" : int(os.environ.get("OLLAMA_NUM_THREADS", "16")),
            }
        }
        if request.schema:
            payload["format"] = request.schema

        try:
            response = req.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=request.timeout_sec,
            )
        except req.exceptions.Timeout:
            raise TimeoutError(f"Request to Ollama timed out after {request.timeout_sec}s")

        elapsed = time.monotonic() - start

        if not response.ok:
            return LLMResponse(
                success=False, text=None, parsed=None,
                elapsed_sec=elapsed, error=f"HTTP {response.status_code}"
            )

        resp_data = response.json()
        raw_text = resp_data.get("message", {}).get("content", "") or resp_data.get("response", "")

        # Truncation check
        max_tok = getattr(request, "max_tokens", 4096)
        if not raw_text.strip().endswith("}") and len(raw_text.split()) >= max_tok * 0.9:
            LOG.warning(f"[LLM] Generation truncated at max_tokens={max_tok} ({len(raw_text.split())} words generated).")
            return LLMResponse(
                success=False, text=raw_text, parsed=None,
                elapsed_sec=elapsed, error="TRUNCATED_AT_MAX_TOKENS"
            )

        # Extract JSON from response
        try:
            parsed = _parse_json_response(raw_text)
            return LLMResponse(
                success=True, text=raw_text, parsed=parsed, elapsed_sec=elapsed
            )
        except Exception as e:
            return LLMResponse(
                success=False, text=raw_text, parsed=None,
                elapsed_sec=elapsed, error=f"JSON_PARSE_ERROR: {e}"
            )

    _VLLM_CAPABILITY_CACHE: Dict[Tuple[str, str, str], Tuple[Optional[str], Optional[str]]] = {}

    def _ensure_vllm_structured_mode(
        self, req_module: Any, model_name: str, timeout_sec: float
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Inspect vLLM /version, select the appropriate structured decoding format
        (structured_outputs for >=0.12, json_schema or guided_json for older),
        run a small real capability probe, and cache by (host, model, version).
        """
        vllm_ver = "unknown"
        try:
            vr = req_module.get(f"{self.host}/version", timeout=min(5.0, timeout_sec))
            if vr.ok:
                vdata = vr.json()
                vllm_ver = str(vdata.get("version") or "unknown")
        except Exception:
            pass

        cache_key = (self.host, model_name, vllm_ver)
        if cache_key in self._VLLM_CAPABILITY_CACHE:
            return self._VLLM_CAPABILITY_CACHE[cache_key]

        probe_schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["status", "count"],
            "additionalProperties": False,
        }

        # Prioritize standard OpenAI json_schema (natively supported by vLLM via xgrammar/outlines),
        # followed by native guided_json, then structured_outputs
        candidates = ["json_schema", "guided_json", "structured_outputs"]

        last_err = "No structured decoding mode succeeded"
        for mode in candidates:
            probe_payload: Dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": 'Return JSON {"status": "ok", "count": 1}.'}],
                "max_tokens": 32,
                "temperature": 0.0,
            }
            if mode == "json_schema":
                probe_payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "cap_probe", "schema": probe_schema, "strict": True},
                }
            elif mode == "guided_json":
                probe_payload["guided_json"] = probe_schema
                probe_payload["extra_body"] = {"guided_json": probe_schema}
            else:  # structured_outputs
                probe_payload["extra_body"] = {"structured_outputs": {"json": probe_schema}}
                probe_payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "cap_probe", "schema": probe_schema, "strict": True},
                }

            try:
                pr = req_module.post(
                    f"{self.host}/v1/chat/completions",
                    json=probe_payload,
                    timeout=min(10.0, timeout_sec),
                )
                if not pr.ok:
                    last_err = f"{mode} HTTP {pr.status_code}: {pr.text[:120]}"
                    continue
                pdata = pr.json()
                raw = ((pdata.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                parsed = _parse_json_response(raw)
                if (
                    isinstance(parsed, dict)
                    and set(parsed.keys()) == {"status", "count"}
                    and parsed.get("status") == "ok"
                    and type(parsed.get("count")) is int
                    and 1 <= parsed["count"] <= 5
                ):
                    res = (mode, None)
                    self._VLLM_CAPABILITY_CACHE[cache_key] = res
                    return res
                last_err = f"{mode} probe returned non-conforming JSON: {raw[:120]}"
            except Exception as e:
                last_err = f"{mode} probe error: {e}"

        fail_res = (None, f"Structured decoding unsupported on {self.host} ({model_name}, vLLM={vllm_ver}): {last_err}")
        self._VLLM_CAPABILITY_CACHE[cache_key] = fail_res
        return fail_res
    def _call_vllm(self, request: LLMRequest, start: float) -> LLMResponse:
        import requests as req
        max_tok = getattr(request, "max_tokens", 4096)
        model_name = request.model
        env_model = os.environ.get("AION_MODEL") or ""
        # If model_name or AION_MODEL is an Ollama-style tag (e.g. "qwen2.5:14b"), remap to HF vLLM repo ID
        if ":" in model_name or model_name.startswith("qwen2.5") or ":" in env_model:
            model_name = (
                (env_model if env_model and ":" not in env_model and not env_model.startswith("qwen2.5") else None)
                or os.environ.get("AION_VLLM_MODEL")
                or "Qwen/Qwen2.5-14B-Instruct-AWQ"
            )
        elif not model_name.startswith("Qwen/") and env_model and ":" not in env_model:
            model_name = env_model
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": max_tok,
            "temperature": request.temperature,
            "seed": request.seed,
        }
        if request.schema:
            mode, cap_err = self._ensure_vllm_structured_mode(req, model_name, request.timeout_sec)
            if mode is None:
                return LLMResponse(
                    success=False,
                    text=None,
                    parsed=None,
                    elapsed_sec=time.monotonic() - start,
                    error=f"PROVIDER_CAPABILITY_FAILURE: {cap_err}",
                )
            if mode == "json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_response",
                        "schema": request.schema,
                        "strict": True,
                    },
                }
                payload["guided_json"] = request.schema
                payload["extra_body"] = {"guided_json": request.schema}
            elif mode == "structured_outputs":
                payload["extra_body"] = {"structured_outputs": {"json": request.schema}}
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_response",
                        "schema": request.schema,
                        "strict": True,
                    },
                }
            else:  # "guided_json"
                payload["guided_json"] = request.schema
                payload["extra_body"] = {"guided_json": request.schema}
        else:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = req.post(
                f"{self.host}/v1/chat/completions",
                json=payload,
                timeout=request.timeout_sec,
            )
        except req.exceptions.Timeout:
            raise TimeoutError(f"Request to vLLM timed out after {request.timeout_sec}s")

        elapsed = time.monotonic() - start

        if not response.ok:
            return LLMResponse(
                success=False, text=None, parsed=None,
                elapsed_sec=elapsed, error=f"HTTP {response.status_code}: {response.text[:200]}"
            )

        resp_data = response.json()
        choices = resp_data.get("choices", [])
        raw_text = ""
        if choices:
            raw_text = choices[0].get("message", {}).get("content", "") or ""

        # Truncation check
        if not raw_text.strip().endswith("}") and len(raw_text.split()) >= max_tok * 0.9:
            LOG.warning(f"[LLM] vLLM generation truncated at max_tokens={max_tok} ({len(raw_text.split())} words generated).")
            return LLMResponse(
                success=False, text=raw_text, parsed=None,
                elapsed_sec=elapsed, error="TRUNCATED_AT_MAX_TOKENS"
            )

        # Extract JSON from response
        try:
            parsed = _parse_json_response(raw_text)
            return LLMResponse(
                success=True, text=raw_text, parsed=parsed, elapsed_sec=elapsed
            )
        except Exception as e:
            return LLMResponse(
                success=False, text=raw_text, parsed=None,
                elapsed_sec=elapsed, error=f"JSON_PARSE_ERROR: {e}"
            )
