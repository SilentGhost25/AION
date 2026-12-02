"""
Dependency factory for the v3 agent pipeline.

Constructs the five agents with their real callers:
    - PlanningAgent    : no external deps (KG built from artifact)
    - WritingAgent     : LLM caller (required), VLM caller (optional)
    - EvaluationAgent  : API caller (optional; degrades if absent)
    - RefinementAgent  : LLM caller (shared), SymPy verifier
    - CheckingAgent    : no external deps

All construction failures are reported via FactoryResult so the
pipeline bridge can fall back to the legacy path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from core.knowledge import KnowledgeGraphBuilder
from core.api import APIRouter, PROVIDERS
from .checking_agent import CheckingAgent
from .evaluation_agent import EvaluationAgent
from .planning_agent import PlanningAgent
from .refinement_agent import RefinementAgent
from .writing_agent import WritingAgent


# -----------------------------------------------------------------------------
# Factory result
# -----------------------------------------------------------------------------


@dataclass
class FactoryResult:
    success: bool
    planning: Optional[PlanningAgent] = None
    writing: Optional[WritingAgent] = None
    evaluation: Optional[EvaluationAgent] = None
    refinement: Optional[RefinementAgent] = None
    checking: Optional[CheckingAgent] = None
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
    notes: list = field(default_factory=list)


# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------


class DependencyFactory:
    """
    Build the agent graph from the current environment.

    Parameters are callables so the factory is testable without touching
    real LLMs or APIs.
    """

    def __init__(
        self,
        llm_caller_factory: Callable[[], Any],
        vlm_caller_factory: Optional[Callable[[], Any]] = None,
        api_caller_factory: Optional[Callable[[], Any]] = None,
        sympy_verifier_factory: Optional[Callable[[], Any]] = None,
        knowledge_graph_builder_factory: Optional[Callable[[], Any]] = None,
        hybrid_provider_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._make_llm = llm_caller_factory
        self._make_vlm = vlm_caller_factory
        self._make_api = api_caller_factory
        self._make_sympy = sympy_verifier_factory
        self._make_kg_builder = knowledge_graph_builder_factory or KnowledgeGraphBuilder
        self._make_hybrid = hybrid_provider_factory

    def build(self) -> FactoryResult:
        notes: list = []

        # --- LLM caller (required for Writing) ---
        try:
            llm_caller = self._make_llm()
        except Exception as e:
            return FactoryResult(
                success=False,
                failure_code="LLM_CALLER_UNAVAILABLE",
                failure_detail=f"failed to construct LLM caller: {e}",
            )
        if llm_caller is None:
            return FactoryResult(
                success=False,
                failure_code="LLM_CALLER_UNAVAILABLE",
                failure_detail="LLM caller factory returned None",
            )

        # --- VLM caller (optional) ---
        vlm_caller = None
        if self._make_vlm is not None:
            try:
                vlm_caller = self._make_vlm()
                if vlm_caller is None:
                    notes.append("vlm_caller factory returned None; visual slots will use text LLM")
            except Exception as e:
                notes.append(f"vlm_caller unavailable: {e}")

        # --- API caller (optional) ---
        api_caller = None
        if self._make_api is not None:
            try:
                api_caller = self._make_api()
                if api_caller is None:
                    notes.append("api_caller factory returned None; evaluation will degrade")
            except Exception as e:
                notes.append(f"api_caller unavailable: {e}")
        else:
            notes.append("no api_caller_factory provided; evaluation will degrade")

        # --- SymPy verifier (optional) ---
        sympy_verifier = None
        if self._make_sympy is not None:
            try:
                sympy_verifier = self._make_sympy()
                if sympy_verifier is None:
                    notes.append("sympy_verifier factory returned None; numerical repairs unverified")
            except Exception as e:
                notes.append(f"sympy_verifier unavailable: {e}")
        else:
            notes.append("no sympy_verifier_factory provided; numerical repairs unverified")

        # --- Hybrid reasoning provider (optional Strategy B) ---
        hybrid_provider = None
        if self._make_hybrid is not None:
            try:
                hybrid_provider = self._make_hybrid()
            except Exception as e:
                notes.append(f"hybrid_provider unavailable: {e}")

        # --- Build agents ---
        env_max_vis = os.getenv("AION_MAX_VISUAL_SLOTS_PER_MODULE")
        if env_max_vis is not None and env_max_vis.strip().isdigit():
            max_visual = int(env_max_vis.strip())
        else:
            max_visual = 1 if vlm_caller is not None else 0

        planning = PlanningAgent(max_visual_slots_per_module=max_visual)
        writing = (
            WritingAgent(llm_caller=llm_caller, vlm_caller=vlm_caller, max_attempts=5, hybrid_provider=hybrid_provider)
            if hybrid_provider is not None
            else WritingAgent(llm_caller=llm_caller, vlm_caller=vlm_caller, max_attempts=5)
        )
        evaluation = EvaluationAgent(api_caller=api_caller) if api_caller else None
        refinement = RefinementAgent(
            llm_caller=llm_caller if (evaluation is not None) else None,
            sympy_verifier=sympy_verifier,
        )
        checking = CheckingAgent()

        return FactoryResult(
            success=True,
            planning=planning,
            writing=writing,
            evaluation=evaluation,
            refinement=refinement,
            checking=checking,
            notes=notes,
        )


# -----------------------------------------------------------------------------
# Real caller constructors (used by the pipeline bridge, not by tests)
# -----------------------------------------------------------------------------


class RobustLLMCallerAdapter:
    """Adapter bridging RobustLLMCaller to the v3 LLMCaller protocol."""

    def __init__(self, caller: Optional[Any] = None) -> None:
        from core.generation.robust_llm_caller import RobustLLMCaller
        self._caller = caller or RobustLLMCaller()
        self._last_provider_name: Optional[str] = getattr(self._caller, "backend", "local_llm")

    @property
    def last_provider_name(self) -> Optional[str]:
        return self._last_provider_name

    def call(
        self,
        prompt: str,
        schema: Optional[dict] = None,
        image_path: Optional[str] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Any:
        from core.generation.robust_llm_caller import LLMRequest
        from core.config.production_model import get_production_model
        model = os.getenv("AION_MODEL") or get_production_model()
        backend = (getattr(self._caller, "backend", "") or os.getenv("AION_BACKEND") or "").lower().strip()
        if backend == "vllm" and (not model or model == "qwen2.5:14b" or ":" in model):
            model = os.getenv("AION_VLLM_MODEL") or "Qwen/Qwen2.5-14B-Instruct-AWQ"
        timeout = int(os.getenv("AION_LLM_TIMEOUT", "180"))

        if temperature is not None:
            eff_temperature = float(temperature)
            if not (0.0 <= eff_temperature <= 2.0):
                raise ValueError(f"temperature {eff_temperature} out of bounds [0.0, 2.0]")
        else:
            raw_temp = os.getenv("AION_LLM_TEMPERATURE")
            if raw_temp is not None and raw_temp.strip():
                try:
                    eff_temperature = float(raw_temp.strip())
                except ValueError as ex:
                    raise ValueError(f"Invalid AION_LLM_TEMPERATURE {raw_temp!r}; must be float") from ex
                if not (0.0 <= eff_temperature <= 2.0):
                    raise ValueError(f"AION_LLM_TEMPERATURE {eff_temperature} out of bounds [0.0, 2.0]")
            else:
                eff_temperature = 0.1

        effective_seed = 42 if seed is None else seed
        req = LLMRequest(
            model=model,
            prompt=prompt,
            schema=schema,
            temperature=eff_temperature,
            seed=effective_seed,
            timeout_sec=timeout,
        )
        res = self._caller.call(req)
        self._last_provider_name = f"{backend}_local" if backend in ("vllm", "ollama") else (backend or "local_llm")
        if not res.success:
            if res.text:
                return res.text
            raise RuntimeError(res.error or "LLM call failed")
        return res.parsed if res.parsed is not None else res.text


def _resolve_strictly_local_backend() -> str:
    """Resolve an on-premise local backend ('vllm' or 'ollama'), never 'api'."""
    explicit = (os.getenv("AION_LOCAL_BACKEND") or "").lower().strip()
    if explicit in ("vllm", "ollama"):
        return explicit
    env_backend = (os.getenv("AION_BACKEND") or "").lower().strip()
    if env_backend in ("vllm", "ollama"):
        return env_backend
    try:
        import requests as req
        host = (os.getenv("AION_LLM_HOST") or "http://localhost:8000").rstrip("/")
        if req.get(f"{host}/v1/models", timeout=0.3).status_code == 200:
            return "vllm"
    except Exception:
        pass
    return "ollama"


class SmartLLMCallerAdapter:
    """
    Intelligent caller adapter that shifts generation from vLLM-heavy to API-heavy.
    Prioritizes high-power external API reasoning (Groq, NVIDIA NIM, Google AI, OpenRouter)
    under PolicyGate protection, with seamless fallback to on-premise vLLM / Ollama.
    """

    def __init__(
        self,
        local_caller: Optional[Any] = None,
        api_caller: Optional[Any] = None,
    ) -> None:
        if local_caller is None:
            from core.generation.robust_llm_caller import RobustLLMCaller
            local_caller = RobustLLMCaller(backend=_resolve_strictly_local_backend())
        self._local_adapter = RobustLLMCallerAdapter(local_caller)
        self._api_caller = api_caller
        self._last_provider_name: Optional[str] = None

    @property
    def last_provider_name(self) -> Optional[str]:
        return self._last_provider_name

    def call(
        self,
        prompt: str,
        schema: Optional[dict] = None,
        image_path: Optional[str] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Any:
        backend = (os.getenv("AION_BACKEND") or "").lower().strip()
        provider = (os.getenv("AION_INFERENCE_PROVIDER") or "").lower().strip()
        allow_ext = os.getenv("AION_ALLOW_EXTERNAL_REASONING", "false").lower().strip() in ("1", "true", "yes", "on")

        # Determine if API-heavy generation should be attempted first
        has_api_keys = any(
            bool(os.getenv(k, "").strip())
            for k in ("GROQ_API_KEY", "NVIDIA_API_KEY", "GOOGLE_AI_API_KEY", "OPENROUTER_API_KEY")
        )
        should_try_api = (
            backend in ("api", "groq", "nim", "nvidia_nim", "cloud")
            or provider == "api"
            or (allow_ext and has_api_keys)
        )

        if should_try_api:
            caller = self._api_caller
            if caller is None:
                try:
                    caller = default_api_caller_factory(exclude_local=True)
                    self._api_caller = caller
                except Exception as ex:
                    print(f"[SMART-CALLER] Failed to create API caller: {ex}", flush=True)

            if caller is not None:
                try:
                    print("[SMART-CALLER] Dispatching generation request to API router (API-heavy mode)...", flush=True)
                    try:
                        res = caller.call(
                            prompt=prompt,
                            schema=schema,
                            temperature=temperature,
                            seed=seed,
                        )
                    except TypeError:
                        res = caller.call(prompt=prompt, schema=schema)
                    if res is not None:
                        provider_used = getattr(caller, "last_provider_name", None) or "api"
                        self._last_provider_name = provider_used
                        print(f"[SMART-CALLER] Successfully generated via {provider_used}", flush=True)
                        return res
                except Exception as ex:
                    print(f"[SMART-CALLER] API call failed: {ex}. Falling back to local engine.", flush=True)

        # Fallback to strictly local on-premise engine (vLLM / Ollama)
        res = self._local_adapter.call(
            prompt=prompt,
            schema=schema,
            image_path=image_path,
            seed=seed,
            temperature=temperature,
        )
        self._last_provider_name = self._local_adapter.last_provider_name or "local_llm"
        return res


def default_llm_caller_factory():
    """
    Construct the LLM caller adapter.
    Returns SmartLLMCallerAdapter which prioritizes cloud APIs (Groq, NVIDIA NIM)
    when configured and falls back to local vLLM.
    """
    return SmartLLMCallerAdapter()


def default_vlm_caller_factory():
    """
    Construct the VLM caller if AION_VLM_URL is set, or fall back to
    RouterVLMCaller when external reasoning + cloud vision keys are active.

    Returns None if neither explicit VLM URL nor authorized cloud vision
    providers are available.
    """
    from core.api import VLMCaller, RouterVLMCaller
    from core.api.circuit_breaker import get_groq_breaker
    from core.api.policy_gate import DataDisclosurePolicyGate

    vlm_url = os.getenv("AION_VLM_URL", "").strip()
    if vlm_url:
        vlm_model = os.getenv(
            "AION_VLM_MODEL",
            "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        ).strip()
        try:
            return VLMCaller(
                base_url=vlm_url,
                model=vlm_model,
                api_key=os.getenv("AION_VLM_API_KEY", "").strip() or None,
                timeout_seconds=float(os.getenv("AION_VLM_TIMEOUT", "60")),
                max_attempts=int(os.getenv("AION_VLM_MAX_ATTEMPTS", "3")),
                seed=int(os.getenv("AION_SEED", "42")),
            )
        except Exception as e:
            print(f"[DEP-FACTORY] VLM caller construction failed: {e}", flush=True)
            return None

    gate = DataDisclosurePolicyGate()
    if gate.allow_external_reasoning:
        vision_cloud_providers = [
            p for p in PROVIDERS
            if p.supports_vision
            and not gate.is_local_provider(p.name)
            and bool(os.getenv(p.api_key_env, "").strip())
        ]
        if vision_cloud_providers:
            try:
                router = APIRouter(
                    providers=vision_cloud_providers,
                    circuit_breaker=get_groq_breaker(),
                    policy_gate=gate,
                )
                return RouterVLMCaller(
                    router=router,
                    timeout_seconds=float(os.getenv("AION_VLM_TIMEOUT", "60")),
                    max_attempts=int(os.getenv("AION_VLM_MAX_ATTEMPTS", "3")),
                    seed=int(os.getenv("AION_SEED", "42")),
                )
            except Exception as e:
                print(f"[DEP-FACTORY] Routed cloud VLM construction failed: {e}", flush=True)

    return None


def default_api_caller_factory(exclude_local: bool = False):
    """
    Construct the API caller that wraps the router with a real HTTP client.
    Enforces DataDisclosurePolicyGate upstream.
    """
    from core.api.http_caller import HTTPAPICaller
    from core.api.circuit_breaker import get_groq_breaker
    from core.api.policy_gate import DataDisclosurePolicyGate

    gate = DataDisclosurePolicyGate()
    providers = (
        [p for p in PROVIDERS if not gate.is_local_provider(p.name)]
        if exclude_local
        else list(PROVIDERS)
    )
    if not providers:
        return None
    timeout = float(os.getenv("AION_API_TIMEOUT", os.getenv("AION_LLM_TIMEOUT", "60")))
    router = APIRouter(providers=providers, circuit_breaker=get_groq_breaker(), policy_gate=gate)
    return HTTPAPICaller(router=router, timeout_seconds=timeout)


def default_hybrid_provider_factory():
    """Construct the Strategy B HybridReasoningProvider."""
    from core.generation.hybrid_reasoning_provider import HybridReasoningProvider
    from core.api.policy_gate import DataDisclosurePolicyGate
    from core.numerical_engine import UniversalFormulaSolver, NumericalEngine

    gate = DataDisclosurePolicyGate()
    llm_caller = default_llm_caller_factory()
    return HybridReasoningProvider(
        llm_caller=llm_caller,
        policy_gate=gate,
        formula_solver=UniversalFormulaSolver(),
        numerical_engine=NumericalEngine(),
    )


def default_sympy_verifier_factory():
    """Wrap the existing numerical engine as a SymPy verifier."""
    try:
        from core.numerical_engine import NumericalVerifier
        return NumericalVerifier()
    except ImportError:
        return None
