"""
Declarative provider definitions for the AION API layer.

A provider is a named OpenAI-compatible endpoint with:
  - rate limits (RPM, RPD)
  - capability lists (which models support vision vs. text)
  - a priority for tie-breaking
  - an env var name that holds the API key

The router never calls the network. It only selects a provider and
returns it; the caller is responsible for the actual HTTP request.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class APIProvider:
    name: str
    base_url: str
    api_key_env: str
    rpm_limit: int
    rpd_limit: Optional[int]            # None = no published daily limit
    text_models: List[str]
    vision_models: List[str] = field(default_factory=list)
    priority: int = 100                 # lower = preferred in tie-breaks

    @property
    def supports_vision(self) -> bool:
        return len(self.vision_models) > 0

    def best_text_model(self) -> str:
        import os
        if self.name == "groq":
            custom = os.getenv("AION_GROQ_MODEL", "").strip()
            if custom:
                return custom
            return "llama-3.3-70b-versatile"
        if self.name == "nvidia_nim":
            custom = (os.getenv("AION_NIM_MODEL") or os.getenv("NVIDIA_MODEL") or "").strip()
            if custom:
                return custom
            return self.text_models[0] if self.text_models else "nvidia/nemotron-3.5-super-vl-120b-a12b"
        if self.name == "vllm_local":
            custom = (os.getenv("AION_MODEL") or os.getenv("AION_VLLM_MODEL") or "").strip()
            if custom and custom != "AUTO":
                return custom
        return self.text_models[0] if self.text_models else ""

    def best_vision_model(self) -> str:
        return self.vision_models[0] if self.vision_models else ""


# -----------------------------------------------------------------------------
# Default registry — API-heavy prioritization for state-of-the-art generation
# Priority ordering (lower wins when both are eligible):
#   10  Groq            — ultra-fast 70B reasoning (llama-3.3-70b-versatile)
#   20  NVIDIA NIM      — high-capacity 70B text & vision (meta/llama-3.3-70b-instruct)
#   30  Google AI       — frontier reasoning (gemini-2.5-flash / gemini-2.5-pro)
#   40  OpenRouter      — multi-model fallback aggregator
#   50  vLLM (local)    — on-premise fallback engine
#   60  Ollama (local)  — offline safety net
# -----------------------------------------------------------------------------

PROVIDERS: List[APIProvider] = [
    APIProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        rpm_limit=30,
        rpd_limit=14_400,
        text_models=[
            "llama-3.3-70b-versatile",
            "llama-3.1-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
        vision_models=[
            "qwen/qwen3.8-27b",
        ],
        priority=10,
    ),
    APIProvider(
        name="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        rpm_limit=40,
        rpd_limit=None,
        text_models=[
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3.5-bolt-e4b",
        ],
        vision_models=[
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ],
        priority=20,
    ),
    APIProvider(
        name="google_ai",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GOOGLE_AI_API_KEY",
        rpm_limit=15,
        rpd_limit=500,
        text_models=[
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        ],
        vision_models=[
            "gemini-2.5-flash",
        ],
        priority=30,
    ),
    APIProvider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        rpm_limit=20,
        rpd_limit=50,
        text_models=[
            "meta-llama/llama-3.3-70b-instruct:free",
        ],
        vision_models=[],
        priority=40,
    ),
    APIProvider(
        name="vllm_local",
        base_url=f"{(lambda: __import__('os').getenv('AION_LLM_HOST', 'http://localhost:8000').rstrip('/'))()}/v1",
        api_key_env="VLLM_API_KEY",       # optional; vLLM tolerates empty/arbitrary token
        rpm_limit=10_000,
        rpd_limit=None,
        text_models=[
            (lambda: __import__('os').getenv("AION_MODEL", "Qwen/Qwen2.5-14B-Instruct-AWQ"))(),
            "Qwen/Qwen2.5-14B-Instruct-AWQ",
            "qwen2.5:14b",
        ],
        vision_models=[],
        priority=50,
    ),
    APIProvider(
        name="ollama_local",
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",       # may be empty; Ollama ignores it
        rpm_limit=10_000,                    # effectively unlimited
        rpd_limit=None,
        text_models=["qwen2.5:14b-instruct"],
        vision_models=["qwen2.5-vl:7b"],
        priority=60,
    ),
]
