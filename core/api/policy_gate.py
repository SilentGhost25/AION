"""
Data Disclosure Policy Gate for AION (ADR-004).

Enforces institutional confidentiality, data classification tiers, and
fail-closed routing boundaries upstream of network dispatch.

Data Tiers:
    - TIER_1_CONFIDENTIAL: Raw syllabus text, institutional question banks,
      official answer keys, student/faculty data, internal textbook excerpts.
      Permitted: Local Provider ONLY (vLLM / Ollama). Transmission to external
      endpoints is strictly prohibited.
    - TIER_2_ABSTRACT_ACADEMIC: Generalized problem scaffolding, abstract
      mathematical structures, open theoretical templates without institutional
      grounding or proprietary materials.
      Permitted: Cloud Provider Eligible ONLY if AION_ALLOW_EXTERNAL_REASONING=true.
    - TIER_3_PUBLIC_DOMAIN: Standard Bloom taxonomy definitions, JSON schemas,
      formatting rules, public language syntax.
      Permitted: Local or Cloud Eligible.

Fail-Closed Invariants:
    1. Upstream of all network dispatching.
    2. Zero Automatic Cloud Fallback: If local inference fails, never silently
       escalate to cloud models.
    3. Ambiguous or unclassified requests default to TIER_1_CONFIDENTIAL.
"""

from __future__ import annotations

import enum
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set

LOG = logging.getLogger("aion.policy_gate")


class DataTier(str, enum.Enum):
    TIER_1_CONFIDENTIAL = "TIER_1_CONFIDENTIAL"
    TIER_2_ABSTRACT_ACADEMIC = "TIER_2_ABSTRACT_ACADEMIC"
    TIER_3_PUBLIC_DOMAIN = "TIER_3_PUBLIC_DOMAIN"


class PolicyViolationError(PermissionError):
    """Raised when a dispatch violates the Data Disclosure Policy Gate."""


@dataclass(frozen=True)
class DisclosureDecision:
    allowed: bool
    tier: DataTier
    provider_name: str
    reason: str
    sanitized_payload: Optional[str] = None


class DataDisclosurePolicyGate:
    """
    Fail-closed policy gate enforcing data classification and dispatch boundaries.
    """

    LOCAL_PROVIDERS: Set[str] = frozenset(
        {"vllm_local", "ollama_local", "vllm", "ollama"}
    )

    # Patterns indicating institutional, course-specific, or confidential assets
    INSTITUTIONAL_PATTERNS = [
        re.compile(r"\b(?:VTU|Visvesvaraya|Belagavi|Autonomous|Affiliated)\b", re.IGNORECASE),
        re.compile(r"\b(?:Internal\s+Assessment|IAT[-_ ]?[1-3]|Model\s+Question\s+Paper|Semester\s+End\s+Exam|SEE)\b", re.IGNORECASE),
        re.compile(r"\b(?:USN|Roll\s*No|Student\s*ID)\b", re.IGNORECASE),
        re.compile(r"\b(?:Course\s*Code|Subject\s*Code)\s*:\s*[A-Z0-9_-]+", re.IGNORECASE),
        # VTU / Academic course code patterns like 21CS51, BCS303, 18EC71, MAT101
        re.compile(r"\b(?:1[5-9]|2[0-5])[A-Z]{2,4}[0-9]{2,4}[A-Z]?\b"),
        re.compile(
            r"\b(?!(?:SHA|AES|RSA|MD|CRC|RFC|ISO|IEEE|RS|HTTP|IPV|SQL|ECC|LDPC|UTF|ASCII|ICMP|TCP|UDP|GSM|LTE|GPRS|CDMA|TDMA|FDMA|OFDM|QPSK|QAM|BPSK)[0-9])[A-Z]{2,4}[0-9]{3,4}\b"
        ),
    ]

    CONFIDENTIAL_KEYWORD_PATTERNS = [
        re.compile(r"\b(?:question\s*bank|confidential|proprietary|internal\s*use\s*only|secret)\b", re.IGNORECASE),
        re.compile(r"\b(?:answer\s*key|master\s*solution|(?:master|official|confidential|exam|vtu)\s+marking\s*scheme|scheme\s*of\s*valuation)\b", re.IGNORECASE),
        re.compile(r"\b(?:solution\s*manual|instructor\s*guide)\b", re.IGNORECASE),
    ]

    SOURCE_MATERIAL_PATTERNS = [
        re.compile(r"\[(?:SOURCE\s*EXCERPT|EVIDENCE|KNOWLEDGE_UNIT|CHUNK|DOCUMENT_ARTIFACT)[^\]]*\]", re.IGNORECASE),
        re.compile(r"(?:Based\s+on\s+the\s+(?:provided\s+)?evidence|Refer\s+to\s+the\s+attached\s+notes)", re.IGNORECASE),
        re.compile(r"\b(?:evidence_summary|source_pdf|block_id|evidence_blocks)\b", re.IGNORECASE),
    ]

    # Explicit markers that denote an abstract or structured academic pipeline request
    ABSTRACT_SCAFFOLD_MARKERS = [
        re.compile(r"\[AION_ABSTRACT_SCAFFOLDING_REQUEST\]"),
        re.compile(r"\bABSTRACT\s+SCAFFOLDING\b", re.IGNORECASE),
        re.compile(r"\bGENERATE_ABSTRACT_PROBLEM_FRAMEWORK\b", re.IGNORECASE),
        re.compile(r"\[AION_EXAM_QUESTION_REQUEST\]"),
        re.compile(r"\[(?:SLOT|SUBPART)[_ ]CONTRACT\]", re.IGNORECASE),
        re.compile(r"Generate\s+ONE\s+(?:L[1-6])[- ]level\s+(?:sub[- ])?question", re.IGNORECASE),
        re.compile(r"\[QUESTIONS\s+TO\s+EVALUATE\]", re.IGNORECASE),
        re.compile(r"\[(?:SUBPART\s+)?REPAIR\s+(?:TASK|INSTRUCTIONS)\]", re.IGNORECASE),
    ]

    def __init__(
        self,
        allow_external_reasoning: Optional[bool] = None,
        local_providers: Optional[Set[str]] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        self._env = env if env is not None else os.environ
        if allow_external_reasoning is not None:
            self._allow_external = bool(allow_external_reasoning)
        else:
            val = self._env.get("AION_ALLOW_EXTERNAL_REASONING", "false").strip().lower()
            self._allow_external = val in ("1", "true", "yes", "on")

        self._local_providers = set(local_providers) if local_providers else set(self.LOCAL_PROVIDERS)

    @property
    def allow_external_reasoning(self) -> bool:
        return self._allow_external

    def classify(self, payload: Any) -> DataTier:
        """
        Classifies payload into DataTier.
        Fail-closed: defaults to TIER_1_CONFIDENTIAL on any ambiguity or empty input.
        """
        text = self._extract_text(payload)
        if not text or not text.strip():
            return DataTier.TIER_1_CONFIDENTIAL

        # 1. Check for Tier 1 Confidential keywords (actual answer keys, internal question banks, secrets)
        for pat in self.CONFIDENTIAL_KEYWORD_PATTERNS:
            if pat.search(text):
                return DataTier.TIER_1_CONFIDENTIAL

        # 2. Check for explicit abstract or question generation markers
        is_abstract = any(p.search(text) for p in self.ABSTRACT_SCAFFOLD_MARKERS)

        if not is_abstract:
            for pat in self.INSTITUTIONAL_PATTERNS:
                if pat.search(text):
                    return DataTier.TIER_1_CONFIDENTIAL

            for pat in self.SOURCE_MATERIAL_PATTERNS:
                if pat.search(text):
                    return DataTier.TIER_1_CONFIDENTIAL

            # High-volume text without abstract marker is presumed to be source excerpt
            if len(text) > 2500:
                return DataTier.TIER_1_CONFIDENTIAL

        # If abstract or question generation marker is present
        if is_abstract:
            return DataTier.TIER_2_ABSTRACT_ACADEMIC

        # 3. Check for Tier 3 Public Domain (generic schemas, grammar, bloom definitions)
        if (
            "bloom" in text.lower()
            and "json" in text.lower()
            and ("schema" in text.lower() or "taxonomy" in text.lower())
            and len(text) < 1500
        ):
            return DataTier.TIER_3_PUBLIC_DOMAIN

        # If it doesn't clearly match Tier 2 or Tier 3, fail closed to Tier 1
        return DataTier.TIER_1_CONFIDENTIAL

    def is_local_provider(self, provider_name: str) -> bool:
        norm = (provider_name or "").lower().strip()
        return norm in self._local_providers or any(loc in norm for loc in ("local", "vllm", "ollama"))

    def authorize(
        self,
        payload: Any,
        provider_name: str,
        attempted_providers: Optional[Sequence[str]] = None,
    ) -> DisclosureDecision:
        """
        Evaluates whether payload can be dispatched to provider_name.
        Guarantees:
          - Tier 1 NEVER dispatches to cloud.
          - Cloud dispatches require AION_ALLOW_EXTERNAL_REASONING=true.
          - No silent cloud fallback after local provider attempt.
        """
        tier = self.classify(payload)
        is_local = self.is_local_provider(provider_name)
        attempted = list(attempted_providers or [])

        # Invariant: No automatic cloud fallback after local attempt
        if not is_local:
            has_prior_local = any(self.is_local_provider(p) for p in attempted)
            if has_prior_local:
                reason = (
                    f"Policy gate blocked dispatch to '{provider_name}': "
                    "Automatic fallback from local provider to cloud is strictly prohibited (ADR-004)."
                )
                LOG.warning(f"[POLICY-GATE DENIED] {reason}")
                return DisclosureDecision(
                    allowed=False,
                    tier=tier,
                    provider_name=provider_name,
                    reason=reason,
                )

        # Local providers can always serve any tier
        if is_local:
            return DisclosureDecision(
                allowed=True,
                tier=tier,
                provider_name=provider_name,
                reason="Local provider approved for on-premise execution.",
            )

        # External / Cloud Provider Evaluation
        if not self._allow_external:
            reason = (
                f"Policy gate blocked dispatch to '{provider_name}': "
                "External reasoning is disabled (AION_ALLOW_EXTERNAL_REASONING=false). "
                "Institutional policy requires on-premise local inference."
            )
            LOG.warning(f"[POLICY-GATE DENIED] {reason}")
            return DisclosureDecision(
                allowed=False,
                tier=tier,
                provider_name=provider_name,
                reason=reason,
            )

        if tier == DataTier.TIER_1_CONFIDENTIAL:
            reason = (
                f"Policy gate blocked dispatch to '{provider_name}': "
                "Payload classified as TIER_1_CONFIDENTIAL. "
                "Confidential institutional data cannot be transmitted externally."
            )
            LOG.warning(f"[POLICY-GATE DENIED] {reason}")
            return DisclosureDecision(
                allowed=False,
                tier=tier,
                provider_name=provider_name,
                reason=reason,
            )

        # Tier 2 & Tier 3 with external reasoning enabled
        sanitized = self.sanitize_abstract_payload(self._extract_text(payload))
        return DisclosureDecision(
            allowed=True,
            tier=tier,
            provider_name=provider_name,
            reason=f"Approved for {tier.value} under external reasoning authorization.",
            sanitized_payload=sanitized,
        )

    def filter_eligible_providers(
        self,
        payload: Any,
        providers: Sequence[Any],
        attempted_providers: Optional[Sequence[str]] = None,
    ) -> List[Any]:
        """
        Filters candidate providers, returning only those authorized by policy.
        """
        eligible = []
        for p in providers:
            p_name = getattr(p, "name", str(p))
            decision = self.authorize(
                payload=payload,
                provider_name=p_name,
                attempted_providers=attempted_providers,
            )
            if decision.allowed:
                eligible.append(p)
        return eligible

    def sanitize_abstract_payload(self, text: str) -> str:
        """
        Redacts institutional identifiers, codes, and headers before any
        authorized abstract cloud dispatch (data minimization).
        """
        cleaned = text
        for pat in self.INSTITUTIONAL_PATTERNS:
            cleaned = pat.sub("[REDACTED_INSTITUTIONAL_ID]", cleaned)
        return cleaned

    def _extract_text(self, payload: Any) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            import json
            try:
                return json.dumps(payload)
            except Exception:
                return str(payload)
        if hasattr(payload, "prompt"):
            return str(payload.prompt)
        return str(payload)
