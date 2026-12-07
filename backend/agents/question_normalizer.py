"""
VTU Question Difficulty Normalizer & Semantic Bloom Contract Enforcement.

Evaluates generated questions across seven VTU dimensions (D1-D5 scale) and
verifies semantic Bloom alignment (L1-L6) without silently downgrading cognitive
demand, marks, module, CO, topic, syllabus grounding, or visual contracts.

Default pipeline mode is shadow / assessment-only (`enable_rewrite=False`).
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from backend.bloom.validator import (
    BLOOM_VERB_LEVEL_MAP,
    check_vtu_question_hygiene,
    evaluate_cognitive_demand,
    is_exact_slot_compliant,
    validate_singular_directive,
)
from backend.export.math_norm import normalize_math_text
from backend.visuals.audit import text_references_figure, text_requires_visual_asset

from .contracts import AgentContext, AgentResult, GeneratedQuestion, QuestionPlan, SubPart, SubPartPlan

_BLOOM_RANK: Dict[str, int] = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5, "L6": 6}
_VALID_DIFFICULTIES = ("D1", "D2", "D3", "D4", "D5")

# Soft nominal examination pace: 90m/50M = 1.8 min/mark (IAT), 180m/100M = 1.8 min/mark (SEE)
NOMINAL_MIN_PER_MARK = 1.8

_EXCESSIVE_THEORY_RE = re.compile(
    r"\b(?:regret\s+bound|convergence\s+guarantees?|non-convex\s+stochastic|measure-theoretic|"
    r"asymptotic\s+minimax|pac-bayes|rademacher\s+complexity|hamilton-jacobi|lyapunov\s+proof)\b",
    re.IGNORECASE,
)
_SOLUTION_ISSUE_RE = re.compile(
    r"\b(?:model\s+solution|solution\s+(?:provided|appears|is\s+truncated|incomplete|missing|unrelated)|"
    r"truncated\s+solution|incomplete\s+solution)\b",
    re.IGNORECASE,
)
_MISSING_EVIDENCE_ISSUE_RE = re.compile(
    r"\b(?:no\s+(?:prescribed\s+)?syllabus\s+evidence|missing\s+evidence|insufficient\s+evidence)\b",
    re.IGNORECASE,
)


@dataclass
class SubPartAssessment:
    label: str
    marks: int
    contracted_bloom: str
    verified_bloom: str
    original_difficulty: str
    normalized_difficulty: str
    confidence: float
    dimensions: Dict[str, str]
    syllabus_evidence_examined: List[str]
    issues: List[str]
    excessive_requirement: Optional[str] = None
    excessive_reason: Optional[str] = None
    normalization_required: bool = False
    decision: str = "ACCEPT_UNCHANGED"  # ACCEPT_UNCHANGED | NORMALIZATION_REQUIRED | NORMALIZED | REJECTED | SOLUTION_DEFECT | INSUFFICIENT_EVIDENCE | PROVIDER_DISAGREEMENT
    defect_classification: str = "NONE"  # NONE | QUESTION_DEFECT | SOLUTION_DEFECT | INSUFFICIENT_EVIDENCE | PROVIDER_DISAGREEMENT
    assessment_completeness: str = "ASSESSMENT_COMPLETE"  # ASSESSMENT_COMPLETE | INSUFFICIENT_EVIDENCE | PROVIDER_DISAGREEMENT | ASSESSMENT_FAILURE
    original_text: str = ""
    revised_text: Optional[str] = None


@dataclass
class QuestionNormalizationRecord:
    question_id: str
    original_difficulty: str
    normalized_difficulty: str
    contracted_bloom: str
    verified_bloom: str
    normalization_required: bool
    status: str  # ACCEPT_UNCHANGED | NORMALIZATION_REQUIRED | NORMALIZED | REJECTED | SOLUTION_DEFECT | INSUFFICIENT_EVIDENCE | PROVIDER_DISAGREEMENT
    confidence: float
    defect_classification: str = "NONE"
    assessment_completeness: str = "ASSESSMENT_COMPLETE"
    issues: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    preserved_contract: Dict[str, bool] = field(default_factory=dict)
    subpart_assessments: List[SubPartAssessment] = field(default_factory=list)
    original_question: Optional[Dict[str, Any]] = None
    revised_question: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "original_difficulty": self.original_difficulty,
            "normalized_difficulty": self.normalized_difficulty,
            "contracted_bloom": self.contracted_bloom,
            "verified_bloom": self.verified_bloom,
            "normalization_required": self.normalization_required,
            "status": self.status,
            "defect_classification": self.defect_classification,
            "assessment_completeness": self.assessment_completeness,
            "confidence": self.confidence,
            "issues": list(self.issues),
            "changes": list(self.changes),
            "preserved_contract": dict(self.preserved_contract),
            "subpart_assessments": [
                {
                    "label": sa.label,
                    "marks": sa.marks,
                    "contracted_bloom": sa.contracted_bloom,
                    "verified_bloom": sa.verified_bloom,
                    "original_difficulty": sa.original_difficulty,
                    "normalized_difficulty": sa.normalized_difficulty,
                    "confidence": sa.confidence,
                    "dimensions": dict(sa.dimensions),
                    "syllabus_evidence_examined": list(sa.syllabus_evidence_examined),
                    "issues": list(sa.issues),
                    "excessive_requirement": sa.excessive_requirement,
                    "excessive_reason": sa.excessive_reason,
                    "normalization_required": sa.normalization_required,
                    "decision": sa.decision,
                    "defect_classification": sa.defect_classification,
                    "assessment_completeness": sa.assessment_completeness,
                }
                for sa in self.subpart_assessments
            ],
        }


@dataclass
class NormalizationReport:
    mode: str  # "shadow" | "active"
    records: List[QuestionNormalizationRecord] = field(default_factory=list)
    normalized_questions: List[GeneratedQuestion] = field(default_factory=list)
    slot_accounting: Dict[str, str] = field(default_factory=dict)  # slot_id -> ASSESSED | GENERATION_FAILED | NOT_GENERATED | INSUFFICIENT_EVIDENCE | ASSESSMENT_FAILED
    llm_calls: int = 0
    elapsed_seconds: float = 0.0

    def to_telemetry(self) -> Dict[str, Any]:
        by_status: Dict[str, int] = {}
        by_diff: Dict[str, int] = {}
        by_acct: Dict[str, int] = {}
        for r in self.records:
            by_status[r.status] = by_status.get(r.status, 0) + 1
            by_diff[r.original_difficulty] = by_diff.get(r.original_difficulty, 0) + 1
        for st in self.slot_accounting.values():
            by_acct[st] = by_acct.get(st, 0) + 1
        return {
            "mode": self.mode,
            "planned": len(self.slot_accounting) if self.slot_accounting else len(self.records),
            "assessed": len(self.records),
            "by_status": by_status,
            "by_original_difficulty": by_diff,
            "by_accounting_status": by_acct,
            "slot_accounting": dict(self.slot_accounting),
            "llm_calls": self.llm_calls,
            "elapsed_seconds": self.elapsed_seconds,
        }


def _parse_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    txt = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", txt, re.DOTALL | re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
    return None


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}


def _estimate_subpart_deterministic(
    sp: SubPart,
    sp_plan: Optional[SubPartPlan],
) -> Tuple[bool, SubPartAssessment]:
    """
    Deterministic pre-screen across the 7 VTU dimensions.
    Returns (needs_semantic_llm_review, preliminary_assessment).
    """
    evidence = list(sp_plan.evidence_texts) if sp_plan and sp_plan.evidence_texts else []
    ev_snippets = [e[:180] for e in evidence[:3]]
    issues: List[str] = []

    # 1. Bloom lexical + cognitive demand check
    ok_b, msg_b = is_exact_slot_compliant(sp.text, sp.bloom)
    dem, msg_dem = evaluate_cognitive_demand(sp.text, sp.bloom)
    ok_h, hyg_code, hyg_msg = check_vtu_question_hygiene(sp.text, sp.marks)
    ok_d, msg_d = validate_singular_directive(sp.text)

    bloom_align = "ALIGNED" if (ok_b and dem == "PASS") else "DRIFT"
    if not ok_b:
        issues.append(f"BLOOM_LEXICAL:{msg_b}")
    if dem != "PASS":
        issues.append(f"COGNITIVE_DEMAND:{msg_dem}")
    if not ok_h:
        issues.append(f"HYGIENE:{hyg_code}:{hyg_msg}")
    if not ok_d:
        issues.append(f"DIRECTIVE:{msg_d}")

    # 2. Multi-stage workload cues (not word count alone!)
    roman_stages = len(re.findall(r"\(\s*(?:i|ii|iii|iv|v|vi)\s*\)", sp.text.lower()))
    clause_count = len([c for c in re.split(r"[;]", sp.text) if c.strip()])
    has_excessive_theory = bool(_EXCESSIVE_THEORY_RE.search(sp.text))

    # 3. Syllabus grounding signal
    q_toks = _tokens(sp.text)
    ev_toks = _tokens(" ".join(evidence) + " " + (sp.topic or ""))
    overlap_ratio = len(q_toks & ev_toks) / float(max(1, len(q_toks))) if q_toks and ev_toks else 0.0
    if not evidence:
        syll_rel = "UNVERIFIED"
    elif overlap_ratio >= 0.15:
        syll_rel = "GROUNDED"
    else:
        syll_rel = "PARTIAL_EXTRAPOLATION"

    # 4. Soft pacing signal (1.8 min/mark nominal)
    est_minutes = sp.marks * NOMINAL_MIN_PER_MARK
    over_packed = (sp.marks <= 4 and roman_stages >= 4) or (sp.marks <= 6 and roman_stages >= 5)

    # Preliminary difficulty & whether LLM semantic review is needed
    needs_llm = False
    excessive_req = None
    excessive_reason = None
    diff = "D2"
    if sp.bloom in ("L4", "L5", "L6"):
        diff = "D3"
    elif sp.bloom == "L1":
        diff = "D1"

    if has_excessive_theory:
        diff = "D5"
        excessive_req = "Graduate-level theoretical guarantee or proof requested"
        excessive_reason = f"Exceeds undergraduate VTU {sp.marks}-mark scope ({sp.bloom}); ungrounded advanced theory."
        issues.append(f"EXCESSIVE_THEORY:{excessive_req}")
        needs_llm = True
    elif over_packed:
        diff = "D4" if sp.marks >= 6 else "D5"
        excessive_req = f"{roman_stages} nested sub-stages in a {sp.marks}-mark subpart"
        excessive_reason = (
            f"Packs {roman_stages} sequential stages into {sp.marks} marks "
            f"(~{est_minutes:.1f} min nominal budget)."
        )
        issues.append(f"WORKLOAD_EXCESS:{excessive_req}")
        needs_llm = True
    elif not ok_b or dem != "PASS" or clause_count >= 3 or syll_rel != "GROUNDED":
        needs_llm = True

    req_norm = (diff == "D5") or (diff == "D4" and sp.marks <= 6 and over_packed)
    dims = {
        "bloom_alignment": bloom_align,
        "cognitive_complexity": "HIGH" if (roman_stages >= 4 or has_excessive_theory) else ("MODERATE" if sp.bloom in ("L3", "L4", "L5", "L6") else "LOW"),
        "technical_depth": "GRADUATE_EXCESSIVE" if has_excessive_theory else "UNDERGRAD_CORE",
        "syllabus_relevance": syll_rel,
        "expected_solving_time": f"~{est_minutes:.1f} min nominal ({'OVER_BUDGET' if over_packed or has_excessive_theory else 'PROPORTIONATE'})",
        "question_clarity": "CLEAR" if ok_h else "CLARITY_ISSUE",
        "marks_proportionality": "OVER_WEIGHTED" if (over_packed or has_excessive_theory) else "PROPORTIONATE",
    }

    assessment = SubPartAssessment(
        label=sp.label,
        marks=sp.marks,
        contracted_bloom=sp.bloom,
        verified_bloom=sp.bloom if ok_b else "UNKNOWN",
        original_difficulty=diff,
        normalized_difficulty=diff,
        confidence=0.85 if not needs_llm else 0.65,
        dimensions=dims,
        syllabus_evidence_examined=ev_snippets,
        issues=issues,
        excessive_requirement=excessive_req,
        excessive_reason=excessive_reason,
        normalization_required=req_norm,
        decision="NORMALIZATION_REQUIRED" if req_norm else ("INSUFFICIENT_EVIDENCE" if not evidence else "ACCEPT_UNCHANGED"),
        defect_classification="QUESTION_DEFECT" if req_norm else ("INSUFFICIENT_EVIDENCE" if not evidence else "NONE"),
        assessment_completeness="ASSESSMENT_COMPLETE" if (evidence or req_norm) else "INSUFFICIENT_EVIDENCE",
        original_text=sp.text,
    )
    return needs_llm, assessment


def _verify_preservation(
    orig: SubPart,
    cand: SubPart,
    sp_plan: Optional[SubPartPlan],
) -> Tuple[bool, Dict[str, bool], List[str]]:
    """Strict contract-preservation and Bloom non-downgrade verification."""
    reasons: List[str] = []
    checks = {
        "marks": cand.marks == orig.marks,
        "bloom": cand.bloom == orig.bloom,
        "co": cand.co == orig.co,
        "topic": cand.topic == orig.topic,
        "visual_requirement": (
            bool(cand.image_path) == bool(orig.image_path)
            and cand.figure_id == orig.figure_id
            and (not orig.image_path or text_references_figure(cand.text))
            and (bool(orig.image_path) or not text_requires_visual_asset(cand.text))
        ),
        "module": True,
    }
    for k, ok in checks.items():
        if not ok:
            reasons.append(f"CONTRACT_MISMATCH:{k}")

    ok_b, msg_b = is_exact_slot_compliant(cand.text, orig.bloom)
    if not ok_b:
        checks["bloom"] = False
        reasons.append(f"BLOOM_NOT_PRESERVED:{msg_b}")

    ok_d, msg_d = validate_singular_directive(cand.text)
    if not ok_d:
        reasons.append(f"DIRECTIVE_VIOLATION:{msg_d}")

    dem, msg_dem = evaluate_cognitive_demand(cand.text, orig.bloom)
    if dem != "PASS":
        checks["bloom"] = False
        reasons.append(f"COGNITIVE_DEMAND_FAILED:{msg_dem}")

    ok_h, hyg_code, hyg_msg = check_vtu_question_hygiene(cand.text, orig.marks)
    if not ok_h:
        reasons.append(f"HYGIENE_FAILED:{hyg_code}:{hyg_msg}")

    sp_valid, sp_err = cand.validate()
    if not sp_valid:
        reasons.append(f"SCHEMA_INVALID:{sp_err}")

    return len(reasons) == 0, checks, reasons


class QuestionNormalizer:
    """
    Contract-preserving VTU Question Difficulty Normalizer & Semantic Bloom Verifier.
    Default mode is assessment-only (`enable_rewrite=False`).
    """

    name = "question_normalizer"

    def __init__(
        self,
        api_client: Any = None,
        enable_rewrite: Optional[bool] = None,
        always_semantic_assess: bool = False,
        max_attempts: int = 2,
    ) -> None:
        self._client = api_client
        if enable_rewrite is None:
            enable_rewrite = os.getenv("AION_NORMALIZER_REWRITE", "false").strip().lower() in ("1", "true", "yes")
        self._enable_rewrite = bool(enable_rewrite)
        self._always_semantic_assess = bool(always_semantic_assess)
        self._max_attempts = max(1, int(max_attempts))

    def _semantic_assess_subpart(
        self,
        sp: SubPart,
        sp_plan: Optional[SubPartPlan],
        prelim: SubPartAssessment,
        subject: str,
    ) -> Tuple[SubPartAssessment, int]:
        if self._client is None:
            return prelim, 0

        evidence = list(sp_plan.evidence_texts) if sp_plan and sp_plan.evidence_texts else []
        prompt = (
            f"You are a VTU undergraduate exam calibration auditor for '{subject}'.\n"
            f"Assess this {sp.marks}-mark subpart (nominal VTU pace ~{sp.marks * NOMINAL_MIN_PER_MARK:.1f} min, soft signal only).\n"
            f"Contracted Bloom: {sp.bloom} | Topic: {sp.topic}\n"
            f"Question: {sp.text}\n"
            f"Model Solution: {(sp.solution or '')[:400]}\n"
            f"Prescribed Syllabus Evidence:\n" + ("\n".join(f"- {e[:300]}" for e in evidence[:3]) or "- None provided") + "\n\n"
            "Evaluate semantically (NOT by command verb or length alone):\n"
            "1. verified_bloom: What cognitive level (L1..L6) does the ACTUAL task require?\n"
            "2. difficulty: D1 (Fundamental), D2 (Standard), D3 (Moderately challenging), D4 (Highly challenging - valid for L5/L6 or high marks), or D5 (Excessive/out-of-syllabus/disproportionate).\n"
            "3. syllabus_relevance: GROUNDED | PARTIAL_EXTRAPOLATION | OUT_OF_SYLLABUS.\n"
            "4. normalization_required: true ONLY if D5, Bloom mismatch, or clearly excessive for marks (do NOT flag valid D4 L5/L6).\n"
            "Return ONLY valid JSON:\n"
            '{"verified_bloom": "L1..L6", "difficulty": "D1..D5", "confidence": 0.0, '
            '"syllabus_relevance": "GROUNDED|PARTIAL_EXTRAPOLATION|OUT_OF_SYLLABUS", '
            '"cognitive_complexity": "LOW|MODERATE|HIGH", "technical_depth": "UNDERGRAD_CORE|UNDERGRAD_ADVANCED|GRADUATE_EXCESSIVE", '
            '"marks_proportionality": "PROPORTIONATE|UNDER_WEIGHTED|OVER_WEIGHTED", '
            '"normalization_required": false, "excessive_requirement": null, "excessive_reason": null, "issues": []}'
        )
        try:
            raw = self._client.call(prompt=prompt, schema={"type": "object"}, temperature=0.0)
        except Exception as exc:
            prelim.issues.append(f"SEMANTIC_ASSESS_ERROR:{exc}")
            prelim.assessment_completeness = "ASSESSMENT_FAILURE"
            prelim.defect_classification = "INSUFFICIENT_EVIDENCE"
            prelim.normalization_required = False
            prelim.decision = "INSUFFICIENT_EVIDENCE"
            return prelim, 1

        parsed = _parse_json_obj(raw)
        if not parsed:
            prelim.issues.append("SEMANTIC_ASSESS_PARSE_FAILURE")
            prelim.assessment_completeness = "ASSESSMENT_FAILURE"
            prelim.defect_classification = "INSUFFICIENT_EVIDENCE"
            prelim.normalization_required = False
            prelim.decision = "INSUFFICIENT_EVIDENCE"
            return prelim, 1

        v_bloom = str(parsed.get("verified_bloom") or prelim.verified_bloom).strip().upper()
        if v_bloom not in _BLOOM_RANK:
            v_bloom = prelim.verified_bloom
        diff = str(parsed.get("difficulty") or prelim.original_difficulty).strip().upper()
        if diff not in _VALID_DIFFICULTIES:
            diff = prelim.original_difficulty

        prelim.verified_bloom = v_bloom
        prelim.original_difficulty = diff
        prelim.normalized_difficulty = diff
        try:
            prelim.confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.8))))
        except (TypeError, ValueError):
            prelim.confidence = 0.75

        for dim_key, json_key in [
            ("syllabus_relevance", "syllabus_relevance"),
            ("cognitive_complexity", "cognitive_complexity"),
            ("technical_depth", "technical_depth"),
            ("marks_proportionality", "marks_proportionality"),
        ]:
            if parsed.get(json_key):
                prelim.dimensions[dim_key] = str(parsed[json_key])

        bloom_mismatch = v_bloom != sp.bloom
        prelim.dimensions["bloom_alignment"] = "ALIGNED" if not bloom_mismatch else f"MISMATCH({v_bloom}!=contracted:{sp.bloom})"

        if parsed.get("excessive_requirement"):
            prelim.excessive_requirement = str(parsed["excessive_requirement"])
        if parsed.get("excessive_reason"):
            prelim.excessive_reason = str(parsed["excessive_reason"])
        for iss in parsed.get("issues") or []:
            s = str(iss).strip()
            if s and s not in prelim.issues:
                prelim.issues.append(s)

        req_norm = bool(parsed.get("normalization_required", False)) or diff == "D5" or bloom_mismatch
        # D4 alone is NOT automatically a defect for L5/L6 or >=8M
        if diff == "D4" and not bloom_mismatch and (sp.bloom in ("L5", "L6") or sp.marks >= 8):
            if not parsed.get("normalization_required", False):
                req_norm = False

        if diff == "D5" and not prelim.excessive_reason:
            prelim.excessive_reason = f"Classified D5 for {sp.marks}M {sp.bloom} against syllabus evidence."

        llm_issues = [str(i).strip() for i in (parsed.get("issues") or []) if str(i).strip()]
        has_sol_issue = any(_SOLUTION_ISSUE_RE.search(i) for i in llm_issues)
        has_det_q_defect = any(
            i.startswith(("EXCESSIVE_THEORY:", "WORKLOAD_EXCESS:", "HYGIENE:", "DIRECTIVE:"))
            for i in prelim.issues
        )
        missing_sol = not (sp.solution or "").strip()

        if not evidence and diff != "D5" and not has_det_q_defect:
            prelim.assessment_completeness = "INSUFFICIENT_EVIDENCE"
            prelim.defect_classification = "INSUFFICIENT_EVIDENCE"
            prelim.normalization_required = False
            prelim.decision = "INSUFFICIENT_EVIDENCE"
        elif (has_sol_issue or missing_sol) and diff != "D5" and not has_det_q_defect and (
            not bloom_mismatch or all(_SOLUTION_ISSUE_RE.search(i) or _MISSING_EVIDENCE_ISSUE_RE.search(i) for i in llm_issues)
        ):
            prelim.assessment_completeness = "INSUFFICIENT_EVIDENCE" if missing_sol else "ASSESSMENT_COMPLETE"
            prelim.defect_classification = "SOLUTION_DEFECT"
            prelim.normalization_required = False
            prelim.decision = "SOLUTION_DEFECT"
        elif req_norm:
            prelim.assessment_completeness = "ASSESSMENT_COMPLETE"
            prelim.defect_classification = "QUESTION_DEFECT"
            prelim.normalization_required = True
            prelim.decision = "NORMALIZATION_REQUIRED"
        else:
            prelim.assessment_completeness = "ASSESSMENT_COMPLETE"
            prelim.defect_classification = "NONE"
            prelim.normalization_required = False
            prelim.decision = "ACCEPT_UNCHANGED"
        return prelim, 1

    def _rewrite_subpart(
        self,
        orig: SubPart,
        sp_plan: Optional[SubPartPlan],
        assessment: SubPartAssessment,
        subject: str,
    ) -> Tuple[Optional[SubPart], List[str], int]:
        if self._client is None:
            return None, ["NO_API_CLIENT"], 0

        verbs = ", ".join(sorted(BLOOM_VERB_LEVEL_MAP.get(orig.bloom, frozenset())))
        evidence = list(sp_plan.evidence_texts) if sp_plan and sp_plan.evidence_texts else []
        vis_rule = (
            "MUST start with 'With reference to the given diagram, ...' and keep diagram dependency."
            if orig.image_path
            else "NO diagram attached; do NOT refer to 'the given figure/diagram'."
        )
        calls = 0
        last_reasons: List[str] = []

        for attempt in range(1, self._max_attempts + 1):
            fb = f"\nPrevious normalization rejected: {'; '.join(last_reasons)}" if last_reasons else ""
            prompt = (
                f"Normalize this VTU exam subpart for '{subject}' without changing the assessment contract.\n"
                f"Marks: {orig.marks} | Contracted Bloom: {orig.bloom} (approved verbs: {verbs}) | Topic: {orig.topic}\n"
                f"Issues to fix: {'; '.join(assessment.issues or [assessment.excessive_reason or 'Excessive difficulty'])}\n"
                f"Original Question: {orig.text}\n"
                f"Syllabus Evidence:\n" + ("\n".join(f"- {e[:300]}" for e in evidence[:3]) or "- Keep strictly within topic scope") + "\n\n"
                "STRICT PRESERVATION RULES:\n"
                f"1. PRESERVE Bloom {orig.bloom} (NEVER downgrade e.g. L4->L2, L3->L1, L5->L2, L6->L3).\n"
                f"2. Start with ONE approved {orig.bloom} verb, singular directive only.\n"
                f"3. {vis_rule}\n"
                f"4. Simplify excessive sub-stages/out-of-syllabus assumptions to VTU undergraduate scope for {orig.marks} marks.\n"
                f"5. marking_scheme integer marks MUST sum to {orig.marks}.{fb}\n"
                'Return ONLY JSON: {"text": "...", "solution": "...", "marking_scheme": [{"criterion": "...", "marks": '
                + str(orig.marks) + '}], "verified_bloom": "' + orig.bloom + '", "normalized_difficulty": "D2|D3"}'
            )
            calls += 1
            try:
                raw = self._client.call(prompt=prompt, schema={"type": "object"}, temperature=0.1 * attempt)
            except Exception as exc:
                last_reasons = [f"REWRITE_CALL_ERROR:{exc}"]
                continue

            parsed = _parse_json_obj(raw)
            if not parsed:
                last_reasons = ["REWRITE_JSON_PARSE_FAILURE"]
                continue

            v_bloom = str(parsed.get("verified_bloom") or orig.bloom).strip().upper()
            if v_bloom in _BLOOM_RANK and _BLOOM_RANK[v_bloom] < _BLOOM_RANK.get(orig.bloom, 2):
                last_reasons = [f"BLOOM_DOWNGRADE_FORBIDDEN:{orig.bloom}->{v_bloom}"]
                continue

            new_text = normalize_math_text(str(parsed.get("text") or "").strip())
            new_sol = normalize_math_text(str(parsed.get("solution") or orig.solution).strip())
            scheme = parsed.get("marking_scheme") or orig.marking_scheme
            if not isinstance(scheme, list):
                last_reasons = ["INVALID_MARKING_SCHEME"]
                continue

            cand = SubPart(
                label=orig.label,
                marks=orig.marks,
                text=new_text,
                topic=orig.topic,
                solution=new_sol,
                marking_scheme=list(scheme),
                bloom=orig.bloom,
                co=orig.co,
                figure_id=orig.figure_id,
                image_path=orig.image_path,
                figure_caption=orig.figure_caption,
                image_sha256=orig.image_sha256,
            )
            ok, _, reasons = _verify_preservation(orig, cand, sp_plan)
            if not ok:
                last_reasons = reasons
                continue

            nd = str(parsed.get("normalized_difficulty") or "D3").strip().upper()
            assessment.normalized_difficulty = nd if nd in _VALID_DIFFICULTIES else "D3"
            assessment.verified_bloom = orig.bloom
            return cand, [], calls

        return None, last_reasons or ["NORMALIZATION_REJECTED"], calls

    def assess_question(
        self,
        question: GeneratedQuestion,
        plan: Optional[QuestionPlan],
        subject: str,
        rewrite: Optional[bool] = None,
    ) -> Tuple[GeneratedQuestion, QuestionNormalizationRecord, int]:
        do_rewrite = self._enable_rewrite if rewrite is None else bool(rewrite)
        orig_snapshot = question.to_dict()
        sp_plans_by_lbl = {sp.label: sp for sp in (plan.sub_part_plans if plan else [])}

        sub_assessments: List[SubPartAssessment] = []
        new_subparts: List[SubPart] = []
        all_issues: List[str] = []
        changes: List[str] = []
        total_calls = 0
        any_rejected = False
        any_norm_req = False
        any_normalized = False
        preserved_all = {"marks": True, "bloom": True, "module": True, "co": True, "topic": True, "visual_requirement": True}

        for orig_sp in question.sub_questions:
            sp_plan = sp_plans_by_lbl.get(orig_sp.label)
            needs_llm, prelim = _estimate_subpart_deterministic(orig_sp, sp_plan)
            if (needs_llm or self._always_semantic_assess) and self._client is not None:
                prelim, c_used = self._semantic_assess_subpart(orig_sp, sp_plan, prelim, subject=subject)
                total_calls += c_used

            if prelim.normalization_required:
                any_norm_req = True
                if do_rewrite:
                    cand_sp, rej_reasons, rw_calls = self._rewrite_subpart(orig_sp, sp_plan, prelim, subject=subject)
                    total_calls += rw_calls
                    if cand_sp is not None:
                        prelim.decision = "NORMALIZED"
                        prelim.revised_text = cand_sp.text
                        any_normalized = True
                        changes.append(f"({orig_sp.label}) normalized {prelim.original_difficulty}->{prelim.normalized_difficulty}")
                        new_subparts.append(cand_sp)
                    else:
                        any_rejected = True
                        prelim.decision = "REJECTED"
                        prelim.issues.extend(rej_reasons)
                        new_subparts.append(copy.deepcopy(orig_sp))
                else:
                    new_subparts.append(copy.deepcopy(orig_sp))
            else:
                new_subparts.append(copy.deepcopy(orig_sp))

            all_issues.extend(prelim.issues)
            sub_assessments.append(prelim)

        if any_rejected:
            status = "REJECTED"
            q_defect = "QUESTION_DEFECT"
        elif any_normalized:
            status = "NORMALIZED"
            q_defect = "QUESTION_DEFECT"
        elif any_norm_req:
            status = "NORMALIZATION_REQUIRED"
            q_defect = "QUESTION_DEFECT"
        elif any(sa.defect_classification == "PROVIDER_DISAGREEMENT" for sa in sub_assessments):
            status = "PROVIDER_DISAGREEMENT"
            q_defect = "PROVIDER_DISAGREEMENT"
        elif any(sa.defect_classification == "SOLUTION_DEFECT" for sa in sub_assessments):
            status = "SOLUTION_DEFECT"
            q_defect = "SOLUTION_DEFECT"
        elif any(sa.defect_classification == "INSUFFICIENT_EVIDENCE" for sa in sub_assessments):
            status = "INSUFFICIENT_EVIDENCE"
            q_defect = "INSUFFICIENT_EVIDENCE"
        else:
            status = "ACCEPT_UNCHANGED"
            q_defect = "NONE"

        if any(sa.assessment_completeness == "ASSESSMENT_FAILURE" for sa in sub_assessments):
            q_comp = "ASSESSMENT_FAILURE"
        elif any(sa.assessment_completeness == "PROVIDER_DISAGREEMENT" for sa in sub_assessments):
            q_comp = "PROVIDER_DISAGREEMENT"
        elif any(sa.assessment_completeness == "INSUFFICIENT_EVIDENCE" for sa in sub_assessments):
            q_comp = "INSUFFICIENT_EVIDENCE"
        else:
            q_comp = "ASSESSMENT_COMPLETE"

        worst_orig = max(sub_assessments, key=lambda s: _VALID_DIFFICULTIES.index(s.original_difficulty)).original_difficulty if sub_assessments else "D2"
        worst_norm = max(sub_assessments, key=lambda s: _VALID_DIFFICULTIES.index(s.normalized_difficulty)).normalized_difficulty if sub_assessments else worst_orig
        verified_b = sub_assessments[0].verified_bloom if sub_assessments else question.bloom
        avg_conf = round(sum(s.confidence for s in sub_assessments) / float(max(1, len(sub_assessments))), 2)

        updated_q = copy.deepcopy(question)
        if do_rewrite and any_normalized and not any_rejected:
            updated_q.sub_questions = new_subparts
        elif do_rewrite and any_rejected:
            # Failed normalization preserves original question untouched
            updated_q = copy.deepcopy(question)
            updated_q.is_unresolved = True
            updated_q.failure_code = "NORMALIZATION_REJECTED"
            updated_q.failure_detail = "; ".join(all_issues[:3])

        record = QuestionNormalizationRecord(
            question_id=question.slot_id,
            original_difficulty=worst_orig,
            normalized_difficulty=worst_norm,
            contracted_bloom=question.bloom,
            verified_bloom=verified_b,
            normalization_required=any_norm_req,
            status=status,
            confidence=avg_conf,
            defect_classification=q_defect,
            assessment_completeness=q_comp,
            issues=list(dict.fromkeys(all_issues)),
            changes=changes,
            preserved_contract=preserved_all,
            subpart_assessments=sub_assessments,
            original_question=orig_snapshot,
            revised_question=updated_q.to_dict() if any_normalized else None,
        )
        return updated_q, record, total_calls

    def run(self, context: AgentContext) -> AgentResult:
        start = time.monotonic()
        subject = str(context.request.get("subject") or "Engineering Subject")
        plans_by_slot = {p.slot_id: p for p in context.plans}

        records: List[QuestionNormalizationRecord] = []
        out_questions: List[GeneratedQuestion] = []
        slot_accounting: Dict[str, str] = {}
        total_calls = 0

        failed_slots = {f.slot_id for f in (getattr(context, "writing_failures", None) or [])}
        recs_by_slot: Dict[str, QuestionNormalizationRecord] = {}

        for q in context.questions:
            upd_q, rec, calls = self.assess_question(q, plans_by_slot.get(q.slot_id), subject=subject)
            total_calls += calls
            records.append(rec)
            recs_by_slot[q.slot_id] = rec
            out_questions.append(upd_q if self._enable_rewrite else q)

        for p in context.plans:
            if p.slot_id in recs_by_slot:
                rec = recs_by_slot[p.slot_id]
                if rec.assessment_completeness == "ASSESSMENT_FAILURE":
                    slot_accounting[p.slot_id] = "ASSESSMENT_FAILED"
                elif rec.assessment_completeness == "INSUFFICIENT_EVIDENCE":
                    slot_accounting[p.slot_id] = "INSUFFICIENT_EVIDENCE"
                else:
                    slot_accounting[p.slot_id] = "ASSESSED"
            elif p.slot_id in failed_slots:
                slot_accounting[p.slot_id] = "GENERATION_FAILED"
            else:
                slot_accounting[p.slot_id] = "NOT_GENERATED"

        if self._enable_rewrite:
            context.questions = out_questions

        report = NormalizationReport(
            mode="active" if self._enable_rewrite else "shadow",
            records=records,
            normalized_questions=out_questions,
            slot_accounting=slot_accounting,
            llm_calls=total_calls,
            elapsed_seconds=round(time.monotonic() - start, 3),
        )
        return AgentResult(
            success=True,
            payload=report,
            telemetry=report.to_telemetry(),
        )
