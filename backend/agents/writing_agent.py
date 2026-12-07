"""API-only WritingAgent: structured subpart generation & local gate enforcement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.diagnostics.run_diagnostics import record_candidate_attempt, telemetry_call_scope

from backend.bloom.validator import (
    check_vtu_question_hygiene,
    evaluate_cognitive_demand,
    get_canonical_verbs,
    is_exact_slot_compliant,
    validate_singular_directive,
)
from backend.export.math_norm import normalize_math_text
from backend.visuals.audit import text_references_figure, text_requires_visual_asset

from .dedup import is_semantic_duplicate

from .contracts import (
    AgentContext,
    AgentResult,
    GeneratedQuestion,
    QuestionPlan,
    SlotFailure,
    SubPart,
    SubPartPlan,
)

_SOURCE_TAG_RE = re.compile(
    r"\b(?:figure|fig\.?|table|chapter|section|unit|problem|example|exercise|equation|eq\.?|appendix)\s+\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_FORMULA_GIVEAWAY_RE = re.compile(
    r"\b(?:use|using|apply|applying|with)\s+the\s+(?:relation|formula|equation)\b[^.?!]*=",
    re.IGNORECASE,
)
_EXEMPLARS_PATH = Path(__file__).resolve().parent / "calibrated_exemplars.json"


def _load_calibrated_exemplar(bloom: str) -> str:
    if not _EXEMPLARS_PATH.exists():
        return ""
    try:
        data = json.loads(_EXEMPLARS_PATH.read_text(encoding="utf-8"))
        ex = (data.get(bloom.upper()) or [])
        if ex and isinstance(ex[0], dict) and ex[0].get("text"):
            return f"\n[CALIBRATED VTU EXEMPLAR ({bloom.upper()}) — MATCH THIS CONCISE 3-4 LINE RIGOR]\n- {ex[0]['text']}\n"
    except Exception:
        pass
    return ""


def _build_subpart_prompt(
    sp_plan: SubPartPlan,
    subject: str,
    validation_feedback: Optional[str] = None,
    avoid_texts: Optional[List[str]] = None,
) -> str:
    verbs = sorted(get_canonical_verbs(sp_plan.bloom))
    if sp_plan.bloom.upper() == "L3":
        # Prefer standalone single-verb L3 openers over "apply/use ... to <verb>" constructions
        preferred = ["calculate", "compute", "determine", "solve", "construct", "demonstrate", "implement"]
        verbs = preferred + [v for v in verbs if v not in preferred]
    verb_list = ", ".join(verbs)
    clean_caption = re.sub(
        r"^\s*fig(?:ure)?\.?\s*\d+(?:\.\d+)*\s*[:.\-]?\s*",
        "",
        sp_plan.figure_caption or "",
        flags=re.IGNORECASE,
    ).strip()
    vis_rule = (
        f"VISUAL REQUIRED: Explicitly start with 'With reference to the given diagram, ...' (do NOT write any Figure number). Diagram topic: {clean_caption or sp_plan.topic}."
        if sp_plan.visual_required
        else "TEXT-ONLY (NO DIAGRAM ATTACHED): Do NOT refer to 'the given figure/diagram/schematic'."
    )

    depth_hint = ""
    lvl = sp_plan.bloom.upper()
    if lvl == "L1":
        depth_hint = (
            f"Frame a concise {sp_plan.marks}-mark university recall question asking to state/define the core concept, "
            "key parameters, and operational significance (2-4 lines, 30-55 words; NEVER write 'Your answer must...' checklists)."
        )
    elif lvl == "L2":
        depth_hint = (
            f"Frame a concise {sp_plan.marks}-mark conceptual explanation asking to explain the core mechanism "
            "and its practical significance (2-4 lines, 35-60 words; avoid long multi-part sub-clauses)."
        )
    elif lvl == "L3":
        depth_hint = (
            "Pose a concise, realistic engineering/algorithmic problem, trace, or calculation using concrete domain parameters "
            "(if the topic is conceptual, apply the underlying formal method/algorithm to a concrete scenario — "
            "NEVER ask trivial date subtraction or calendar arithmetic like years between two dates). "
            "Provide ONLY the scenario, physical parameters, and constants; NEVER give away the solution formula or equation "
            "(e.g., never write 'Use the relation Δv = ...' or 'using V_a = sqrt(μ/r)'). "
            "When numerical parameters or datasets are not explicitly given in the syllabus evidence, "
            "place the approved L3 action verb FIRST and embed the hypothetical/supplied scenario inside the sentence "
            "(e.g., 'Calculate the eccentricity of a hypothetical elliptical orbit using the supplied values: ...' or "
            "'Determine the agent action sequence for a two-room vacuum environment with the given percepts: ...'). "
            "NEVER start the question with 'Consider', 'Given', 'Suppose', 'Assume', or 'A/An/The', and never present invented values as source-derived facts."
        )
    elif lvl == "L4":
        depth_hint = (
            "Analyze the structural relationship between factors, cause-and-effect, or compare/contrast mechanisms "
            "STRICTLY grounded in [SYLLABUS / REFERENCE EVIDENCE] (include explicit framing like 'relationship between', "
            "'effect of X on Y', or 'compare X and Y' ONLY when both X and Y appear in the evidence; "
            "NEVER invent unmentioned strategies/orbits/methods just to force a comparison, and NEVER use L5 words like 'recommend'/'justify')."
        )
    elif lvl == "L5":
        depth_hint = (
            "Evaluate suitability, effectiveness, or merits/limitations against EXPLICIT evaluation criteria, "
            "operational requirements, or trade-off constraints (MUST explicitly state criteria/requirements/trade-offs; "
            "use ONE singular verb; do NOT combine 'evaluate' with 'justify')."
        )
    elif lvl == "L6":
        depth_hint = "Design a custom system, model, or architecture explicitly stating constraints and technical requirements (include phrases like 'satisfying ... constraints' or 'meeting ... requirements')."

    evidence = "\n".join(f"- {e}" for e in (sp_plan.evidence_texts or ())[:3])
    avoid_block = ""
    if avoid_texts:
        listed = "\n".join(f"- {t[:180]}" for t in avoid_texts[-6:])
        avoid_block = f"\n[DISTINCTNESS — DO NOT REPEAT OR PARAPHRASE THESE EXISTING QUESTIONS]\n{listed}\n"
    fb_block = f"\n[CORRECTION REQUIRED FROM PREVIOUS ATTEMPT]\n{validation_feedback}\n" if validation_feedback else ""
    ex_block = _load_calibrated_exemplar(sp_plan.bloom)

    return (
        f"You are an expert university examiner for '{subject}'.\n"
        f"Generate ONE {sp_plan.bloom}-level exam sub-question ({sp_plan.label}) worth {sp_plan.marks} marks for {sp_plan.co}.\n"
        f"Topic: {sp_plan.topic}\n"
        f"\n[CRITICAL RULES]\n"
        f"1. Start with ONE approved {sp_plan.bloom} verb: {verb_list}.\n"
        f"2. SINGULAR DIRECTIVE ONLY: One action on one topic. Never combine two directives (e.g. never write 'define X and explain Y' or 'apply X to determine Y').\n"
        f"3. {vis_rule}\n"
        f"4. NO textbook citations like 'Figure 3.1', 'Table 2.1', 'Problem 2.15', 'Example 3.2', 'Chapter 4', or 'Section 2'.\n"
        f"5. {depth_hint}\n"
        f"6. marking_scheme integer marks MUST sum to EXACTLY {sp_plan.marks}.\n"
        f"7. Write mathematical symbols cleanly (use Unicode like μ, ×, Δ or clean LaTeX; never emit raw escape codes like \\\\u2032).\n"
        f"8. CONCISE UNIVERSITY EXAM RIGOR (2–4 LINES): Frame a crisp, self-contained 2-to-4-line VTU {sp_plan.marks}-mark exam question (30–60 words) with only essential technical context and NO over-elaboration or 'Your answer must...' checklists (never > 75 words).\n"
        f"{ex_block}"
        f"\n[SYLLABUS / REFERENCE EVIDENCE]\n{evidence}\n"
        f"{avoid_block}"
        f"{fb_block}"
        f"\nReturn ONLY valid JSON with keys:\n"
        f'{{"text": "...", "solution": "...", "marking_scheme": [{{"criterion": "...", "marks": {sp_plan.marks}}}]}}'
    )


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


def _normalize_scheme(raw_scheme: Any, expected_marks: int) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(raw_scheme, list) or not raw_scheme:
        return None
    norm: List[Dict[str, Any]] = []
    total = 0
    for item in raw_scheme:
        if not isinstance(item, dict):
            return None
        crit = str(item.get("criterion") or item.get("step") or "").strip()
        try:
            m = int(item.get("marks", 0))
        except (ValueError, TypeError):
            return None
        if not crit or m <= 0:
            return None
        norm.append({"criterion": crit, "marks": m})
        total += m
    if total != expected_marks:
        return None
    return norm


class WritingAgent:
    name = "writing"

    def __init__(self, api_client: Any, max_attempts: int = 3, seed: int = 42, initial_temperature: float = 0.0) -> None:
        self._client = api_client
        self._max_attempts = max_attempts
        self._seed = seed
        self._initial_temperature = initial_temperature

    def _generate_subpart(
        self,
        sp_plan: SubPartPlan,
        subject: str,
        sibling_texts: Optional[List[str]] = None,
        paper_texts: Optional[List[str]] = None,
    ) -> Tuple[Optional[SubPart], Optional[str], Optional[str]]:
        avoid_texts = list(sibling_texts or []) + list(paper_texts or [])
        last_code = "SUBPART_GENERATION_FAILED"
        last_err = ""
        for attempt in range(1, self._max_attempts + 1):
            prompt = _build_subpart_prompt(
                sp_plan,
                subject=subject,
                validation_feedback=last_err if attempt > 1 else None,
                avoid_texts=avoid_texts,
            )
            temp = self._initial_temperature if attempt == 1 else max(0.2, self._initial_temperature)
            with telemetry_call_scope(agent=self.name, question_label=sp_plan.label, attempt_index=attempt) as logical_call_id:
                try:
                    raw = self._client.call(
                        prompt=prompt,
                        schema={"type": "object"},
                        image_path=sp_plan.image_path if sp_plan.visual_required else None,
                        seed=self._seed + attempt - 1,
                        temperature=temp,
                    )
                except TimeoutError as exc:
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=sp_plan.label,
                        attempt_index=attempt,
                        status="error",
                        rejection_reason="CALLER_TIMEOUT",
                        error=str(exc),
                        logical_call_id=logical_call_id,
                    )
                    return None, "CALLER_TIMEOUT", str(exc)
                except Exception as exc:
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=sp_plan.label,
                        attempt_index=attempt,
                        status="error",
                        rejection_reason="CALLER_ERROR",
                        error=str(exc),
                        logical_call_id=logical_call_id,
                    )
                    return None, "CALLER_ERROR", str(exc)

                cand_sha = hashlib.sha256(str(raw).encode("utf-8", errors="ignore")).hexdigest()[:16]
                raw_preview = str(raw)[:240]

                def _reject(
                    code: str,
                    detail: str,
                    *,
                    preview: Optional[str] = None,
                    dup_detected: bool = False,
                    dup_prefix: Optional[str] = None,
                ) -> None:
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=sp_plan.label,
                        attempt_index=attempt,
                        status="rejected",
                        rejection_reason=code,
                        error=detail,
                        candidate_sha256=cand_sha,
                        duplicate_detected=dup_detected,
                        matched_duplicate_prefix=dup_prefix,
                        candidate_preview=preview if preview is not None else raw_preview,
                        logical_call_id=logical_call_id,
                    )

                parsed = _parse_json_obj(raw)
                if not parsed:
                    last_code = "JSON_PARSE_FAILURE"
                    last_err = "Response was not valid JSON object."
                    _reject(last_code, last_err)
                    continue

                q_text = normalize_math_text(str(parsed.get("text") or parsed.get("question_text") or "").strip())
                if q_text and q_text[0].islower():
                    q_text = q_text[0].upper() + q_text[1:]
                sol = normalize_math_text(str(parsed.get("solution") or "").strip())
                scheme = _normalize_scheme(parsed.get("marking_scheme"), sp_plan.marks)
                if not q_text or not sol or scheme is None:
                    last_code = "SCHEMA_VALIDATION_FAILURE"
                    last_err = f"Missing text/solution or marking_scheme did not sum to {sp_plan.marks}."
                    _reject(last_code, last_err)
                    continue

                if _SOURCE_TAG_RE.search(q_text):
                    last_code = "SOURCE_TAG_LEAK"
                    last_err = "Question must not cite textbook figure/table/chapter/section numbers."
                    _reject(last_code, last_err)
                    continue

                if _FORMULA_GIVEAWAY_RE.search(q_text):
                    last_code = "FORMULA_GIVEAWAY"
                    last_err = "Do not state the solution formula/relation inside the question; provide only the parameters and constants."
                    _reject(last_code, last_err)
                    continue

                word_cnt = len(q_text.split())
                if word_cnt > 110:
                    last_code = "TOO_LENGTHY"
                    last_err = f"Question is too lengthy ({word_cnt} words). Keep it concise (3-4 lines, 40-85 words) with only essential details."
                    _reject(last_code, last_err)
                    continue

                ok_hyg, hyg_code, hyg_msg = check_vtu_question_hygiene(q_text, sp_plan.marks)
                if not ok_hyg:
                    last_code = hyg_code or "HYGIENE_VIOLATION"
                    last_err = hyg_msg or "VTU question hygiene rule violated."
                    _reject(last_code, last_err)
                    continue

                ok_bloom, bloom_msg = is_exact_slot_compliant(q_text, sp_plan.bloom)
                if not ok_bloom:
                    last_code = "BLOOM_VALIDATION_FAILURE"
                    last_err = (
                        f"{bloom_msg}. Put an approved {sp_plan.bloom} action verb FIRST "
                        "(never start with scenario preambles like 'Consider...', 'Given...', 'Suppose...', or 'A/An...'; "
                        "e.g. 'Calculate ... for a hypothetical ...' or 'Determine ... using the supplied ...')."
                    )
                    _reject(last_code, last_err)
                    continue

                ok_dir, dir_msg = validate_singular_directive(q_text)
                if not ok_dir:
                    last_code = "MULTIPLE_DIRECTIVES"
                    last_err = (
                        f"{dir_msg or 'Multiple directives detected'}. "
                        "Use ONE single action verb only (never combine 'apply ... to determine' or 'verb1 and verb2'; "
                        "instead start directly with 'Calculate ...' or 'Determine ... using ...')."
                    )
                    _reject(last_code, last_err)
                    continue

                demand_outcome, demand_msg = evaluate_cognitive_demand(q_text, sp_plan.bloom)
                if demand_outcome != "PASS":
                    last_code = "COGNITIVE_DEMAND_MISMATCH"
                    last_err = demand_msg or f"Cognitive demand failed for {sp_plan.bloom}."
                    _reject(last_code, last_err)
                    continue

                if sp_plan.visual_required and not text_references_figure(q_text):
                    last_code = "VISUAL_REFERENCE_MISSING"
                    last_err = f"Visual subpart ({sp_plan.label}) must reference the provided diagram."
                    _reject(last_code, last_err)
                    continue
                if not sp_plan.visual_required and text_requires_visual_asset(q_text):
                    last_code = "UNPLANNED_VISUAL_REFERENCE"
                    last_err = f"Non-visual subpart ({sp_plan.label}) must not depend on an absent figure."
                    _reject(last_code, last_err)
                    continue

                is_dup, matched = is_semantic_duplicate(q_text, sibling_texts or [], threshold=0.58)
                if not is_dup and paper_texts:
                    is_dup, matched = is_semantic_duplicate(q_text, paper_texts, threshold=0.73)
                if is_dup:
                    last_code = "DUPLICATE_QUESTION"
                    last_err = (
                        f"Too similar to existing question: {(matched or '')[:120]!r}. "
                        f"Ask a genuinely distinct aspect or task on '{sp_plan.topic}'."
                    )
                    _reject(
                        last_code,
                        last_err,
                        preview=q_text,
                        dup_detected=True,
                        dup_prefix=(matched or "")[:120],
                    )
                    continue

                sp = SubPart(
                    label=sp_plan.label,
                    marks=sp_plan.marks,
                    text=q_text,
                    topic=sp_plan.topic,
                    solution=sol,
                    marking_scheme=scheme,
                    bloom=sp_plan.bloom,
                    co=sp_plan.co,
                    figure_id=sp_plan.figure_id,
                    image_path=sp_plan.image_path,
                    figure_caption=sp_plan.figure_caption,
                    image_sha256=sp_plan.image_sha256,
                )
                valid, err = sp.validate()
                if not valid:
                    last_code = "SCHEMA_VALIDATION_FAILURE"
                    last_err = err or "SubPart validation failed"
                    _reject(last_code, last_err)
                    continue
                record_candidate_attempt(
                    agent=self.name,
                    question_label=sp_plan.label,
                    attempt_index=attempt,
                    status="accepted",
                    candidate_sha256=cand_sha,
                    candidate_preview=q_text,
                    logical_call_id=logical_call_id,
                )
                return sp, None, None

        return None, last_code, f"Subpart ({sp_plan.label}) failed after {self._max_attempts} attempts: {last_err}"

    def run(self, context: AgentContext) -> AgentResult:
        start = time.monotonic()
        subject = str(context.request.get("subject") or "Engineering Subject")
        questions: List[GeneratedQuestion] = []
        failures: List[SlotFailure] = []
        paper_texts: List[str] = []

        for plan in context.plans:
            if getattr(plan, "planning_insufficient", False):
                failures.append(
                    SlotFailure(
                        plan.slot_id,
                        "INSUFFICIENT_L3_EVIDENCE",
                        plan.planning_failure_detail or f"Slot {plan.slot_id} lacks sufficient L3 evidence.",
                    )
                )
                continue

            subparts: List[SubPart] = []
            slot_failed_code: Optional[str] = None
            slot_failed_detail: Optional[str] = None

            for sp_plan in plan.sub_part_plans:
                sp, err_code, err_detail = self._generate_subpart(
                    sp_plan,
                    subject=subject,
                    sibling_texts=[sp.text for sp in subparts],
                    paper_texts=paper_texts,
                )
                if sp is None and err_code in ("DUPLICATE_QUESTION", "COGNITIVE_DEMAND_MISMATCH"):
                    # Try at most one alternative topic/evidence from the same module (preserving marks/bloom/co/visual)
                    used_t = {sp_plan.topic.lower(), *(s.topic.lower() for s in subparts)}
                    for alt_p in context.plans:
                        if alt_p.module_idx != plan.module_idx:
                            continue
                        alt_sp = next(
                            (
                                cand for cand in alt_p.sub_part_plans
                                if cand.topic.lower() not in used_t and not cand.visual_required and not sp_plan.visual_required
                            ),
                            None,
                        )
                        if alt_sp is not None:
                            swapped_plan = SubPartPlan(
                                label=sp_plan.label,
                                marks=sp_plan.marks,
                                bloom=sp_plan.bloom,
                                co=sp_plan.co,
                                topic=alt_sp.topic,
                                evidence_texts=alt_sp.evidence_texts,
                                evidence_block_ids=alt_sp.evidence_block_ids,
                                evidence_pages=alt_sp.evidence_pages,
                                visual_required=sp_plan.visual_required,
                                figure_id=sp_plan.figure_id,
                                image_path=sp_plan.image_path,
                                figure_caption=sp_plan.figure_caption,
                                image_sha256=sp_plan.image_sha256,
                            )
                            sp, err_code, err_detail = self._generate_subpart(
                                swapped_plan,
                                subject=subject,
                                sibling_texts=[sp.text for sp in subparts],
                                paper_texts=paper_texts,
                            )
                            break
                if sp is None:
                    slot_failed_code = err_code or "SUBPART_GENERATION_FAILED"
                    slot_failed_detail = err_detail or "Subpart failed"
                    break
                subparts.append(sp)

            if slot_failed_code is not None:
                failures.append(SlotFailure(plan.slot_id, slot_failed_code, slot_failed_detail or ""))
                continue

            paper_texts.extend(sp.text for sp in subparts)

            vis_sps = [sp for sp in subparts if sp.image_path]
            gq = GeneratedQuestion(
                slot_id=plan.slot_id,
                module_idx=plan.module_idx,
                module_id=plan.module_id,
                global_q_idx=plan.global_q_idx,
                marks=plan.total_marks,
                bloom=plan.bloom,
                co=plan.co,
                topic=plan.topic,
                sub_questions=subparts,
                references_image=bool(vis_sps),
                image_path=vis_sps[0].image_path if vis_sps else None,
                figure_id=vis_sps[0].figure_id if vis_sps else None,
                figure_caption=vis_sps[0].figure_caption if vis_sps else None,
                image_sha256=vis_sps[0].image_sha256 if vis_sps else None,
            )
            questions.append(gq)

        elapsed = round(time.monotonic() - start, 3)
        return AgentResult(
            success=True,
            payload=(questions, failures),
            telemetry={"questions_generated": len(questions), "failures": len(failures), "elapsed_seconds": elapsed},
        )
