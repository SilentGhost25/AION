"""Phase 10: VTU Normalizer Human Adjudication & Calibration Tool (READ-ONLY).

Preserves all original model assessments and provenance. Never invents human
labels, reviewer identities, or timestamps, and never scores PENDING rows.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_HUMAN_DECISIONS = (
    "ACCEPT",
    "QUESTION_DEFECT",
    "SOLUTION_DEFECT",
    "INSUFFICIENT_EVIDENCE",
    "PROVIDER_DISAGREEMENT",
)
VALID_BLOOM = ("L1", "L2", "L3", "L4", "L5", "L6")
VALID_DIFF = ("D1", "D2", "D3", "D4", "D5")


def _priority_for_row(row: Dict[str, Any]) -> tuple[int, str]:
    cohort = str(row.get("cohort") or "")
    iss = str(row.get("model_issues_and_reasoning") or "")
    ev = str(row.get("syllabus_evidence") or "")
    diff = str(row.get("predicted_difficulty") or "")

    if "Phase8" in cohort and "decision=NORMALIZATION_REQUIRED" in iss and "solution" not in iss.lower():
        return 1, "P1_QUESTION_DEFECT"
    if "BAD601" in str(row.get("paper")) and "module_5_Q10(b)" in str(row.get("subpart_id")) and "Phase8" in cohort:
        return 1, "P1_QUESTION_DEFECT"
    if "solution" in iss.lower() and "Phase8" in cohort:
        return 2, "P2_SOLUTION_DEFECT"
    if "Phase7" in cohort or "INSUFFICIENT_EVIDENCE" in ev:
        # Check if dual-provider disagreement exists
        pb = str(row.get("predicted_bloom") or "")
        pd = str(row.get("predicted_difficulty") or "")
        if "P8_nim:" in pb and "P8_groq:" in pb:
            nim_b = pb.split("P8_nim:")[1].split("|")[0].strip()
            groq_b = pb.split("P8_groq:")[1].strip()
            nim_d = pd.split("P8_nim:")[1].split("|")[0].strip()
            groq_d = pd.split("P8_groq:")[1].strip()
            if nim_b != groq_b or nim_d != groq_d:
                return 3, "P3_PROVIDER_DISAGREEMENT"
        return 4, "P4_INSUFFICIENT_EVIDENCE"
    if diff in ("D3", "D4"):
        return 5, "P5_ACCEPT_D3_D4_SAMPLE"
    return 6, "P6_ACCEPT_D1_D2_SAMPLE"


def build_prioritized_labels_csv(review_set_csv: Path, out_csv: Path) -> List[Dict[str, str]]:
    with review_set_csv.open("r", encoding="utf-8", newline="") as f:
        src_rows = list(csv.DictReader(f))

    enriched: List[Dict[str, str]] = []
    for idx, r in enumerate(src_rows, start=1):
        p_rank, p_tier = _priority_for_row(r)
        enriched.append({
            "row_id": f"HR-{idx:03d}",
            "priority_rank": str(p_rank),
            "priority_tier": p_tier,
            "cohort": r["cohort"],
            "paper": r["paper"],
            "subpart_id": r["subpart_id"],
            "marks": r["marks"],
            "question_text": r["question_text"],
            "contracted_bloom": r["contracted_bloom"],
            "predicted_bloom": r["predicted_bloom"],
            "predicted_difficulty": r["predicted_difficulty"],
            "syllabus_evidence": r["syllabus_evidence"],
            "solution_preview": r["solution_preview"],
            "provider_model": r["provider_model"],
            "model_issues_and_reasoning": r["model_issues_and_reasoning"],
            "HUMAN_BLOOM_LEVEL": "PENDING",
            "HUMAN_DIFFICULTY": "PENDING",
            "HUMAN_DECISION": "PENDING",
            "REVIEWER_RATIONALE": "PENDING",
            "REVIEWED_BY": "PENDING",
            "REVIEWED_AT": "PENDING",
        })

    enriched.sort(key=lambda x: (int(x["priority_rank"]), x["paper"], x["subpart_id"]))
    fieldnames = list(enriched[0].keys()) if enriched else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(enriched)
    return enriched


def compute_calibration(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute calibration metrics strictly from non-PENDING human-reviewed rows."""
    total = len(rows)
    reviewed = [
        r for r in rows
        if str(r.get("HUMAN_DECISION") or "PENDING").strip().upper() != "PENDING"
        and str(r.get("HUMAN_BLOOM_LEVEL") or "PENDING").strip().upper() != "PENDING"
        and str(r.get("HUMAN_DIFFICULTY") or "PENDING").strip().upper() != "PENDING"
    ]
    pending = total - len(reviewed)
    insufficient_ev = sum(1 for r in rows if "INSUFFICIENT_EVIDENCE" in str(r.get("priority_tier") or "") or "INSUFFICIENT_EVIDENCE" in str(r.get("syllabus_evidence") or ""))
    disagreements = sum(1 for r in rows if "PROVIDER_DISAGREEMENT" in str(r.get("priority_tier") or ""))

    if not reviewed:
        return {
            "status": "NEEDS_MORE_HUMAN_LABELS",
            "total_records": total,
            "human_reviewed_records": 0,
            "pending_records": pending,
            "model_only_records": total,
            "insufficient_evidence_records": insufficient_ev,
            "provider_disagreement_records": disagreements,
            "bloom_level_agreement": None,
            "difficulty_level_agreement": None,
            "false_positive_normalization_rate": None,
            "false_negative_normalization_rate": None,
            "agreement_by_provider": {},
            "agreement_by_course": {},
            "bloom_confusion_matrix": {},
            "difficulty_confusion_matrix": {},
            "note": "No human-reviewed labels supplied yet. PENDING rows are excluded from all accuracy/agreement metrics.",
        }

    bloom_match = 0
    diff_match = 0
    fp_norm = 0
    fn_norm = 0
    pred_pos = 0
    true_pos = 0
    by_provider: Dict[str, Dict[str, int]] = {}
    by_course: Dict[str, Dict[str, int]] = {}
    bloom_cm: Dict[str, Dict[str, int]] = {}
    diff_cm: Dict[str, Dict[str, int]] = {}

    for r in reviewed:
        hb = str(r["HUMAN_BLOOM_LEVEL"]).strip().upper()
        hd = str(r["HUMAN_DIFFICULTY"]).strip().upper()
        hdec = str(r["HUMAN_DECISION"]).strip().upper()
        pb = str(r["predicted_bloom"]).strip().upper()
        pd = str(r["predicted_difficulty"]).strip().upper()
        p_norm = "P1_QUESTION_DEFECT" in str(r.get("priority_tier") or "") or "NORMALIZATION_REQUIRED" in str(r.get("model_issues_and_reasoning") or "")
        h_norm = hdec == "QUESTION_DEFECT"

        b_ok = int(pb == hb)
        d_ok = int(pd == hd)
        bloom_match += b_ok
        diff_match += d_ok

        if p_norm:
            pred_pos += 1
            if not h_norm:
                fp_norm += 1
        if h_norm:
            true_pos += 1
            if not p_norm:
                fn_norm += 1

        bloom_cm.setdefault(hb, {})[pb] = bloom_cm.get(hb, {}).get(pb, 0) + 1
        diff_cm.setdefault(hd, {})[pd] = diff_cm.get(hd, {}).get(pd, 0) + 1

        prov = str(r.get("provider_model") or "unknown")
        ps = by_provider.setdefault(prov, {"total": 0, "bloom_match": 0, "diff_match": 0})
        ps["total"] += 1
        ps["bloom_match"] += b_ok
        ps["diff_match"] += d_ok

        course = str(r.get("paper") or "unknown")
        cs = by_course.setdefault(course, {"total": 0, "bloom_match": 0, "diff_match": 0})
        cs["total"] += 1
        cs["bloom_match"] += b_ok
        cs["diff_match"] += d_ok

    n = len(reviewed)
    return {
        "status": "CALIBRATION_COMPUTED" if n >= 20 else "NEEDS_MORE_HUMAN_LABELS",
        "total_records": total,
        "human_reviewed_records": n,
        "pending_records": pending,
        "model_only_records": pending,
        "insufficient_evidence_records": insufficient_ev,
        "provider_disagreement_records": disagreements,
        "bloom_level_agreement": round(bloom_match / n, 4),
        "difficulty_level_agreement": round(diff_match / n, 4),
        "false_positive_normalization_rate": round(fp_norm / max(1, pred_pos), 4) if pred_pos else 0.0,
        "false_negative_normalization_rate": round(fn_norm / max(1, true_pos), 4) if true_pos else 0.0,
        "agreement_by_provider": by_provider,
        "agreement_by_course": by_course,
        "bloom_confusion_matrix": bloom_cm,
        "difficulty_confusion_matrix": diff_cm,
    }


def interactive_review(labels_csv: Path, reviewer: str) -> None:
    """Interactive terminal workflow for human SMEs to adjudicate PENDING rows."""
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    updated = False
    for r in rows:
        if r["HUMAN_DECISION"] != "PENDING":
            continue
        print("\n" + "=" * 72)
        print(f"[{r['row_id']}] {r['priority_tier']} | {r['paper']} {r['subpart_id']} ({r['marks']}M)")
        print(f"Question:   {r['question_text']}")
        print(f"Contracted: {r['contracted_bloom']} | Model Bloom: {r['predicted_bloom']} | Diff: {r['predicted_difficulty']}")
        print(f"Evidence:   {r['syllabus_evidence']}")
        print(f"Solution:   {r['solution_preview']}")
        print(f"Model Note: {r['model_issues_and_reasoning']} ({r['provider_model']})")
        dec = input(f"HUMAN_DECISION {VALID_HUMAN_DECISIONS} or 'q' to quit: ").strip().upper()
        if dec == "Q":
            break
        if dec not in VALID_HUMAN_DECISIONS:
            print("Invalid decision; skipping.")
            continue
        hb = input(f"HUMAN_BLOOM_LEVEL {VALID_BLOOM}: ").strip().upper()
        hd = input(f"HUMAN_DIFFICULTY {VALID_DIFF}: ").strip().upper()
        rat = input("REVIEWER_RATIONALE: ").strip()
        r["HUMAN_DECISION"] = dec
        r["HUMAN_BLOOM_LEVEL"] = hb if hb in VALID_BLOOM else "PENDING"
        r["HUMAN_DIFFICULTY"] = hd if hd in VALID_DIFF else "PENDING"
        r["REVIEWER_RATIONALE"] = rat or "Reviewed"
        r["REVIEWED_BY"] = reviewer
        r["REVIEWED_AT"] = datetime.datetime.now().isoformat()
        updated = True

    if updated:
        with labels_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved updated labels to {labels_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 Human Adjudication & Calibration CLI")
    parser.add_argument("--review", action="store_true", help="Run interactive human review session")
    parser.add_argument("--reviewer", default="", help="Reviewer name/ID for interactive mode")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    review_set = root / "docs" / "VTU_NORMALIZER_HUMAN_REVIEW_SET.csv"
    labels_csv = root / "docs" / "VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv"
    cal_json = root / "docs" / "VTU_NORMALIZER_PHASE10_CALIBRATION.json"

    if not labels_csv.exists():
        build_prioritized_labels_csv(review_set, labels_csv)

    if args.review:
        if not args.reviewer.strip():
            raise SystemExit("--reviewer is required for --review mode")
        interactive_review(labels_csv, reviewer=args.reviewer.strip())

    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cal = compute_calibration(rows)
    cal_json.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"Calibration status: {cal['status']} (reviewed={cal['human_reviewed_records']}, pending={cal['pending_records']})")


if __name__ == "__main__":
    main()
