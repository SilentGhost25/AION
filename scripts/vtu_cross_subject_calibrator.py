"""Cross-Subject VTU Contract Calibration & Exemplar Builder.

Runs the full VTU paper-generation pipeline across multiple VTU subjects and
departments, audits every generated subpart against all typed/Bloom/visual/length
contracts, and writes calibrated few-shot exemplars to
`backend/agents/calibrated_exemplars.json` plus `docs/VTU_CALIBRATION_REPORT.md`.

Note: Hosted API LLM weights cannot be gradient-trained locally; this script
calibrates API-key models via cross-subject contract verification and verified
exemplar conditioning.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app import app
from backend.bloom.validator import (
    evaluate_cognitive_demand,
    is_exact_slot_compliant,
    validate_singular_directive,
)

VARIED_SPLITS = [
    [6, 4], [6, 4],
    [5, 5], [5, 5],
    [7, 3], [7, 3],
    [4, 6], [4, 6],
    [10],   [10],
]

SUBJECTS = [
    {
        "course_code": "BEC714A",
        "department": "ECE",
        "subject": "Satellite Communication",
        "pdf": ROOT / "workspace" / "uploads" / "fdae9891-214" / "original.pdf",
    },
    {
        "course_code": "BAD602",
        "department": "AI&ML",
        "subject": "Training Supervised Deep Learning Networks",
        "pdf": Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\93b59a7f-2ad.pdf"),
    },
    {
        "course_code": "BAD601",
        "department": "AI&ML",
        "subject": "Deep Learning and Reinforcement Learning",
        "pdf": ROOT / "workspace" / "uploads" / "f1593134-455" / "original.pdf",
    },
    {
        "course_code": "BAD402",
        "department": "CSE",
        "subject": "Artificial Intelligence",
        "pdf": ROOT / "workspace" / "uploads" / "f7b048af-851" / "original.pdf",
    },
    {
        "course_code": "BCS303",
        "department": "CSE",
        "subject": "Operating Systems",
        "pdf": Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\1a9324eb-aa0.pdf"),
    },
]

_SOURCE_TAG_RE = re.compile(
    r"\b(?:figure|fig\.?|table|chapter|section|unit|problem|example|exercise|equation|eq\.?|appendix)\s+\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_FORMULA_GIVEAWAY_RE = re.compile(
    r"\b(?:use|using|apply|applying|with)\s+the\s+(?:relation|formula|equation)\b[^.?!]*=",
    re.IGNORECASE,
)


def _score_subpart(sq: Dict[str, Any]) -> Dict[str, Any]:
    text = str(sq.get("text") or "").strip()
    bloom = str(sq.get("bloom") or "L2").upper()
    marks = int(sq.get("marks") or 0)
    wc = len(text.split())
    ok_bloom, _ = is_exact_slot_compliant(text, bloom)
    ok_dir, _ = validate_singular_directive(text)
    demand, _ = evaluate_cognitive_demand(text, bloom)
    no_leak = not bool(_SOURCE_TAG_RE.search(text))
    no_giveaway = not bool(_FORMULA_GIVEAWAY_RE.search(text))
    ms_ok = sum(int(m.get("marks", 0)) for m in (sq.get("marking_scheme") or [])) == marks
    concise_rigor = 35 <= wc <= 95
    passed = all([ok_bloom, ok_dir, demand == "PASS", no_leak, no_giveaway, ms_ok, concise_rigor])
    return {
        "wc": wc,
        "concise_rigor": concise_rigor,
        "ok_bloom": ok_bloom,
        "ok_dir": ok_dir,
        "demand": demand,
        "no_leak": no_leak,
        "no_giveaway": no_giveaway,
        "ms_ok": ms_ok,
        "passed": passed,
    }


def main() -> None:
    client = app.test_client()
    exemplars: Dict[str, List[Dict[str, Any]]] = {f"L{i}": [] for i in range(1, 7)}
    summary_rows: List[str] = []

    for s in SUBJECTS:
        if not s["pdf"].exists():
            print(f"[SKIP] Missing PDF for {s['course_code']}: {s['pdf']}")
            continue
        t0 = time.monotonic()
        with s["pdf"].open("rb") as f:
            up = client.post("/api/upload", data={"file": (f, f"{s['course_code']}.pdf")}, content_type="multipart/form-data")
        assert up.status_code in (200, 201), up.get_data(as_text=True)
        file_path = up.get_json()["path"]

        gen = client.post(
            "/api/generate",
            json={
                "file_path": file_path,
                "subject": s["subject"],
                "course_code": s["course_code"],
                "department": s["department"],
                "exam_type": "IAT1",
                "scheme_id": "VTU_2022_NEP",
                "marks_split": VARIED_SPLITS,
            },
        )
        wall = round(time.monotonic() - t0, 2)
        assert gen.status_code == 200, gen.get_data(as_text=True)
        data = gen.get_json()
        pid = data["paper_id"]
        qa = data.get("qa_report") or {}
        run_trace = json.loads((ROOT / "workspace" / "runs" / f"{pid}.json").read_text(encoding="utf-8"))

        sub_total = 0
        sub_passed = 0
        for q in run_trace.get("questions", []):
            for sq in q.get("sub_questions", []):
                sub_total += 1
                sc = _score_subpart(sq)
                if sc["passed"]:
                    sub_passed += 1
                    lvl = str(sq.get("bloom") or "L2").upper()
                    if lvl in exemplars and not sq.get("figure_id") and len(exemplars[lvl]) < 3:
                        exemplars[lvl].append({
                            "course": s["course_code"],
                            "subject": s["subject"],
                            "marks": sq.get("marks"),
                            "word_count": sc["wc"],
                            "text": sq.get("text"),
                        })

        summary_rows.append(
            f"| `{s['course_code']}` | {s['subject']} | `{pid}` | `{qa.get('status')}` | "
            f"`{qa.get('validated_slots')}/{qa.get('planned_slots')}` | `{sub_passed}/{sub_total}` | `{wall}s` |"
        )
        print(
            f"{s['course_code']}: paper_id={pid} status={qa.get('status')} "
            f"slots={qa.get('validated_slots')}/{qa.get('planned_slots')} "
            f"contract_subparts={sub_passed}/{sub_total} wall={wall}s"
        )

    ex_path = ROOT / "backend" / "agents" / "calibrated_exemplars.json"
    ex_path.write_text(json.dumps(exemplars, indent=2, ensure_ascii=False), encoding="utf-8")

    report_lines = [
        "# VTU Cross-Subject Contract Calibration Report",
        "",
        "## Cross-Subject Results",
        "",
        "| Course | Subject | Paper ID | QA Status | Validated Slots | Contract-Compliant Subparts (35–95w, Bloom, No Leak/Giveaway) | Wall |",
        "|---|---|---|---|---|---|---|",
        *summary_rows,
        "",
        f"Calibrated exemplars saved to `{ex_path}`.",
    ]
    rep_path = ROOT / "docs" / "VTU_CALIBRATION_REPORT.md"
    rep_path.write_text("\n".join(report_lines), encoding="utf-8")
    print("Saved exemplars to", ex_path)
    print("Saved report to", rep_path)


if __name__ == "__main__":
    main()
