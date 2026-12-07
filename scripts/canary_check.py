"""Lightweight server health & canary check for AION_API_SIDE_APP.

Usage:
  python scripts/canary_check.py --url http://127.0.0.1:8100
  python scripts/canary_check.py --url http://127.0.0.1:8100 --live --file-path workspace/uploads/00306fd8-119/original.pdf
"""

from __future__ import annotations

import argparse
import sys
import requests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--live", action="store_true", help="Run a 1-paper live generation canary check")
    parser.add_argument("--file-path", default="workspace/uploads/00306fd8-119/original.pdf")
    parser.add_argument("--subject", default="Satellite Communication")
    parser.add_argument("--course-code", default="BEC714A")
    parser.add_argument("--department", default="ECE")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    r = requests.get(f"{base}/api/health", timeout=15)
    if r.status_code != 200:
        print(f"CANARY_FAIL: /api/health returned {r.status_code}")
        return 1
    health = r.json()
    if not health.get("has_api_key"):
        print("CANARY_FAIL: /api/health reports has_api_key=False")
        return 1
    print(f"HEALTH_OK: mode={health.get('mode')} providers={health.get('providers')}")

    if args.live:
        gen = requests.post(
            f"{base}/api/generate",
            json={
                "course_code": args.course_code,
                "subject": args.subject,
                "department": args.department,
                "exam_type": "IAT1",
                "scheme_id": "VTU_2022_NEP",
                "file_path": args.file_path,
            },
            timeout=300,
        )
        if gen.status_code != 200:
            print(f"CANARY_FAIL: /api/generate returned {gen.status_code}")
            return 1
        data = gen.json()
        if data.get("paper_status") != "OK" or not data.get("export_eligible"):
            print(f"CANARY_FAIL: paper_id={data.get('paper_id')} status={data.get('paper_status')} qa={data.get('qa_report')}")
            return 1
        print(f"LIVE_CANARY_OK: paper_id={data.get('paper_id')} status={data.get('paper_status')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
