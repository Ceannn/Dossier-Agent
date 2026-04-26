from __future__ import annotations

import argparse
import json

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a portfolio digest through the API.")
    parser.add_argument("--actor", default="owner-1")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/api")
    args = parser.parse_args()

    with httpx.Client(base_url=args.api_base, timeout=30.0) as client:
        response = client.post("/portfolio/digests/generate", headers={"X-Dossier-Actor": args.actor})
        response.raise_for_status()
        payload = response.json()

    print(f"Generated digest: {payload['title']}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print("")
    print(payload["markdown"])


if __name__ == "__main__":
    main()
