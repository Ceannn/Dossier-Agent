from __future__ import annotations

import argparse

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Dossier prompt quality eval suite through the API.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/api")
    parser.add_argument("--actor", default="owner-1")
    args = parser.parse_args()

    with httpx.Client(base_url=args.api_base, timeout=60.0) as client:
        response = client.post("/evals/prompt-suite", headers={"X-Dossier-Actor": args.actor})
        response.raise_for_status()
        payload = response.json()

    print(f"Prompt eval suite: {payload['suite_id']}")
    for summary in payload["summaries"]:
        print(
            f"- {summary['prompt_name']}: pass={summary['pass_rate']}% "
            f"parse={summary['parse_success_rate']}% latency={summary['avg_latency_ms']}ms"
        )


if __name__ == "__main__":
    main()
