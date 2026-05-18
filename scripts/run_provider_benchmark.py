from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.config import get_settings
from dossier_agent.models import SourceInput
from dossier_agent.services.benchmark import build_benchmark_report
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config


def _build_current_provider(profile: str) -> OpenAIClient:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for current-provider benchmark runs.")
    return OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        retry_backoff_seconds=settings.openai_retry_backoff_seconds,
        provider_profile=profile,
        reasoning_effort=settings.openai_reasoning_effort,
        audit_reasoning_effort=settings.openai_audit_reasoning_effort,
        response_cache_max_items=settings.openai_response_cache_max_items,
        cache_store=build_provider_cache_store(settings),
        pricing=load_pricing_config(settings.openai_provider_pricing_json),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local provider benchmark on the demo workflow.")
    parser.add_argument("--provider", choices=["fake", "current"], default="fake")
    parser.add_argument("--profiles", nargs="+", default=["deterministic"], help="Provider profiles to benchmark.")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    payload = json.loads(
        (Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8")
    )
    question = payload["question"]
    sources = [SourceInput.model_validate(source) for source in payload["sources"]]

    scenarios: list[tuple[str, object]] = []
    if args.provider == "fake":
        scenarios.append(("fake/deterministic", FakeLLMClient()))
    else:
        for profile in args.profiles:
            scenarios.append((f"current/{profile}", _build_current_provider(profile)))

    report = build_benchmark_report(question, sources, scenarios, iterations=args.iterations)
    print("Provider Benchmark")
    print(f"Question: {report.question}")
    print("")
    print("| Scenario | Provider | Profile | Runs | Completion | Avg Call ms | Fallback | Error | Elapsed s |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for result in report.results:
        row = result.benchmark_row
        print(
            f"| {result.scenario_id} | {row.provider_model} | {row.provider_profile} | "
            f"{row.run_count} | {row.completion_rate}% | {row.avg_completed_call_ms} | "
            f"{row.avg_fallback_rate}% | {row.avg_error_rate}% | {result.total_elapsed_seconds} |"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
