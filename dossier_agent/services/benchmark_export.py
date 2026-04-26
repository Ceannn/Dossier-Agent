from __future__ import annotations

from dossier_agent.models import BenchmarkSnapshotRecord, ProviderBenchmarkRow


def build_benchmark_snapshot(actor_id: str, rows: list[ProviderBenchmarkRow]) -> BenchmarkSnapshotRecord:
    lines = [
        f"# Provider Benchmark Snapshot for {actor_id}",
        "",
        "| Provider | Profile | Runs | Completed | Completion % | Avg Call ms | Fallback % | Error % | Unstable |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.provider_model} | {row.provider_profile} | {row.run_count} | {row.completed_runs} | "
            f"{row.completion_rate} | {row.avg_completed_call_ms} | {row.avg_fallback_rate} | "
            f"{row.avg_error_rate} | {row.unstable_run_count} |"
        )
    markdown = "\n".join(lines).strip() + "\n"
    return BenchmarkSnapshotRecord(
        actor_id=actor_id,
        title="Provider Benchmark Snapshot",
        markdown=markdown,
        rows=rows,
    )
