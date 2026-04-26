from dossier_agent.models import SourceInput
from dossier_agent.services.benchmark import build_benchmark_report
from tests.fakes import FakeLLMClient


def test_build_benchmark_report_returns_fake_provider_row() -> None:
    report = build_benchmark_report(
        "Should we invest in Company X based on the source pack?",
        [
            SourceInput(
                type="text",
                label="Management Update",
                content="Company X said revenue grew 15% in 2024 and margin improved to 18%.",
            ),
            SourceInput(
                type="text",
                label="Analyst Note",
                content="An analyst said revenue was flat in 2024 and margin may not persist.",
            ),
        ],
        scenarios=[("fake/deterministic", FakeLLMClient())],
        iterations=1,
    )

    assert report.results
    result = report.results[0]
    assert result.provider_mode == "fake"
    assert result.provider_profile == "deterministic"
    assert result.benchmark_row.run_count == 1
    assert result.benchmark_row.completion_rate == 100.0
