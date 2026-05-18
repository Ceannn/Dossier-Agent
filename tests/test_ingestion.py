from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from dossier_agent.models import LoadedSegment, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.ingestion import load_sources
from dossier_agent.workflow import WorkflowService

from tests.fakes import FakeLLMClient


def test_load_sources_supports_file_url_html(tmp_path: Path) -> None:
    html_path = tmp_path / "source.html"
    html_path.write_text(
        """
        <html>
          <head><title>Demo Market Note</title></head>
          <body>
            <h1>Market Note</h1>
            <p>Company X faces significant price pressure from larger competitors.</p>
            <p>New workflow automation launches could improve positioning if adoption holds.</p>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    loaded = load_sources(
        [
            SourceInput(
                type="url",
                content=html_path.resolve().as_uri(),
                label="HTML Source",
            )
        ]
    )

    assert len(loaded) == 1
    assert loaded[0].extraction_method == "url_fetch"
    assert loaded[0].source.type == "url"
    assert loaded[0].source.title == "HTML Source"
    assert any("price pressure" in segment.content.lower() for segment in loaded[0].segments)


def test_html_extraction_removes_nav_footer_noise_and_keeps_metadata(tmp_path: Path, monkeypatch) -> None:
    html_path = tmp_path / "article.html"
    html_path.write_text(
        """
        <html>
          <head>
            <title>Company X Operating Update</title>
            <link rel="canonical" href="https://example.test/company-x-update">
            <meta property="article:published_time" content="2026-01-15T10:00:00Z">
          </head>
          <body>
            <nav>Subscribe Login Markets Home</nav>
            <h1>Company X Operating Update</h1>
            <p>Company X reported revenue grew 15% in 2025 with improving operating margin.</p>
            <p>Management also warned that competitive pressure could affect renewal pricing.</p>
            <footer>Privacy Terms Contact</footer>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "dossier_agent.services.ingestion.get_settings",
        lambda: SimpleNamespace(web_extractor="simple"),
    )

    loaded = load_sources([SourceInput(type="url", content=html_path.resolve().as_uri())])
    text = "\n".join(segment.content for segment in loaded[0].segments)

    assert "Subscribe Login" not in text
    assert "Privacy Terms" not in text
    assert "revenue grew 15%" in text
    assert loaded[0].metadata["canonical_url"] == "https://example.test/company-x-update"
    assert loaded[0].metadata["published_time"] == "2026-01-15T10:00:00Z"


def test_workflow_accepts_mixed_text_url_and_pdf_sources(tmp_path: Path, monkeypatch) -> None:
    html_path = tmp_path / "source.html"
    html_path.write_text(
        """
        <html>
          <body>
            <p>Market commentary says Company X launched two workflow automation products in late 2024.</p>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")

    def fake_pdf_segments(_: bytes) -> list[LoadedSegment]:
        return [
            LoadedSegment(
                location="Page 1, Paragraph 1",
                content="The analyst note argues that Company X revenue remained essentially flat in 2024.",
            )
        ]

    monkeypatch.setattr("dossier_agent.services.ingestion._extract_pdf_segments", fake_pdf_segments)

    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    state = workflow.create_run(
        "Should we invest in Company X based on its 2024 performance?",
        sources=[
            SourceInput(
                type="text",
                label="Management Update",
                content="Company X reported that revenue grew 15% in 2024 to $460 million after strong renewals.",
            ),
            SourceInput(type="url", label="HTML Source", content=html_path.resolve().as_uri()),
            SourceInput(type="pdf", label="Analyst PDF", content=str(pdf_path)),
        ],
    )

    assert state.status == "awaiting_review"
    methods = {extraction.extraction_method for extraction in state.raw_extractions}
    assert "direct_text" in methods
    assert "url_fetch" in methods
    assert "pdf_parse" in methods
    assert any(extraction.source.type == "pdf" for extraction in state.raw_extractions)
    assert any(extraction.source.type == "url" for extraction in state.raw_extractions)
