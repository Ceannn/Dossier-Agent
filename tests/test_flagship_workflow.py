from __future__ import annotations

from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


class MockResponse:
    def __init__(self, *, payload=None, text: str = "", content: bytes | None = None) -> None:
        self._payload = payload
        self.text = text
        self.content = content if content is not None else text.encode("utf-8")
        self.headers = {"content-type": "text/xml"}

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        return None


def build_client() -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def test_flagship_risk_dossier_builds_completed_company_workflow(monkeypatch) -> None:
    def fake_get(url: str, **kwargs) -> MockResponse:
        if "company_tickers.json" in url:
            return MockResponse(
                payload={
                    "0": {
                        "cik_str": 1234567,
                        "ticker": "ACME",
                        "title": "Acme Automation Inc.",
                    }
                }
            )
        if "companyfacts" in url:
            return MockResponse(
                payload={
                    "entityName": "Acme Automation Inc.",
                    "facts": {
                        "us-gaap": {
                            "RevenueFromContractWithCustomerExcludingAssessedTax": {
                                "units": {
                                    "USD": [
                                        {
                                            "form": "10-K",
                                            "fp": "FY",
                                            "start": "2024-01-01",
                                            "end": "2024-12-31",
                                            "filed": "2025-02-01",
                                            "val": 100_000_000,
                                        },
                                        {
                                            "form": "10-K",
                                            "fp": "FY",
                                            "start": "2025-01-01",
                                            "end": "2025-12-31",
                                            "filed": "2026-02-01",
                                            "val": 115_000_000,
                                        },
                                    ]
                                }
                            }
                        }
                    },
                }
            )
        if "submissions" in url:
            return MockResponse(
                payload={
                    "filings": {
                        "recent": {
                            "form": ["10-K"],
                            "accessionNumber": ["0001234567-26-000001"],
                            "primaryDocument": ["acme-20251231.htm"],
                            "filingDate": ["2026-02-01"],
                        }
                    }
                }
            )
        if "Archives/edgar" in url:
            return MockResponse(
                text="""
                <html><body>
                <h1>Item 1A. Risk Factors</h1>
                <p>Acme Automation faces competition risk and customer concentration risk that could pressure renewal rates.</p>
                <p>Cybersecurity and regulatory risks may increase operating costs.</p>
                <h1>Item 1B. Unresolved Staff Comments</h1>
                </body></html>
                """
            )
        if "news.google.com" in url:
            return MockResponse(
                text="""
                <rss><channel>
                  <item>
                    <title>Acme Automation revenue remained essentially flat in 2025</title>
                    <source>Market Wire</source>
                    <pubDate>Mon, 02 Mar 2026 10:00:00 GMT</pubDate>
                    <description>Analysts warned that Acme Automation revenue remained essentially flat in 2025 despite management optimism.</description>
                    <link>https://example.com/acme-flat</link>
                  </item>
                </channel></rss>
                """
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("dossier_agent.services.data_sources.httpx.get", fake_get)

    client = build_client()
    response = client.post(
        "/api/flagship/risk-dossier",
        json={"ticker": "ACME", "reviewer_id": "reviewer-1", "news_limit": 1, "risk_limit": 2},
        headers={"X-Dossier-Actor": "owner-1"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["company"]["ticker"] == "ACME"
    assert payload["company"]["cik"] == "0001234567"
    assert payload["source_count"] == 3
    assert payload["markdown"]
    assert payload["citations"]
    assert payload["conflicts"]
    assert payload["conflicts"][0]["resolution"] == "keep_both"
    assert payload["policy_checks"]["checks"][1]["status"] == "pass"
    assert payload["policy_checks"]["checks"][1]["detail"] == "No citation integrity issues found."
    assert "low_confidence_points" in payload
    assert payload["provider_usage"]["scope"] == f"run:{payload['run_id']}"
    assert payload["provider_cache"]["backend"] == "off"
    assert payload["diagnostics_summary"]["total_trace_events"] >= 1
