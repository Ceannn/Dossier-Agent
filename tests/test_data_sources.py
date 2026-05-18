from __future__ import annotations

from types import SimpleNamespace

from dossier_agent.services.data_sources import default_data_source_registry


class FakeResponse:
    def __init__(self, payload=None, text: str = "", content: bytes | None = None):
        self._payload = payload
        self.text = text
        self.content = content if content is not None else text.encode("utf-8")

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


def test_bls_adapter_returns_source_input_with_metadata(monkeypatch) -> None:
    def fake_post(url, json, timeout):
        return FakeResponse(
            {
                "Results": {
                    "series": [
                        {
                            "seriesID": "CUUR0000SA0",
                            "data": [
                                {"periodName": "January", "year": "2026", "value": "321.5"},
                            ],
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr("dossier_agent.services.data_sources.httpx.post", fake_post)

    sources = default_data_source_registry().preview(
        {
            "adapter": "bls",
            "series_id": "CUUR0000SA0",
            "start_year": "2026",
            "end_year": "2026",
        }
    )

    assert sources[0].label == "BLS official time series"
    assert sources[0].metadata["adapter"] == "bls"
    assert sources[0].metadata["official_source"] is True
    assert "CUUR0000SA0 January 2026: 321.5" in sources[0].content


def test_google_news_adapter_returns_stable_source_labels(monkeypatch) -> None:
    rss = b"""
    <rss><channel>
      <item>
        <title>Company X expands production</title>
        <source>Example News</source>
        <pubDate>Mon, 27 Apr 2026 12:00:00 GMT</pubDate>
        <description>Company X said demand improved.</description>
        <link>https://example.test/news</link>
      </item>
    </channel></rss>
    """

    def fake_get(url, follow_redirects=True, timeout=30.0):
        return SimpleNamespace(content=rss, raise_for_status=lambda: None)

    monkeypatch.setattr("dossier_agent.services.data_sources.httpx.get", fake_get)

    sources = default_data_source_registry().preview({"adapter": "google_news_rss", "query": "Company X", "limit": 1})

    assert sources[0].label == "Recent news RSS - Company X"
    assert sources[0].metadata["adapter"] == "google_news_rss"
    assert "Example News" in sources[0].content


def test_sec_companyfacts_uses_latest_available_tag_pair(monkeypatch) -> None:
    def fact(start: str, end: str, filed: str, val: int) -> dict:
        return {
            "form": "10-K",
            "fp": "FY",
            "start": start,
            "end": end,
            "filed": filed,
            "val": val,
        }

    payload = {
        "entityName": "Example Corp",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            fact("2020-01-01", "2020-12-31", "2021-02-01", 90),
                            fact("2021-01-01", "2021-12-31", "2022-02-01", 100),
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            fact("2024-01-01", "2024-12-31", "2025-02-01", 120),
                            fact("2025-01-01", "2025-12-31", "2026-02-01", 150),
                        ]
                    }
                },
            }
        },
    }

    def fake_get(url, headers=None, timeout=30.0, **kwargs):
        return FakeResponse(payload)

    monkeypatch.setattr("dossier_agent.services.data_sources.httpx.get", fake_get)

    sources = default_data_source_registry().preview({"adapter": "sec_companyfacts", "cik": "123"})

    assert "annual period ended 2025-12-31" in sources[0].content
    assert "SEC XBRL tag: Revenues" in sources[0].content
    assert "2021-12-31" not in sources[0].content


def test_sec_10k_risk_skips_toc_and_extracts_deep_item_1a(monkeypatch) -> None:
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["0000000000-26-000001"],
                "primaryDocument": ["example.htm"],
                "filingDate": ["2026-02-01"],
            }
        }
    }
    long_risk = " ".join(
        [
            "Our business faces competition risk, customer concentration risk, regulatory risk, and supply risk that could materially affect demand.",
            "Cybersecurity and privacy incidents could disrupt operations and increase compliance costs.",
            "Macroeconomic pressure and geopolitical restrictions may reduce customer spending and delay product adoption.",
        ]
        * 4
    )
    filing_html = f"""
    <html><body>
      <p>Table of contents</p>
      <p>Item 1A. Risk Factors</p>
      <p>Item 1B. Unresolved Staff Comments</p>
      <h1>Item 1A. Risk Factors</h1>
      <p>{long_risk}</p>
      <h1>Item 1B. Unresolved Staff Comments</h1>
    </body></html>
    """

    def fake_get(url, headers=None, timeout=30.0, **kwargs):
        if "submissions" in url:
            return FakeResponse(submissions)
        return FakeResponse(text=filing_html)

    monkeypatch.setattr("dossier_agent.services.data_sources.httpx.get", fake_get)

    sources = default_data_source_registry().preview(
        {"adapter": "sec_10k_risk", "cik": "123", "company": "Example Corp", "limit": 3}
    )

    assert "Table of contents" not in sources[0].content
    assert sources[0].content.count("Risk factor excerpt") == 3
    assert "customer concentration risk" in sources[0].content
