from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from dossier_agent.models import LoadedSource, SourceChunk, SourceInput


SEC_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Item 1A", re.compile(r"\bitem\s+1a\.?\s+risk\s+factors\b|\brisk\s+factors\b", re.IGNORECASE)),
    ("Item 7", re.compile(r"\bitem\s+7\.?\s+management'?s\s+discussion\s+and\s+analysis\b|\bmanagement'?s\s+discussion\s+and\s+analysis\b", re.IGNORECASE)),
    ("Item 8", re.compile(r"\bitem\s+8\.?\s+financial\s+statements\b|\bfinancial\s+statements\b", re.IGNORECASE)),
)
METRIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "revenues", "sales"),
    "net_income": ("net income", "net loss", "net earnings"),
    "margin": ("margin", "gross margin", "operating margin"),
    "cash_flow": ("cash flow", "operating cash flow", "free cash flow"),
    "eps": ("eps", "earnings per share"),
    "risk": ("risk", "risks", "risk factors"),
}


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}{digest}"


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _extract_ticker(text: str, metadata: dict) -> str | None:
    if metadata.get("ticker"):
        return str(metadata["ticker"]).upper()
    match = re.search(r"\(([A-Z]{1,5})\)", text)
    return match.group(1) if match else None


def _extract_year(text: str, metadata: dict) -> int | None:
    for key in ("fiscal_year", "year"):
        if metadata.get(key):
            try:
                return int(metadata[key])
            except (TypeError, ValueError):
                pass
    match = re.search(r"\b(20\d{2}|19\d{2})\b", text)
    return int(match.group(1)) if match else None


def _metric_family(text: str) -> str | None:
    lowered = text.lower()
    for family, terms in METRIC_FAMILIES.items():
        if any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in terms):
            return family
    return None


def _source_uri(label: str | None, index: int) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", (label or f"source-{index}").strip().lower()).strip("-")
    return f"source://{clean or index}"


def _source_type(metadata: dict) -> str:
    adapter = str(metadata.get("adapter") or metadata.get("source_type") or "").lower()
    if adapter in {"sec_companyfacts", "companyfacts"}:
        return "sec_companyfacts"
    if adapter in {"sec_10k_risk", "sec_10k", "10-k"}:
        return "sec_10k"
    if adapter in {"google_news_rss", "news", "news_rss"}:
        return "news"
    if adapter in {"bls", "world_bank", "fred"}:
        return "macro"
    if adapter in {"openfda"}:
        return "official"
    return adapter or "unknown"


def _split_tables(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    current: list[str] = []
    current_kind: str | None = None
    for line in text.splitlines():
        kind = "table" if line.lstrip().startswith("|") else "text"
        if current and kind != current_kind:
            blocks.append((current_kind or "text", "\n".join(current).strip()))
            current = []
        current.append(line)
        current_kind = kind
    if current:
        blocks.append((current_kind or "text", "\n".join(current).strip()))
    return [(kind, block) for kind, block in blocks if block.strip()]


def _table_summary(table_text: str) -> str:
    rows = [row.strip() for row in table_text.splitlines() if row.strip().startswith("|")]
    if not rows:
        return table_text[:500]
    headers = [cell.strip() for cell in rows[0].strip("|").split("|") if cell.strip()]
    body_rows = [row for row in rows[2:] if set(row.replace("|", "").strip()) != {"-"}]
    numeric_terms = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b|[-+]?\$?\d+(?:\.\d+)?%?", table_text)))[:12]
    metric_terms = sorted({family for family, terms in METRIC_FAMILIES.items() if any(term in table_text.lower() for term in terms)})
    return (
        f"Financial table summary. Columns: {', '.join(headers[:8])}. "
        f"Rows: {len(body_rows)}. Metrics: {', '.join(metric_terms) or 'unknown'}. "
        f"Numeric values and periods: {', '.join(numeric_terms)}."
    )


def _section_for_heading(text: str, current_section: str | None) -> str | None:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    for section, pattern in SEC_SECTION_PATTERNS:
        if pattern.search(first_line):
            return section
    return current_section


def _paragraph_chunks(text: str, *, max_words: int = 180, overlap_words: int = 0) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_words:
            chunks.append(paragraph)
            continue
        step = max(1, max_words - overlap_words)
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start : start + max_words]))
            if start + max_words >= len(words):
                break
    return chunks


def _source_inputs_from_loaded(sources: Iterable[LoadedSource]) -> list[SourceInput]:
    inputs: list[SourceInput] = []
    for source in sources:
        content = "\n\n".join(segment.content for segment in source.segments)
        inputs.append(
            SourceInput(
                type=source.source.type,
                label=source.source.title or source.source.uri,
                content=content,
                metadata={**source.metadata, "uri": source.source.uri},
            )
        )
    return inputs


def structural_chunk_sources(
    sources: list[SourceInput] | list[LoadedSource],
    *,
    chunk_size: int = 180,
    overlap: int = 0,
) -> list[SourceChunk]:
    if not sources:
        return []
    if isinstance(sources[0], LoadedSource):
        normalized_sources = _source_inputs_from_loaded(sources)  # type: ignore[arg-type]
    else:
        normalized_sources = sources  # type: ignore[assignment]

    chunks: list[SourceChunk] = []
    parent_text_by_id: dict[str, str] = {}
    for source_index, source in enumerate(normalized_sources, start=1):
        metadata = dict(source.metadata)
        uri = str(metadata.get("uri") or metadata.get("source_uri") or _source_uri(source.label, source_index))
        source_type = _source_type(metadata)
        ticker = _extract_ticker(source.content, metadata)
        fiscal_year = _extract_year(source.content, metadata)
        heading_path: list[str] = []
        current_section: str | None = None
        block_index = 0

        for kind, block in _split_tables(source.content):
            if kind == "table":
                parent_id = _stable_id("CH", uri, "table_parent", str(block_index), block[:200])
                parent_chunk = SourceChunk(
                    chunk_id=parent_id,
                    source_uri=uri,
                    source_title=source.label,
                    source_type=source.type,
                    location=f"table {block_index}",
                    text=block,
                    token_count=_word_count(block),
                    chunk_type="table_parent",
                    section=current_section,
                    heading_path=list(heading_path),
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    metric_family=_metric_family(block),
                    trust_level=100 if metadata.get("official_source") else 50,
                    metadata={**metadata, "source_type": source_type, "table_role": "parent"},
                )
                chunks.append(parent_chunk)
                parent_text_by_id[parent_id] = block
                summary = _table_summary(block)
                chunks.append(
                    SourceChunk(
                        chunk_id=_stable_id("CH", uri, "table_summary", str(block_index), summary),
                        source_uri=uri,
                        source_title=source.label,
                        source_type=source.type,
                        location=f"table summary {block_index}",
                        text=summary,
                        token_count=_word_count(summary),
                        parent_id=parent_id,
                        parent_text=block,
                        chunk_type="table_summary",
                        section=current_section,
                        heading_path=list(heading_path),
                        ticker=ticker,
                        fiscal_year=fiscal_year,
                        metric_family=_metric_family(summary + " " + block),
                        trust_level=100 if metadata.get("official_source") else 50,
                        metadata={**metadata, "source_type": source_type, "table_role": "summary"},
                    )
                )
                block_index += 1
                continue

            for paragraph in _paragraph_chunks(block, max_words=chunk_size, overlap_words=overlap):
                section = _section_for_heading(paragraph, current_section)
                if section != current_section:
                    current_section = section
                    if section and (not heading_path or heading_path[-1] != section):
                        heading_path.append(section)
                chunk_type = "sec_section" if current_section else ("news_paragraph" if source_type == "news" else "paragraph")
                chunks.append(
                    SourceChunk(
                        chunk_id=_stable_id("CH", uri, "paragraph", str(block_index), paragraph[:200]),
                        source_uri=uri,
                        source_title=source.label,
                        source_type=source.type,
                        location=f"paragraph {block_index}",
                        text=paragraph,
                        token_count=_word_count(paragraph),
                        chunk_type=chunk_type,
                        section=current_section,
                        heading_path=list(heading_path),
                        ticker=ticker,
                        fiscal_year=_extract_year(paragraph, metadata) or fiscal_year,
                        metric_family=_metric_family(paragraph),
                        trust_level=100 if metadata.get("official_source") else 50,
                        metadata={**metadata, "source_type": source_type},
                    )
                )
                block_index += 1

    for chunk in chunks:
        if chunk.parent_id and not chunk.parent_text:
            chunk.parent_text = parent_text_by_id.get(chunk.parent_id)
    return chunks


class StructuralChunker:
    def chunk(
        self,
        sources: list[SourceInput] | list[LoadedSource],
        *,
        chunk_size: int = 180,
        overlap: int = 0,
    ) -> list[SourceChunk]:
        return structural_chunk_sources(sources, chunk_size=chunk_size, overlap=overlap)
