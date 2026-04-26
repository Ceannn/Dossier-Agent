from __future__ import annotations

import re
from io import BytesIO
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlparse

import httpx

from dossier_agent.models import (
    LoadedSegment,
    LoadedSource,
    RawExtraction,
    SourceInput,
    SourceRef,
    SubQuestion,
)


class _HTMLToTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    @property
    def title(self) -> str | None:
        title = " ".join(part.strip() for part in self._title_parts if part.strip()).strip()
        return title or None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in {"p", "div", "li"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
        self._parts.append(data)

    def get_text(self) -> str:
        text = "".join(self._parts)
        return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def validate_sources(sources: Iterable[SourceInput]) -> None:
    for source in sources:
        content = source.content.strip()
        if not content:
            raise ValueError("Source content must not be empty.")
        if source.type == "text":
            if len(content) < 20:
                raise ValueError("Text source is too short for evidence extraction.")
            continue
        if source.type == "url":
            parsed = urlparse(content)
            if parsed.scheme not in {"http", "https", "file"}:
                raise ValueError("URL source must use http://, https://, or file://.")
            continue
        if source.type == "pdf":
            path = Path(content).expanduser()
            if not path.exists():
                raise ValueError(f"PDF source path does not exist: {path}")
            if path.suffix.lower() != ".pdf":
                raise ValueError("PDF source must point to a .pdf file.")


def build_sources_summary(sources: list[LoadedSource]) -> str:
    chunks = []
    for index, source in enumerate(sources, start=1):
        label = source.source.title or f"Source {index}"
        preview = " ".join(segment.content for segment in source.segments[:2]).strip()
        chunks.append(f"{label}: {preview[:240]}")
    return "\n".join(chunks)


def default_subquestions(question: str) -> list[SubQuestion]:
    base = question.strip() or "the decision"
    return [
        SubQuestion(
            id="SQ1",
            question=f"What do the provided sources say about the main performance or facts behind {base}?",
            rationale="Establish the core factual record from provided sources.",
        ),
        SubQuestion(
            id="SQ2",
            question=f"What risks, caveats, or conflicting interpretations appear in the provided sources about {base}?",
            rationale="Surface disagreements and decision-relevant uncertainty.",
        ),
    ]


def split_into_paragraphs(text: str) -> list[str]:
    raw_parts = re.split(r"\n\s*\n", text.strip())
    parts: list[str] = []
    for raw in raw_parts:
        cleaned = " ".join(raw.split())
        if cleaned:
            parts.append(cleaned)
    return parts


def _normalize_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 2 and token not in {"the", "and", "with", "from", "that", "this"}
    }


def assign_subquestion(paragraph: str, subquestions: list[SubQuestion]) -> str:
    paragraph_tokens = _normalize_tokens(paragraph)
    best_id = subquestions[0].id
    best_score = -1
    for subquestion in subquestions:
        score = len(paragraph_tokens & _normalize_tokens(subquestion.question))
        if score > best_score:
            best_id = subquestion.id
            best_score = score
    return best_id


def _require_meaningful_segments(segments: list[LoadedSegment], source_label: str) -> None:
    joined = " ".join(segment.content for segment in segments).strip()
    if len(joined) < 20:
        raise ValueError(f"Source '{source_label}' did not yield enough readable text.")


def _load_text_source(source: SourceInput, source_index: int) -> LoadedSource:
    source_ref = SourceRef(
        type="text",
        uri=f"text://source-{source_index}",
        title=source.label or f"Source {source_index}",
    )
    segments = [
        LoadedSegment(location=f"Paragraph {paragraph_index}", content=paragraph)
        for paragraph_index, paragraph in enumerate(split_into_paragraphs(source.content), start=1)
    ]
    _require_meaningful_segments(segments, source_ref.title or source_ref.uri)
    return LoadedSource(source=source_ref, extraction_method="direct_text", segments=segments)


def _read_file_url(url: str) -> tuple[bytes, str]:
    parsed = urlparse(url)
    file_path = Path(unquote(parsed.path)).expanduser()
    data = file_path.read_bytes()
    media_type = "application/pdf" if file_path.suffix.lower() == ".pdf" else "text/plain"
    if file_path.suffix.lower() in {".html", ".htm"}:
        media_type = "text/html"
    return data, media_type


def _fetch_url_payload(url: str) -> tuple[bytes, str]:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return _read_file_url(url)
    response = httpx.get(url, follow_redirects=True, timeout=20.0)
    response.raise_for_status()
    media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    return response.content, media_type or "application/octet-stream"


def _html_to_text(raw_html: str) -> tuple[str, str | None]:
    parser = _HTMLToTextParser()
    parser.feed(raw_html)
    return parser.get_text(), parser.title


def _extract_pdf_segments(pdf_bytes: bytes) -> list[LoadedSegment]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires installing pypdf.") from exc

    reader = PdfReader(BytesIO(pdf_bytes))
    segments: list[LoadedSegment] = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        paragraphs = split_into_paragraphs(text)
        for paragraph_index, paragraph in enumerate(paragraphs, start=1):
            segments.append(
                LoadedSegment(
                    location=f"Page {page_index}, Paragraph {paragraph_index}",
                    content=paragraph,
                )
            )
    return segments


def _load_url_source(source: SourceInput) -> LoadedSource:
    payload, media_type = _fetch_url_payload(source.content)
    uri = source.content.strip()
    title = source.label
    extraction_method = "url_fetch"

    if media_type == "application/pdf" or uri.lower().endswith(".pdf"):
        segments = _extract_pdf_segments(payload)
        extraction_method = "pdf_parse"
    else:
        raw_text = payload.decode("utf-8", errors="ignore")
        if media_type in {"text/html", "application/xhtml+xml"} or "<html" in raw_text.lower():
            readable_text, discovered_title = _html_to_text(raw_text)
            title = title or discovered_title
        else:
            readable_text = raw_text
        segments = [
            LoadedSegment(location=f"Paragraph {paragraph_index}", content=paragraph)
            for paragraph_index, paragraph in enumerate(split_into_paragraphs(readable_text), start=1)
        ]

    source_ref = SourceRef(
        type="url",
        uri=uri,
        title=title or uri,
    )
    _require_meaningful_segments(segments, source_ref.title or source_ref.uri)
    return LoadedSource(source=source_ref, extraction_method=extraction_method, segments=segments)


def _load_pdf_source(source: SourceInput) -> LoadedSource:
    path = Path(source.content).expanduser()
    source_ref = SourceRef(
        type="pdf",
        uri=str(path),
        title=source.label or path.name,
    )
    segments = _extract_pdf_segments(path.read_bytes())
    _require_meaningful_segments(segments, source_ref.title or source_ref.uri)
    return LoadedSource(source=source_ref, extraction_method="pdf_parse", segments=segments)


def load_sources(sources: list[SourceInput]) -> list[LoadedSource]:
    loaded: list[LoadedSource] = []
    for index, source in enumerate(sources, start=1):
        if source.type == "text":
            loaded.append(_load_text_source(source, index))
        elif source.type == "url":
            loaded.append(_load_url_source(source))
        elif source.type == "pdf":
            loaded.append(_load_pdf_source(source))
    return loaded


def gather_extractions(sources: list[LoadedSource], subquestions: list[SubQuestion]) -> list[RawExtraction]:
    extractions: list[RawExtraction] = []
    counter = 1
    for source in sources:
        for segment in source.segments:
            location = segment.location
            chunk_id = None
            if " | CH" in location:
                location, chunk_id = location.rsplit(" | ", 1)
            extractions.append(
                RawExtraction(
                    id=f"RE{counter}",
                    content=segment.content,
                    source=source.source.model_copy(update={"location": location}),
                    sub_question_id=assign_subquestion(segment.content, subquestions),
                    extraction_method=source.extraction_method,
                    source_chunk_id=chunk_id,
                )
            )
            counter += 1
    return extractions
