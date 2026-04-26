from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from dossier_agent.models import LoadedSegment, LoadedSource, RetrievalCandidate, RetrievalReport, SourceChunk, SubQuestion

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "about",
    "what",
    "into",
    "provided",
    "sources",
    "claim",
    "claims",
}

METRIC_TERMS = {
    "revenue",
    "growth",
    "margin",
    "retention",
    "renewal",
    "risk",
    "pressure",
    "competitor",
    "concentration",
    "product",
    "guidance",
    "cash",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def _chunk_id(source_uri: str, location: str, text: str) -> str:
    digest = hashlib.sha1(f"{source_uri}|{location}|{text[:160]}".encode("utf-8")).hexdigest()[:12]
    return f"CH{digest}"


def build_chunk_index(sources: list[LoadedSource]) -> list[SourceChunk]:
    chunks: list[SourceChunk] = []
    for source in sources:
        for segment in source.segments:
            token_count = len(re.findall(r"\S+", segment.content))
            terms = sorted(_tokens(segment.content) & METRIC_TERMS)
            chunks.append(
                SourceChunk(
                    chunk_id=_chunk_id(source.source.uri, segment.location, segment.content),
                    source_uri=source.source.uri,
                    source_title=source.source.title,
                    source_type=source.source.type,
                    location=segment.location,
                    text=segment.content,
                    token_count=token_count,
                    metadata={
                        "extraction_method": source.extraction_method,
                        "metric_terms": terms,
                    },
                )
            )
    return chunks


def _score_candidate(chunk: SourceChunk, subquestion: SubQuestion) -> RetrievalCandidate:
    question_tokens = _tokens(subquestion.question + " " + subquestion.rationale)
    chunk_tokens = _tokens(chunk.text)
    overlap = question_tokens & chunk_tokens
    union = question_tokens | chunk_tokens
    keyword_score = len(overlap) / max(len(question_tokens), 1)
    semantic_score = len(overlap) / max(len(union), 1)
    metric_overlap = len((question_tokens & METRIC_TERMS) & set(chunk.metadata.get("metric_terms", [])))
    metadata_score = min(metric_overlap * 0.25, 0.5)
    if re.search(r"\d", chunk.text):
        metadata_score += 0.1
    final_score = round((keyword_score * 0.55) + (semantic_score * 0.35) + metadata_score, 4)
    reason_terms = ", ".join(sorted(overlap)[:5]) or "fallback rank"
    return RetrievalCandidate(
        chunk_id=chunk.chunk_id,
        sub_question_id=subquestion.id,
        keyword_score=round(keyword_score, 4),
        semantic_score=round(semantic_score, 4),
        metadata_score=round(metadata_score, 4),
        final_score=final_score,
        reason=f"Matched terms: {reason_terms}.",
    )


def build_retrieval_report(
    run_id: str,
    sources: list[LoadedSource],
    subquestions: list[SubQuestion],
    *,
    top_k: int = 8,
    mode: str = "fake",
) -> RetrievalReport:
    chunks = build_chunk_index(sources)
    candidates_by_subquestion: dict[str, list[RetrievalCandidate]] = {}
    selected_ids: set[str] = set()
    for subquestion in subquestions:
        scored = [_score_candidate(chunk, subquestion) for chunk in chunks]
        scored.sort(key=lambda item: (item.final_score, item.keyword_score, item.semantic_score), reverse=True)
        selected = scored[: min(top_k, len(scored))]
        for item in selected:
            item.selected = True
            selected_ids.add(item.chunk_id)
        candidates_by_subquestion[subquestion.id] = scored[: min(max(top_k * 2, top_k), len(scored))]

    fallback_used = not selected_ids and bool(chunks)
    if fallback_used:
        selected_ids = {chunk.chunk_id for chunk in chunks}

    return RetrievalReport(
        run_id=run_id,
        mode="embedding" if mode == "embedding" else "fake",
        chunk_count=len(chunks),
        selected_chunk_count=len(selected_ids),
        chunks=chunks,
        candidates_by_subquestion=candidates_by_subquestion,
        fallback_used=fallback_used,
    )


def filter_sources_by_retrieval(sources: list[LoadedSource], report: RetrievalReport) -> list[LoadedSource]:
    selected_ids = {
        candidate.chunk_id
        for candidates in report.candidates_by_subquestion.values()
        for candidate in candidates
        if candidate.selected
    }
    if not selected_ids:
        return sources

    chunk_lookup = {chunk.chunk_id: chunk for chunk in report.chunks}
    selected_by_source: dict[str, list[SourceChunk]] = defaultdict(list)
    for chunk_id in selected_ids:
        chunk = chunk_lookup.get(chunk_id)
        if chunk is not None:
            selected_by_source[chunk.source_uri].append(chunk)

    filtered: list[LoadedSource] = []
    for source in sources:
        selected_chunks = selected_by_source.get(source.source.uri, [])
        if not selected_chunks:
            continue
        location_order = {segment.location: index for index, segment in enumerate(source.segments)}
        selected_chunks.sort(key=lambda chunk: location_order.get(chunk.location, 10_000))
        filtered.append(
            LoadedSource(
                source=source.source,
                extraction_method=source.extraction_method,
                segments=[
                    LoadedSegment(
                        location=f"{chunk.location} | {chunk.chunk_id}",
                        content=chunk.text,
                    )
                    for chunk in selected_chunks
                ],
            )
        )
    return filtered or sources


def retrieval_summary(report: RetrievalReport | None) -> str:
    if report is None:
        return "No retrieval report available."
    return (
        f"{report.selected_chunk_count} of {report.chunk_count} source chunks selected "
        f"using {report.mode} hybrid retrieval."
    )
