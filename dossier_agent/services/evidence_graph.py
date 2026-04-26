from __future__ import annotations

from collections import Counter

from dossier_agent.models import EvidenceGraph, EvidenceGraphEdge, EvidenceGraphNode, RunState
from dossier_agent.services.memo import extract_citation_ids


def _node(node_id: str, node_type: str, label: str, summary: str = "", **metadata) -> EvidenceGraphNode:
    return EvidenceGraphNode(
        node_id=node_id,
        node_type=node_type,  # type: ignore[arg-type]
        label=label,
        summary=summary,
        metadata={key: value for key, value in metadata.items() if value is not None},
    )


def _edge(source_id: str, target_id: str, edge_type: str, label: str = "", **metadata) -> EvidenceGraphEdge:
    return EvidenceGraphEdge(
        source_id=source_id,
        target_id=target_id,
        edge_type=edge_type,  # type: ignore[arg-type]
        label=label,
        metadata={key: value for key, value in metadata.items() if value is not None},
    )


def build_evidence_graph(state: RunState) -> EvidenceGraph:
    nodes: dict[str, EvidenceGraphNode] = {}
    edges: list[EvidenceGraphEdge] = []

    for source in state.sources:
        source_id = f"SRC:{source.label or source.content[:64]}"
        nodes[source_id] = _node(source_id, "source", source.label or source.type, source.content[:180], source_type=source.type)

    if state.retrieval_report:
        for chunk in state.retrieval_report.chunks:
            source_id = f"SRC:{chunk.source_title or chunk.source_uri[:64]}"
            nodes.setdefault(
                source_id,
                _node(source_id, "source", chunk.source_title or chunk.source_uri, chunk.source_uri, source_type=chunk.source_type),
            )
            chunk_id = f"CHUNK:{chunk.chunk_id}"
            nodes[chunk_id] = _node(
                chunk_id,
                "chunk",
                chunk.chunk_id,
                chunk.text[:180],
                source_uri=chunk.source_uri,
                location=chunk.location,
                token_count=chunk.token_count,
            )
            edges.append(_edge(source_id, chunk_id, "contains", "source contains chunk"))
        for candidates in state.retrieval_report.candidates_by_subquestion.values():
            for candidate in candidates:
                if candidate.selected:
                    edges.append(
                        _edge(
                            f"CHUNK:{candidate.chunk_id}",
                            f"SUBQ:{candidate.sub_question_id}",
                            "retrieved_as",
                            "retrieved for subquestion",
                            final_score=candidate.final_score,
                        )
                    )

    for subquestion in state.research_plan:
        nodes[f"SUBQ:{subquestion.id}"] = _node(
            f"SUBQ:{subquestion.id}",
            "section",
            subquestion.id,
            subquestion.question,
            role="research_subquestion",
        )

    for extraction in state.raw_extractions:
        extraction_id = f"RE:{extraction.id}"
        nodes[extraction_id] = _node(
            extraction_id,
            "extraction",
            extraction.id,
            extraction.content[:180],
            sub_question_id=extraction.sub_question_id,
            source_uri=extraction.source.uri,
        )
        if extraction.source_chunk_id:
            edges.append(_edge(f"CHUNK:{extraction.source_chunk_id}", extraction_id, "extracted_as", "chunk promoted to extraction"))

    for item in state.evidence_items:
        evidence_id = f"EV:{item.id}"
        nodes[evidence_id] = _node(
            evidence_id,
            "evidence",
            item.id,
            item.claim,
            status=item.status,
            source_uri=item.source.uri,
            source_chunk_id=item.source_chunk_id,
        )
        edges.append(_edge(f"RE:{item.raw_extraction_id}", evidence_id, "extracted_as", "extraction structured as evidence"))

    for conflict in state.conflicts:
        conflict_id = f"CF:{conflict.id}"
        nodes[conflict_id] = _node(
            conflict_id,
            "conflict",
            conflict.id,
            conflict.reason,
            resolution=conflict.resolution,
            rationale=conflict.resolution_rationale,
        )
        edges.append(_edge(f"EV:{conflict.item_a_id}", conflict_id, "conflicts_with", "conflict side A"))
        edges.append(_edge(f"EV:{conflict.item_b_id}", conflict_id, "conflicts_with", "conflict side B"))

    if state.outline:
        for section in state.outline.sections:
            section_id = f"SEC:{section.id}"
            nodes[section_id] = _node(section_id, "section", section.title, section.description, order=section.order)
            for evidence_id in section.relevant_evidence_ids:
                edges.append(_edge(f"EV:{evidence_id}", section_id, "supports", "evidence mapped to section"))

    if state.final_memo:
        for citation_id in sorted(set(extract_citation_ids(state.final_memo.markdown))):
            node_id = f"CITE:{citation_id}"
            nodes[node_id] = _node(node_id, "citation", f"[{citation_id}]", "Citation marker in final memo.")
            edges.append(_edge(f"EV:{citation_id}", node_id, "cited_by", "evidence cited by memo"))

    counts = Counter(node.node_type for node in nodes.values())
    return EvidenceGraph(
        run_id=state.run_id,
        nodes=list(nodes.values()),
        edges=edges,
        summary={key: int(value) for key, value in counts.items()},
    )
