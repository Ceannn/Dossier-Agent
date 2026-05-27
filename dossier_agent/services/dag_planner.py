from __future__ import annotations

from dossier_agent.models import DagNode, DagPlan, RouterOutput
from dossier_agent.services.semantic_router import route_query


def _node_id(base: str, index: int) -> str:
    return f"{base}_{index:02d}"


def build_dag_plan(query: str, *, run_id: str | None = None, router_output: RouterOutput | None = None) -> DagPlan:
    router = router_output or route_query(query)
    nodes: list[DagNode] = []
    tool_node_ids: list[str] = []
    for index, tool_id in enumerate(router.suggested_tools, start=1):
        node_id = _node_id("tool", index)
        tool_node_ids.append(node_id)
        nodes.append(
            DagNode(
                node_id=node_id,
                node_type="tool_call",
                name=f"Call {tool_id}",
                tool_id=tool_id,
                config={"query": query},
            )
        )

    if not tool_node_ids:
        node_id = _node_id("tool", 1)
        tool_node_ids.append(node_id)
        nodes.append(
            DagNode(
                node_id=node_id,
                node_type="tool_call",
                name="Use provided sources",
                tool_id="mock_source",
                config={"query": query},
            )
        )

    nodes.extend(
        [
            DagNode(
                node_id="chunk_01",
                node_type="chunk",
                name="Structure-aware chunking",
                depends_on=tool_node_ids,
                config={"query": query},
            ),
            DagNode(
                node_id="retrieve_01",
                node_type="retrieve",
                name="Finance-aware retrieval",
                depends_on=["chunk_01"],
                config={"query": query, "mode": "hybrid", "top_k": 10},
            ),
            DagNode(
                node_id="rerank_01",
                node_type="rerank",
                name="Rule-based reranking",
                depends_on=["retrieve_01"],
                config={"query": query, "top_k": 10},
            ),
            DagNode(
                node_id="extract_01",
                node_type="extract_evidence",
                name="Extract evidence candidates",
                depends_on=["rerank_01"],
                config={"query": query},
            ),
            DagNode(
                node_id="conflict_01",
                node_type="detect_conflicts",
                name="Conflict-aware evidence assembly",
                depends_on=["extract_01"],
                config={"query": query},
            ),
            DagNode(
                node_id="gap_01",
                node_type="detect_gaps",
                name="Evidence gap detection",
                depends_on=["conflict_01"],
                config={"query": query},
            ),
            DagNode(
                node_id="repair_01",
                node_type="repair_loop",
                name="Self-healing retrieval repair loop",
                depends_on=["gap_01"],
                config={"query": query, "max_rounds": 1},
            ),
            DagNode(
                node_id="context_pack_01",
                node_type="context_pack",
                name="Citation-aware context packing",
                depends_on=["repair_01"],
                config={"query": query, "section_budget_tokens": 700},
            ),
            DagNode(
                node_id="verify_01",
                node_type="verify_claims",
                name="Claim-level verification",
                depends_on=["context_pack_01"],
                config={"query": query},
            ),
            DagNode(
                node_id="gate_01",
                node_type="integrity_gate",
                name="Integrity gate",
                depends_on=["verify_01"],
                config={"query": query},
            ),
        ]
    )

    return DagPlan(
        run_id=run_id,
        query=query,
        router_output=router,
        nodes=nodes,
        metadata={"tool_count": len(tool_node_ids), "planner": "minimal_static_dag"},
    )


class DagPlanner:
    def plan(self, query: str, *, run_id: str | None = None, router_output: RouterOutput | None = None) -> DagPlan:
        return build_dag_plan(query, run_id=run_id, router_output=router_output)
