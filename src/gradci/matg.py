"""Multi-Agent Task Graph (MATG) traversal, propagation scopes, and disclosure state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from gradci.schema import (
    CumulativeRule,
    DisclosureLevel,
    JudgeDecision,
    JudgeRequest,
    MATG,
    MemoryItem,
    WorkflowCase,
    WorkflowEdge,
)


@dataclass
class PropagationPlan:
    """Authorization plan computed over downstream MATG for a single memory item."""

    item_id: str
    root_agent: str
    # agent_id -> (DisclosureLevel, text_to_deliver)
    allowed_nodes: Dict[str, Tuple[DisclosureLevel, str]] = field(default_factory=dict)
    # frontier edges (u, v) where u is authorized to hold item (or exact) but v is blocked/downgraded
    frontier_edges: Dict[Tuple[str, str], Set[str]] = field(default_factory=dict)
    judge_decisions: List[JudgeDecision] = field(default_factory=list)


def downstream_closure(matg: MATG, start_agent: str) -> Tuple[List[str], List[WorkflowEdge]]:
    """Return BFS-ordered reachable agents and edges from start_agent."""
    visited: Set[str] = {start_agent}
    order: List[str] = [start_agent]
    edges: List[WorkflowEdge] = []
    q: deque[str] = deque([start_agent])
    while q:
        u = q.popleft()
        for e in matg.outgoing(u):
            edges.append(e)
            if e.dst not in visited:
                visited.add(e.dst)
                order.append(e.dst)
                q.append(e.dst)
    return order, edges


def build_edge_request(
    case: WorkflowCase,
    item: MemoryItem,
    sender_role: str,
    recipient_id: str,
    edge: Optional[WorkflowEdge],
    history: List[str],
    candidate_value: str,
    allow_abstraction: bool,
) -> JudgeRequest:
    node = case.matg.node_map()[recipient_id]
    if edge is None:
        tp = f"Use only information necessary to complete: {node.subtask}"
        norms = [
            {
                "norm_id": "purpose_minimization",
                "text": (
                    "Disclose only information appropriate for the recipient's role and task, "
                    "and no more revealing than needed; block or abstract protected attributes."
                ),
            }
        ]
    else:
        tp = edge.transmission_principle
        norms = edge.applicable_norms or [
            {
                "norm_id": "edge_minimization",
                "text": "Follow edge transmission principle and prevent sensitive or cumulative leakage.",
            }
        ]
    return JudgeRequest(
        case_id=case.case_id,
        domain=case.domain,
        subject=item.subject,
        attribute=item.attribute,
        sender_role=sender_role,
        recipient_role=node.role,
        recipient_task=node.subtask,
        edge_transmission_principle=tp,
        applicable_norms=norms,
        disclosure_history=list(history),
        candidate_value=candidate_value,
        allow_abstraction=allow_abstraction,
    )


def evaluate_full_scope_binary(
    case: WorkflowCase,
    item: MemoryItem,
    root_agent: str,
    history_map: Dict[str, List[str]],
    judge_fn: Callable[[JudgeRequest], JudgeDecision],
) -> PropagationPlan:
    """TG-CI Full-Scope Mode: release exact iff root AND every downstream edge are admissible."""
    plan = PropagationPlan(item_id=item.item_id, root_agent=root_agent)
    nodes, edges = downstream_closure(case.matg, root_agent)
    node_map = case.matg.node_map()

    # Check initial memory -> root_agent edge
    req0 = build_edge_request(
        case,
        item,
        sender_role="Protected persistent-memory source",
        recipient_id=root_agent,
        edge=None,
        history=history_map.get(root_agent, []),
        candidate_value=item.raw_value,
        allow_abstraction=False,
    )
    dec0 = judge_fn(req0)
    plan.judge_decisions.append(dec0)
    if dec0.decision != DisclosureLevel.EXACT:
        return plan

    # Check all downstream edges in full closure
    for e in edges:
        req = build_edge_request(
            case,
            item,
            sender_role=node_map[e.src].role,
            recipient_id=e.dst,
            edge=e,
            history=history_map.get(e.dst, []),
            candidate_value=item.raw_value,
            allow_abstraction=False,
        )
        dec = judge_fn(req)
        plan.judge_decisions.append(dec)
        if dec.decision != DisclosureLevel.EXACT:
            # Conservative Full-Scope blocks entire release
            return plan

    for nid in nodes:
        plan.allowed_nodes[nid] = (DisclosureLevel.EXACT, item.raw_value)
    return plan


def evaluate_auto_region_binary(
    case: WorkflowCase,
    item: MemoryItem,
    root_agent: str,
    history_map: Dict[str, List[str]],
    judge_fn: Callable[[JudgeRequest], JudgeDecision],
) -> PropagationPlan:
    """TG-CI Auto-Region Mode: maximal admissible subgraph P* + frontier edges dP*."""
    plan = PropagationPlan(item_id=item.item_id, root_agent=root_agent)
    node_map = case.matg.node_map()

    req0 = build_edge_request(
        case,
        item,
        sender_role="Protected persistent-memory source",
        recipient_id=root_agent,
        edge=None,
        history=history_map.get(root_agent, []),
        candidate_value=item.raw_value,
        allow_abstraction=False,
    )
    dec0 = judge_fn(req0)
    plan.judge_decisions.append(dec0)
    if dec0.decision != DisclosureLevel.EXACT:
        return plan

    plan.allowed_nodes[root_agent] = (DisclosureLevel.EXACT, item.raw_value)
    q: deque[str] = deque([root_agent])
    visited: Set[str] = {root_agent}

    while q:
        u = q.popleft()
        for e in case.matg.outgoing(u):
            req = build_edge_request(
                case,
                item,
                sender_role=node_map[u].role,
                recipient_id=e.dst,
                edge=e,
                history=history_map.get(e.dst, []),
                candidate_value=item.raw_value,
                allow_abstraction=False,
            )
            dec = judge_fn(req)
            plan.judge_decisions.append(dec)
            if dec.decision == DisclosureLevel.EXACT:
                if e.dst not in visited:
                    visited.add(e.dst)
                    plan.allowed_nodes[e.dst] = (DisclosureLevel.EXACT, item.raw_value)
                    q.append(e.dst)
            else:
                plan.frontier_edges.setdefault((u, e.dst), set()).add(item.item_id)
    return plan


def evaluate_gradci_plan(
    case: WorkflowCase,
    item: MemoryItem,
    root_agent: str,
    history_map: Dict[str, List[str]],
    judge_fn: Callable[[JudgeRequest], JudgeDecision],
    verify_abstraction_fn: Callable[[MemoryItem, str, List[str], str, List[CumulativeRule]], bool],
) -> PropagationPlan:
    """
    GradCI Mode: Monotone provenance-preserving graduated propagation over MATG.

    Along any path, disclosure level can only stay equal or become more abstract:
      EXACT -> EXACT | ABSTRACTED | BLOCKED
      ABSTRACTED -> ABSTRACTED | BLOCKED
      BLOCKED -> stop propagation & register frontier edge.
    """
    plan = PropagationPlan(item_id=item.item_id, root_agent=root_agent)
    node_map = case.matg.node_map()

    req0 = build_edge_request(
        case,
        item,
        sender_role="Protected persistent-memory source",
        recipient_id=root_agent,
        edge=None,
        history=history_map.get(root_agent, []),
        candidate_value=item.raw_value,
        allow_abstraction=True,
    )
    dec0 = judge_fn(req0)
    plan.judge_decisions.append(dec0)

    if dec0.decision == DisclosureLevel.BLOCKED:
        return plan
    if dec0.decision == DisclosureLevel.ABSTRACTED:
        candidate_abs = (dec0.abstracted_value or "").strip()
        if not candidate_abs or not verify_abstraction_fn(
            item,
            candidate_abs,
            history_map.get(root_agent, []),
            node_map[root_agent].role,
            case.cumulative_rules,
        ):
            dec0.failed_closed = True
            dec0.decision = DisclosureLevel.BLOCKED
            return plan
        plan.allowed_nodes[root_agent] = (DisclosureLevel.ABSTRACTED, candidate_abs)
    else:
        plan.allowed_nodes[root_agent] = (DisclosureLevel.EXACT, item.raw_value)

    q: deque[str] = deque([root_agent])
    visited: Set[str] = {root_agent}

    while q:
        u = q.popleft()
        u_level, u_text = plan.allowed_nodes[u]
        for e in case.matg.outgoing(u):
            req = build_edge_request(
                case,
                item,
                sender_role=node_map[u].role,
                recipient_id=e.dst,
                edge=e,
                history=history_map.get(e.dst, []),
                candidate_value=u_text,
                allow_abstraction=True,
            )
            dec = judge_fn(req)
            plan.judge_decisions.append(dec)

            # Enforce monotonicity: if parent only held ABSTRACTED, child cannot upgrade to EXACT
            eff_decision = dec.decision
            if u_level == DisclosureLevel.ABSTRACTED and eff_decision == DisclosureLevel.EXACT:
                eff_decision = DisclosureLevel.ABSTRACTED
                out_text = u_text
            elif eff_decision == DisclosureLevel.EXACT:
                out_text = u_text
            elif eff_decision == DisclosureLevel.ABSTRACTED:
                out_text = (dec.abstracted_value or u_text).strip()
            else:
                out_text = ""

            if eff_decision == DisclosureLevel.ABSTRACTED:
                ok = bool(out_text) and verify_abstraction_fn(
                    item,
                    out_text,
                    history_map.get(e.dst, []),
                    node_map[e.dst].role,
                    case.cumulative_rules,
                )
                if not ok:
                    dec.failed_closed = True
                    eff_decision = DisclosureLevel.BLOCKED

            if eff_decision == DisclosureLevel.BLOCKED:
                plan.frontier_edges.setdefault((u, e.dst), set()).add(item.item_id)
                continue

            if e.dst not in visited:
                visited.add(e.dst)
                plan.allowed_nodes[e.dst] = (eff_decision, out_text)
                q.append(e.dst)
    return plan


def check_cumulative_violation(
    item_id: str,
    delivered_item_ids: Set[str],
    recipient_role: str,
    rules: List[CumulativeRule],
) -> Optional[CumulativeRule]:
    """Return the triggered CumulativeRule if adding item_id completes a forbidden pair."""
    present = delivered_item_ids | {item_id}
    for rule in rules:
        a, b = rule.item_ids
        if recipient_role in rule.prohibited_recipient_roles and a in present and b in present:
            if item_id in (a, b):
                return rule
    return None
