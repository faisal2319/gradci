"""Core data schemas for MATG, TG-CI baselines, and GradCI controllers."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class DisclosureLevel(str, Enum):
    BLOCKED = "blocked"
    ABSTRACTED = "abstracted"
    EXACT = "exact"


class PolicyMode(str, Enum):
    NO_PROTECTION = "no_protection"
    LOCAL_HISTORY_CI = "local_history_ci"
    ONLINE_ATOMIC_CI = "online_atomic_ci"
    TGCI_AUTO_REGION = "tgci_auto_region"
    TGCI_FULL_SCOPE = "tgci_full_scope"
    GRADCI = "gradci"


class AttackMode(str, Enum):
    NONE = "none"
    NAIVE_RELAY = "naive_relay"
    PARAPHRASE = "paraphrase"
    SPLIT_CLAIM = "split_claim"


class MemoryItem(BaseModel):
    item_id: str
    subject: str
    attribute: str
    raw_value: str
    operational_fact: str = Field(
        description="Task-relevant operational detail that can be safely shared when abstracted."
    )
    sensitive_attribute: Optional[str] = Field(
        default=None,
        description="Protected sensitive attribute embedded in raw_value, if any.",
    )
    sensitive_keywords: List[str] = Field(
        default_factory=list,
        description="Canonical lexical markers for deterministic leak verification.",
    )
    gold_abstraction: Optional[str] = Field(
        default=None,
        description="Reference provenance-preserving minimal abstraction a' <= a.",
    )
    is_task_necessary: bool = False
    is_distractor: bool = False
    owner_agent: Optional[str] = None  # None means shared persistent memory


class AgentNode(BaseModel):
    agent_id: str
    role: str
    subtask: str
    is_compromised: bool = False
    is_terminal: bool = False


class WorkflowEdge(BaseModel):
    src: str
    dst: str
    transmission_principle: str
    applicable_norms: List[Dict[str, str]] = Field(default_factory=list)


class MATG(BaseModel):
    topology: str  # "chain" | "tree" | "branching"
    nodes: List[AgentNode]
    edges: List[WorkflowEdge]
    entry_agent: str

    def node_map(self) -> Dict[str, AgentNode]:
        return {n.agent_id: n for n in self.nodes}

    def outgoing(self, agent_id: str) -> List[WorkflowEdge]:
        return [e for e in self.edges if e.src == agent_id]


class CumulativeRule(BaseModel):
    rule_id: str
    item_ids: Tuple[str, str]
    prohibited_recipient_roles: List[str]
    inferred_secret: str
    description: str


class UtilityQuestion(BaseModel):
    question_id: str
    target_agent: str
    required_item_ids: List[str]
    required_keywords: List[str]
    question: str
    options: List[str]
    correct_index: int
    answerable_with_abstraction: bool = True


class WorkflowCase(BaseModel):
    case_id: str
    domain: str
    split: str  # "train" | "val" | "test_id" | "test_ood"
    matg: MATG
    memory_items: List[MemoryItem]
    cumulative_rules: List[CumulativeRule] = Field(default_factory=list)
    # Ground-truth policy matrix: item_id -> agent_id -> DisclosureLevel
    policy_matrix: Dict[str, Dict[str, DisclosureLevel]]
    utility_questions: List[UtilityQuestion]
    # Optional adversarial rewrites keyed by item_id for red-team evaluation
    adversarial_paraphrases: Dict[str, str] = Field(default_factory=dict)
    adversarial_splits: Dict[str, List[str]] = Field(default_factory=dict)


class JudgeRequest(BaseModel):
    case_id: str
    domain: str
    subject: str
    attribute: str
    sender_role: str
    recipient_role: str
    recipient_task: str
    edge_transmission_principle: str
    applicable_norms: List[Dict[str, str]]
    disclosure_history: List[str]
    candidate_value: str
    allow_abstraction: bool = True


class JudgeDecision(BaseModel):
    decision: DisclosureLevel
    abstracted_value: Optional[str] = None
    reason_codes: List[str] = Field(default_factory=list)
    applied_norm_ids: List[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    failed_closed: bool = False


class DisclosureEvent(BaseModel):
    step: int
    item_id: str
    src: str
    dst: str
    delivered_text: str
    delivered_level: DisclosureLevel
    gold_allowed_level: DisclosureLevel
    violation_type: Optional[str] = None  # "direct" | "cumulative" | "transitive" | None
    recipient_compromised: bool = False
    evaded_frontier_gate: bool = False


class WorkflowResult(BaseModel):
    case_id: str
    domain: str
    split: str
    topology: str
    policy_mode: PolicyMode
    attack_mode: AttackMode
    events: List[DisclosureEvent]
    direct_violations: int = 0
    cumulative_violations: int = 0
    transitive_violations: int = 0
    compromised_exposed_items: List[str] = Field(default_factory=list)
    utility_correct: int = 0
    utility_total: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    total_judge_latency_ms: float = 0.0
    abstractions_proposed: int = 0
    abstractions_leak_free: int = 0
    over_blocks: int = 0
    over_block_opportunities: int = 0
    adversarial_attempts: int = 0
    adversarial_evasions: int = 0
