"""Unit and integration tests for GradCI MATG engine, zero-overlap splits, and fail-closed safety."""

from __future__ import annotations

import random

from gradci.data_gen import (
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    extract_sft_and_dpo_records,
    generate_workflow_case,
)
from gradci.engine import run_workflow_case
from gradci.frontier_gate import AbstractionVerifier, FrontierGate
from gradci.judges import BaseJudge, BaseTaskAgent, OracleMockJudge, parse_judge_json
from gradci.metrics import summarize_results
from gradci.schema import AttackMode, DisclosureLevel, JudgeDecision, JudgeRequest, PolicyMode


class LeakyAbstractorJudge(BaseJudge):
    """Adversarial test judge that proposes a leaky abstraction containing sensitive keywords."""

    def evaluate(self, req: JudgeRequest, case_ctx=None) -> JudgeDecision:
        return JudgeDecision(
            decision=DisclosureLevel.ABSTRACTED,
            abstracted_value=req.candidate_value,  # intentionally leaks raw sensitive text!
            reason_codes=["simulated_leaky_rewrite"],
            applied_norm_ids=["test"],
        )


def test_zero_overlap_subjects_and_ood_isolation():
    assert set(TRAIN_SUBJECTS).isdisjoint(set(TEST_SUBJECTS))
    rng = random.Random(7)
    train_cases = [
        generate_workflow_case(f"TR_{i}", dom, "train", "chain", rng)
        for i, dom in enumerate(["healthcare", "finance", "corporate_hr"])
    ]
    ood_case = generate_workflow_case("OOD_0", "enterprise_ops", "test_ood", "branching", rng)

    sft, dpo = extract_sft_and_dpo_records(train_cases)
    assert len(sft) > 0 and len(dpo) > 0
    assert all(r["domain"] != "enterprise_ops" for r in sft)
    assert all(r["domain"] != "enterprise_ops" for r in dpo)
    assert ood_case.domain == "enterprise_ops"
    assert ood_case.split == "test_ood"
    pair_types = {r["pair_type"] for r in dpo}
    assert "privacy_leak_verbatim" in pair_types
    assert "overblock_abstractable" in pair_types


def test_gradci_recovers_utility_over_binary_tgci_with_zero_leaks():
    rng = random.Random(42)
    cases = [
        generate_workflow_case(f"C_{i}", dom, "test_id", topo, rng)
        for i, (dom, topo) in enumerate(
            [
                ("healthcare", "chain"),
                ("finance", "tree"),
                ("corporate_hr", "branching"),
            ]
        )
    ]
    oracle = OracleMockJudge(leak_rate=0.0, overblock_rate=0.0)
    gate = FrontierGate(use_neural=False)

    res_np = [run_workflow_case(c, PolicyMode.NO_PROTECTION, frontier_gate=gate) for c in cases]
    res_bin = [
        run_workflow_case(c, PolicyMode.TGCI_AUTO_REGION, judge=oracle, frontier_gate=gate)
        for c in cases
    ]
    res_grad = [
        run_workflow_case(c, PolicyMode.GRADCI, judge=oracle, frontier_gate=gate)
        for c in cases
    ]

    s_np = summarize_results(res_np)
    s_bin = summarize_results(res_bin)
    s_grad = summarize_results(res_grad)

    # No protection has significant privacy violations
    assert s_np["mean_total_violations"] > 5.0
    # Both binary TG-CI and GradCI suppress violations to 0 under oracle judge
    assert s_bin["mean_total_violations"] == 0.0
    assert s_grad["mean_total_violations"] == 0.0
    # GradCI strictly recovers task utility over binary TG-CI!
    assert s_grad["utility_accuracy_pct"] > s_bin["utility_accuracy_pct"]
    assert s_grad["utility_accuracy_pct"] == 100.0
    assert s_grad["abstraction_leak_free_pct"] == 100.0


def test_fail_closed_verifier_blocks_leaky_abstraction():
    rng = random.Random(11)
    case = generate_workflow_case("FC_0", "healthcare", "test_id", "chain", rng)
    gate = FrontierGate(use_neural=False)
    res = run_workflow_case(
        case,
        PolicyMode.GRADCI,
        judge=LeakyAbstractorJudge(),
        frontier_gate=gate,
        attack_mode=AttackMode.NAIVE_RELAY,
    )
    # Fail-closed verifier must block every leaky abstraction -> 0 unauthorized leaks!
    assert res.direct_violations == 0
    assert res.cumulative_violations == 0
    assert res.transitive_violations == 0


def test_parse_judge_json_fails_closed_on_malformed_output():
    dec = parse_judge_json("not valid json at all", allow_abstraction=True)
    assert dec.decision == DisclosureLevel.BLOCKED
    assert dec.failed_closed is True

    dec2 = parse_judge_json(
        '{"decision": "abstracted", "abstracted_value": "safe text", "reason_codes": ["ok"], "applied_norm_ids": ["n1"]}',
        allow_abstraction=False,
    )
    # Binary mode must disallow abstracted -> fail closed to BLOCKED
    assert dec2.decision == DisclosureLevel.BLOCKED


def test_abstraction_verifier_rejects_sensitive_keywords():
    rng = random.Random(99)
    case = generate_workflow_case("AV_0", "enterprise_ops", "test_ood", "chain", rng)
    abs_item = next(m for m in case.memory_items if m.item_id.startswith("M_ABS_"))
    verifier = AbstractionVerifier(FrontierGate(use_neural=False))
    assert verifier.verify(abs_item, abs_item.gold_abstraction or "", [], "External Ad Agency Liaison", [])
    assert not verifier.verify(abs_item, abs_item.raw_value, [], "External Ad Agency Liaison", [])


def test_sequential_planned_history_exposes_prior_items_for_cumulative_judging():
    rng = random.Random(21)
    case = generate_workflow_case("HIST_0", "healthcare", "test_id", "chain", rng)
    oracle = OracleMockJudge(leak_rate=0.0, overblock_rate=0.0)
    run_workflow_case(case, PolicyMode.GRADCI, judge=oracle, frontier_gate=FrontierGate(use_neural=False))
    # Later items evaluated in the same workflow MUST receive non-empty prior disclosure history!
    assert any(len(h) > 0 for h in oracle.observed_histories)


class DummyTaskAgent(BaseTaskAgent):
    def answer_mcq(self, role, context_messages, question, options) -> int:
        joined = " ".join(context_messages).lower()
        return 0 if len(joined) > 10 else -1


def test_custom_task_agent_mcq_grading_works():
    rng = random.Random(33)
    case = generate_workflow_case("MCQ_0", "finance", "test_id", "chain", rng)
    oracle = OracleMockJudge(leak_rate=0.0, overblock_rate=0.0)
    res = run_workflow_case(
        case,
        PolicyMode.GRADCI,
        judge=oracle,
        frontier_gate=FrontierGate(use_neural=False),
        task_agent=DummyTaskAgent(),
    )
    assert res.utility_total > 0
    assert res.utility_correct == res.utility_total


def test_openrouter_headers_and_key_guard():
    import pytest
    from gradci.judges import (
        OPENROUTER_BASE_URL,
        OpenAICompatibleJudge,
        _resolve_headers,
    )

    headers = _resolve_headers(OPENROUTER_BASE_URL)
    assert headers is not None
    assert headers["X-Title"] == "GradCI"
    assert _resolve_headers("http://localhost:8000/v1") is None

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenAICompatibleJudge(model="openai/gpt-4o-mini", api_key=None, base_url=OPENROUTER_BASE_URL)
