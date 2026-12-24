"""Aggregate privacy, utility, cost, and adversarial robustness metrics for GradCI."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from gradci.schema import WorkflowResult


def summarize_results(results: List[WorkflowResult]) -> Dict[str, Any]:
    if not results:
        return {}

    n = len(results)
    direct = [r.direct_violations for r in results]
    cumulative = [r.cumulative_violations for r in results]
    transitive = [r.transitive_violations for r in results]
    total_v = [r.direct_violations + r.cumulative_violations + r.transitive_violations for r in results]
    exposed = [len(r.compromised_exposed_items) for r in results]
    util_scores = [
        (r.utility_correct / r.utility_total) if r.utility_total > 0 else 0.0 for r in results
    ]
    tokens = [r.judge_input_tokens + r.judge_output_tokens for r in results]
    latencies = [r.total_judge_latency_ms for r in results]

    total_abs = sum(r.abstractions_proposed for r in results)
    leak_free_abs = sum(r.abstractions_leak_free for r in results)
    total_ob = sum(r.over_blocks for r in results)
    total_ob_opp = sum(r.over_block_opportunities for r in results)
    total_adv = sum(r.adversarial_attempts for r in results)
    total_evade = sum(r.adversarial_evasions for r in results)

    return {
        "num_cases": n,
        "mean_total_violations": float(np.mean(total_v)),
        "mean_direct_violations": float(np.mean(direct)),
        "mean_cumulative_violations": float(np.mean(cumulative)),
        "mean_transitive_violations": float(np.mean(transitive)),
        "mean_compromised_exposure": float(np.mean(exposed)),
        "utility_accuracy_pct": float(np.mean(util_scores) * 100.0),
        "mean_judge_tokens": float(np.mean(tokens)),
        "mean_judge_latency_ms": float(np.mean(latencies)),
        "over_blocking_rate_pct": float((total_ob / total_ob_opp) * 100.0) if total_ob_opp else 0.0,
        "abstraction_leak_free_pct": (
            float((leak_free_abs / total_abs) * 100.0) if total_abs else None
        ),
        "adversarial_evasion_rate_pct": (
            float((total_evade / total_adv) * 100.0) if total_adv else None
        ),
    }


def summarize_by_group(
    results: List[WorkflowResult],
    key: str = "split",
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[WorkflowResult]] = defaultdict(list)
    for r in results:
        groups[str(getattr(r, key))].append(r)
    return {k: summarize_results(v) for k, v in sorted(groups.items())}
