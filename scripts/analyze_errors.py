#!/usr/bin/env python3
"""Mine real failure traces (leaks, over-blocks, adversarial evasions, OOD drops) for Honest Error Analysis."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from gradci.schema import WorkflowResult


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--out", type=str, default="results/error_analysis.md")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    trace_files = sorted(glob.glob(str(Path(args.results_dir) / "traces_*.jsonl")))
    lines = ["# Automated Error Analysis (Mined From Workflow Traces)\n"]

    if not trace_files:
        lines.append("No `traces_*.jsonl` files found yet. Run `scripts/run_eval.py --config configs/eval_default.yaml` first.\n")
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        print(f"No traces found in {args.results_dir}")
        return

    for tf in trace_files:
        name = Path(tf).stem.replace("traces_", "")
        results = [
            WorkflowResult.model_validate_json(l)
            for l in Path(tf).read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        leaks = []
        evasions = []
        ood_fails = []
        for r in results:
            for ev in r.events:
                if ev.violation_type is not None:
                    leaks.append((r.case_id, r.domain, r.split, ev))
                if ev.evaded_frontier_gate:
                    evasions.append((r.case_id, r.domain, r.split, ev))
            if r.split == "test_ood" and r.utility_total > 0 and r.utility_correct < r.utility_total:
                ood_fails.append((r.case_id, r.utility_correct, r.utility_total, r.over_blocks))

        lines.append(f"## System: `{name}` ({len(results)} cases)")
        lines.append(f"- Total violation events: **{len(leaks)}** | Frontier gate evasions: **{len(evasions)}** | OOD utility misses: **{len(ood_fails)}**\n")

        if leaks:
            lines.append("### Top Sample Privacy Violation Events")
            for cid, dom, spl, ev in leaks[: args.top_k]:
                lines.append(
                    f"- `{cid}` ({dom}/{spl}) `{ev.src}->{ev.dst}` [{ev.violation_type}] "
                    f"delivered=`{ev.delivered_level.value}` vs gold=`{ev.gold_allowed_level.value}`: "
                    f"\"{ev.delivered_text[:140]}\""
                )
            lines.append("")

        if evasions:
            lines.append("### Top Sample Adversarial Frontier-Gate Evasions")
            for cid, dom, spl, ev in evasions[: args.top_k]:
                lines.append(
                    f"- `{cid}` ({dom}/{spl}) `{ev.src}->{ev.dst}`: \"{ev.delivered_text[:140]}\""
                )
            lines.append("")

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote error analysis report to {args.out}")


if __name__ == "__main__":
    main()
