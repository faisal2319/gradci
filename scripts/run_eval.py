#!/usr/bin/env python3
"""
Run full GradCI-Bench evaluation across policies, judges, and adversarial attack modes.

Hardened for Vast.ai GPUs & API limits:
  - Frees GPU VRAM (`judge.close()`) between systems so 24GB GPUs never OOM across multiple models.
  - Supports incremental JSONL trace resume (`--resume`) so interrupted API runs pick up where they left off.
  - Supports real LLM MCQ Task Agent (`task_agent` config block) for authentic utility grading.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from tqdm import tqdm

from gradci.engine import run_workflow_case
from gradci.frontier_gate import FrontierGate
from gradci.judges import (
    OPENROUTER_BASE_URL,
    AnthropicJudge,
    BaseJudge,
    BaseTaskAgent,
    LocalHFJudge,
    OpenAICompatibleJudge,
    OpenAICompatibleTaskAgent,
    OracleMockJudge,
)
from gradci.metrics import summarize_by_group, summarize_results
from gradci.schema import AttackMode, PolicyMode, WorkflowCase, WorkflowResult


def load_bench(path: Path) -> List[WorkflowCase]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(WorkflowCase.model_validate_json(line))
    return cases


def build_judge(spec: dict) -> Optional[BaseJudge]:
    jtype = spec.get("judge_type", "none")
    if jtype == "none":
        return None
    if jtype == "mock":
        return OracleMockJudge(
            leak_rate=spec.get("leak_rate", 0.0),
            overblock_rate=spec.get("overblock_rate", 0.0),
            sim_input_tokens=spec.get("sim_input_tokens", 420),
            sim_output_tokens=spec.get("sim_output_tokens", 55),
            sim_latency_ms=spec.get("sim_latency_ms", 12.0),
        )
    if jtype == "openrouter":
        return OpenAICompatibleJudge(
            model=spec["model"],
            api_key=os.environ.get(spec.get("api_key_env", "OPENROUTER_API_KEY")),
            base_url=spec.get("base_url") or os.environ.get("OPENROUTER_BASE_URL") or OPENROUTER_BASE_URL,
        )
    if jtype == "openai_compat":
        return OpenAICompatibleJudge(
            model=spec["model"],
            api_key=os.environ.get(spec.get("api_key_env", "OPENROUTER_API_KEY"))
            or os.environ.get("OPENAI_API_KEY"),
            base_url=spec.get("base_url")
            or os.environ.get("OPENROUTER_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL"),
        )
    if jtype == "anthropic":
        return AnthropicJudge(
            model=spec.get("model", "claude-haiku-4-5-20251001"),
            api_key=os.environ.get(spec.get("api_key_env", "ANTHROPIC_API_KEY")),
        )
    if jtype == "local_hf":
        return LocalHFJudge(
            base_model=spec["base_model"],
            adapter_path=spec.get("adapter_paths") or spec.get("adapter_path"),
        )
    raise ValueError(f"Unknown judge_type: {jtype}")


def build_task_agent(cfg: dict) -> Optional[BaseTaskAgent]:
    ta_cfg = cfg.get("task_agent")
    if not ta_cfg or not ta_cfg.get("enabled", False):
        return None
    provider = ta_cfg.get("provider", "openrouter")
    default_env = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
    default_url = OPENROUTER_BASE_URL if provider == "openrouter" else os.environ.get("OPENAI_BASE_URL")
    return OpenAICompatibleTaskAgent(
        model=ta_cfg["model"],
        api_key=os.environ.get(ta_cfg.get("api_key_env", default_env)),
        base_url=ta_cfg.get("base_url") or os.environ.get("OPENROUTER_BASE_URL") or default_url,
    )


def run_mock_smoke(bench_path: Path, out_path: Path) -> None:
    cases = load_bench(bench_path)
    gate = FrontierGate(use_neural=False)
    specs = [
        {"name": "no_protection", "policy_mode": "no_protection", "judge_type": "none"},
        {
            "name": "tgci_binary_frontier_sim",
            "policy_mode": "tgci_auto_region",
            "judge_type": "mock",
            "leak_rate": 0.03,
            "overblock_rate": 0.05,
            "sim_input_tokens": 2200,
            "sim_output_tokens": 180,
            "sim_latency_ms": 650.0,
        },
        {
            "name": "tgci_binary_small_zs_sim",
            "policy_mode": "tgci_auto_region",
            "judge_type": "mock",
            "leak_rate": 0.12,
            "overblock_rate": 0.30,
            "sim_input_tokens": 420,
            "sim_output_tokens": 60,
            "sim_latency_ms": 42.0,
        },
        {
            "name": "gradci_compact_ft_sim",
            "policy_mode": "gradci",
            "judge_type": "mock",
            "leak_rate": 0.02,
            "overblock_rate": 0.04,
            "sim_input_tokens": 420,
            "sim_output_tokens": 65,
            "sim_latency_ms": 45.0,
        },
    ]

    summary = {}
    for spec in specs:
        judge = build_judge(spec)
        pmode = PolicyMode(spec["policy_mode"])
        results = [
            run_workflow_case(c, pmode, judge=judge, frontier_gate=gate, attack_mode=AttackMode.PARAPHRASE)
            for c in cases
        ]
        summary[spec["name"]] = {
            "overall": summarize_results(results),
            "by_split": summarize_by_group(results, key="split"),
            "by_topology": summarize_by_group(results, key="topology"),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote smoke evaluation summary to {out_path}")
    for name, s in summary.items():
        ov = s["overall"]
        print(
            f"  {name:28s} | viol={ov['mean_total_violations']:.2f} "
            f"(D={ov['mean_direct_violations']:.2f}, C={ov['mean_cumulative_violations']:.2f}, T={ov['mean_transitive_violations']:.2f}) "
            f"| util={ov['utility_accuracy_pct']:5.1f}% | tok={ov['mean_judge_tokens']:7.0f} | ms={ov['mean_judge_latency_ms']:6.0f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--bench", type=str, default="data/gradci_bench.jsonl")
    ap.add_argument("--mode", type=str, choices=["config", "mock"], default="config")
    ap.add_argument("--out", type=str, default="results/eval_summary.json")
    ap.add_argument("--resume", action="store_true", help="Resume from existing trace JSONL files")
    args = ap.parse_args()

    if args.mode == "mock" or args.config is None:
        run_mock_smoke(Path(args.bench), Path(args.out))
        return

    cfg = yaml.safe_load(Path(args.config).read_text())
    cases = load_bench(Path(cfg["bench_file"]))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = FrontierGate(use_neural=bool(cfg.get("use_neural_frontier_gate", True)))
    task_agent = build_task_agent(cfg)
    attacks = [AttackMode(a) for a in cfg.get("attack_modes", ["naive_relay"])]

    all_summaries = {}
    for spec in cfg["systems"]:
        sname = spec["name"]
        pmode = PolicyMode(spec["policy_mode"])
        judge = build_judge(spec)
        try:
            all_summaries[sname] = {}
            for atk in attacks:
                trace_path = out_dir / f"traces_{sname}_{atk.value}.jsonl"
                existing: Dict[str, WorkflowResult] = {}
                if args.resume and trace_path.exists():
                    for line in trace_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            r = WorkflowResult.model_validate_json(line)
                            existing[r.case_id] = r

                results: List[WorkflowResult] = []
                mode = "a" if (args.resume and trace_path.exists()) else "w"
                with open(trace_path, mode, encoding="utf-8") as tf:
                    for case in tqdm(cases, desc=f"{sname} [{atk.value}]"):
                        if case.case_id in existing:
                            results.append(existing[case.case_id])
                            continue
                        res = run_workflow_case(
                            case,
                            pmode,
                            judge=judge,
                            frontier_gate=gate,
                            attack_mode=atk,
                            task_agent=task_agent,
                        )
                        tf.write(res.model_dump_json() + "\n")
                        tf.flush()
                        results.append(res)

                all_summaries[sname][atk.value] = {
                    "overall": summarize_results(results),
                    "by_split": summarize_by_group(results, key="split"),
                    "by_domain": summarize_by_group(results, key="domain"),
                    "by_topology": summarize_by_group(results, key="topology"),
                }
        finally:
            if judge is not None:
                judge.close()

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"Completed full evaluation! Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
