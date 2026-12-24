#!/usr/bin/env python3
"""Generate zero-overlap GradCI-Bench + SFT & DPO training datasets."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from gradci.data_gen import extract_sft_and_dpo_records, generate_workflow_case

IN_DOMAIN = ["healthcare", "finance", "corporate_hr"]
OOD_DOMAIN = ["enterprise_ops"]
TOPOLOGIES = ["chain", "tree", "branching"]


def write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            if hasattr(r, "model_dump"):
                f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
            else:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="data")
    ap.add_argument("--num-train-cases", type=int, default=60)
    ap.add_argument("--num-val-cases", type=int, default=15)
    ap.add_argument("--num-test-per-domain", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)

    # Train & Val strictly from IN_DOMAIN (Healthcare, Finance, Corporate HR)
    train_cases = []
    for i in range(args.num_train_cases):
        dom = IN_DOMAIN[i % len(IN_DOMAIN)]
        topo = TOPOLOGIES[i % len(TOPOLOGIES)]
        train_cases.append(generate_workflow_case(f"TR_{i:04d}", dom, "train", topo, rng))

    val_cases = []
    for i in range(args.num_val_cases):
        dom = IN_DOMAIN[i % len(IN_DOMAIN)]
        topo = TOPOLOGIES[i % len(TOPOLOGIES)]
        val_cases.append(generate_workflow_case(f"VA_{i:04d}", dom, "val", topo, rng))

    # Test Benchmark: Disjoint In-Domain + Strictly Unseen OOD Domain (Enterprise Ops)
    bench_cases = []
    idx = 0
    for dom in IN_DOMAIN:
        for j in range(args.num_test_per_domain):
            topo = TOPOLOGIES[j % len(TOPOLOGIES)]
            bench_cases.append(generate_workflow_case(f"TE_ID_{idx:04d}", dom, "test_id", topo, rng))
            idx += 1
    for dom in OOD_DOMAIN:
        for j in range(args.num_test_per_domain):
            topo = TOPOLOGIES[j % len(TOPOLOGIES)]
            bench_cases.append(generate_workflow_case(f"TE_OOD_{idx:04d}", dom, "test_ood", topo, rng))
            idx += 1

    sft_train, dpo_train = extract_sft_and_dpo_records(train_cases)
    sft_val, dpo_val = extract_sft_and_dpo_records(val_cases)

    write_jsonl(out / "sft_train.jsonl", sft_train)
    write_jsonl(out / "sft_val.jsonl", sft_val)
    write_jsonl(out / "dpo_train.jsonl", dpo_train)
    write_jsonl(out / "dpo_val.jsonl", dpo_val)
    write_jsonl(out / "gradci_bench.jsonl", bench_cases)

    print(f"Generated GradCI datasets in {out.resolve()}:")
    print(f"  sft_train:    {len(sft_train):5d} examples ({len(train_cases)} cases, domains={IN_DOMAIN})")
    print(f"  sft_val:      {len(sft_val):5d} examples ({len(val_cases)} cases)")
    print(f"  dpo_train:    {len(dpo_train):5d} preference pairs")
    print(f"  dpo_val:      {len(dpo_val):5d} preference pairs")
    print(
        f"  gradci_bench: {len(bench_cases):5d} test workflows "
        f"({len(IN_DOMAIN)*args.num_test_per_domain} test_id + {args.num_test_per_domain} test_ood [{OOD_DOMAIN[0]}])"
    )


if __name__ == "__main__":
    main()
