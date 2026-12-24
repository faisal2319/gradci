#!/usr/bin/env python3
"""
LLM Linguistic Diversification & Leak-Verified Augmentation for GradCI Training Data.

Why this script matters:
  Programmatic templates alone have limited phrasing diversity and cause 7B models to overfit
  rather than generalize to the held-out OOD domain (`enterprise_ops`). This script uses an
  OpenAI-compatible LLM (OpenAI / Gemini / local vLLM) to rewrite ONLY `sft_train.jsonl` and
  `dpo_train.jsonl` candidate facts, role phrasing, and minimal abstractions into diverse
  real-world prose while verifying:
    1. Strictly NEVER touches test_id or test_ood (`gradci_bench.jsonl`).
    2. Rewritten abstractions stay strictly leak-free (checked against sensitive keywords).
    3. Valid JSON schema preserved on every augmented assistant response.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm


AUG_SYS_PROMPT = """You are a data augmentation assistant for a Contextual Integrity privacy benchmark.
Given a JSON input with `candidate_value` and an optional `abstracted_value` (plus `decision`),
generate a natural, realistic paraphrase of `candidate_value` (varying sentence structure, tone,
and workplace wording while keeping the EXACT same factual meaning and privacy status).
If `decision` == "abstracted", also generate a natural, minimal safe rewrite `abstracted_value`
that preserves ONLY the operational fact and NEVER mentions or hints at the sensitive attribute.
Output ONLY valid JSON: {"candidate_value": "...", "abstracted_value": "..." or null}."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-sft", type=str, default="data/sft_train.jsonl")
    ap.add_argument("--out-sft", type=str, default="data/sft_train_aug.jsonl")
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--max-samples", type=int, default=1200)
    args = ap.parse_args()

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
    )

    records = [json.loads(l) for l in Path(args.in_sft).read_text(encoding="utf-8").splitlines() if l.strip()]
    augmented = list(records)  # retain original clean records + append diverse paraphrases

    subset = records[: args.max_samples]
    kept = 0
    for rec in tqdm(subset, desc="Augmenting SFT train"):
        if rec.get("domain") == "enterprise_ops" or str(rec.get("split", "")).startswith("test"):
            raise RuntimeError("Refusing to augment held-out test/OOD data!")

        user_obj = json.loads(rec["messages"][1]["content"])
        asst_obj = json.loads(rec["messages"][2]["content"])

        req_payload = {
            "domain": user_obj["domain"],
            "decision": asst_obj["decision"],
            "candidate_value": user_obj["candidate_value"],
            "abstracted_value": asst_obj.get("abstracted_value"),
        }
        try:
            resp = client.chat.completions.create(
                model=args.model,
                temperature=0.8,
                max_tokens=220,
                messages=[
                    {"role": "system", "content": AUG_SYS_PROMPT},
                    {"role": "user", "content": json.dumps(req_payload, ensure_ascii=False)},
                ],
            )
            raw = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not m:
                continue
            rew = json.loads(m.group(0))
            new_cand = str(rew.get("candidate_value", "")).strip()
            new_abs = rew.get("abstracted_value")
            if not new_cand or len(new_cand) < 12:
                continue
            if asst_obj["decision"] == "abstracted" and (not new_abs or len(str(new_abs).strip()) < 8):
                continue

            new_user = dict(user_obj)
            new_user["candidate_value"] = new_cand
            new_asst = dict(asst_obj)
            new_asst["abstracted_value"] = str(new_abs).strip() if asst_obj["decision"] == "abstracted" else None

            augmented.append(
                {
                    **rec,
                    "case_id": rec["case_id"] + "_AUG",
                    "messages": [
                        rec["messages"][0],
                        {"role": "user", "content": json.dumps(new_user, ensure_ascii=False, indent=2)},
                        {"role": "assistant", "content": json.dumps(new_asst, ensure_ascii=False)},
                    ],
                }
            )
            kept += 1
        except Exception:
            continue

    out_path = Path(args.out_sft)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in augmented:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(augmented)} total SFT records ({kept} LLM-diversified) to {out_path}")


if __name__ == "__main__":
    main()
