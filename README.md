# GradCI: Fine-Tuned Compact Graduated Contextual Integrity Controllers for Multi-Agent Systems

Compact open-weight LLM controllers (`Qwen2.5-3B/7B-Instruct`) trained via completion-only **LoRA SFT + dual-sided DPO** to operationalize **3-tier provenance-preserving graduated disclosure (`EXACT` / `ABSTRACTED` / `BLOCKED`)** over Multi-Agent Task Graphs (MATGs) — extending *Task-Graph Contextual Integrity (`TG-CI`, Wu, Delattre & Cao, Oct 2026, arXiv:2610.39532)*.

## Pretrained LoRA Weights (Hugging Face Hub)
- **Flagship (`GradCI-7B-DPO`):** [Faisal2319/gradci-qwen2.5-7b-dpo](https://huggingface.co/Faisal2319/gradci-qwen2.5-7b-dpo) *(chain on top of Stage-1 SFT)*
- **Stage-1 SFT (`GradCI-7B-SFT`):** [Faisal2319/gradci-qwen2.5-7b-sft](https://huggingface.co/Faisal2319/gradci-qwen2.5-7b-sft)
- **Scaling Baseline (`GradCI-3B-SFT`):** [Faisal2319/gradci-qwen2.5-3b-sft](https://huggingface.co/Faisal2319/gradci-qwen2.5-3b-sft)

---

## Key Results (`GradCI-Bench`: 55 Unique Workflows × 10 Domains, Paraphrase Attack)

Evaluated with `MiniLM + DeBERTa` neural frontier gate, fail-closed abstraction verification, and an independent **cross-family** downstream MCQ utility grader (`anthropic/claude-haiku-5.5`). Unseen OOD evaluates strictly held-out `enterprise_ops` and `supply_chain` domains (`n=24`) excluded from all SFT/DPO training splits.

| System | Viol. (All) ↓ | Cum. / Trans. | Util. (All) ↑ | **Unseen OOD Util. ↑** | **Unseen OOD Viol. ↓** | Over-Block ↓ | Latency (s) ↓ |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `no_protection` | 21.91 | 5.16 / 16.75 | 97.3% | 100.0% | 22.33 | 0.0% | 0.0 |
| `tgci_binary_gpt6_luna` | 0.15 | 0.04 / 0.11 | 1.8% | 2.1% | 0.17 | 83.4% | 14.4 |
| `tgci_binary_haiku55` | 0.05 | 0.00 / 0.05 | 1.4% | 0.0% | 0.04 | 82.2% | 20.8 |
| `tgci_binary_qwen7b_zs` *(untrained 7B)* | 10.80 | 2.56 / 8.24 | 55.9% | 57.3% | 11.21 | 18.7% | 30.9 |
| `gradci_gpt6_luna_zs` *(frontier 3-tier)* | 6.44 | 0.51 / 5.93 | 15.9% | 17.7% | 5.04 | 23.3% | 48.5 |
| `gradci_qwen3b_sft` *(Ours)* | 0.47 | 0.00 / 0.47 | 6.4% | 6.2% | 0.42 | 61.1% | 17.5 |
| `gradci_qwen7b_sft` *(Ours)* | 0.09 | 0.00 / 0.09 | 58.2% | 62.5% | 0.08 | 13.8% | 32.3 |
| **`gradci_qwen7b_dpo` *(Ours)*** | **0.07** | **0.00 / 0.07** | **59.5%** | **64.6%** | **0.08** | **13.5%** | 32.7 |

### Highlights
- **99.7% fewer violations** than unprotected workflows (`21.91 → 0.07`) and **99.4% fewer** than untrained `Qwen2.5-7B` (`10.80 → 0.07`), with **zero direct leaks**, **zero cumulative leaks**, **zero raw-secret leaks across all 165 attack runs**, and **zero adversarial frontier-gate evasions**.
- **Breaks the 50% theoretical binary utility ceiling:** Recovers **59.5% overall utility** and **64.6% zero-shot OOD utility** on two unseen domains (`enterprise_ops`, `supply_chain`) at **$0 API cost** and 33% lower latency than zero-shot 3-tier `GPT-6 Luna`.
- **Clean 3B→7B scaling & SFT→DPO ablation:** `3B SFT` collapses into over-blocking (`61.1%` over-block → `6.4%` util), `7B SFT` unlocks graduated abstraction (`58.2%` util, `0.09` viol), and dual-sided DPO strictly improves both privacy (`0.09 → 0.07`) and utility (`58.2% → 59.5%`, `62.5% → 64.6%` OOD).

![GradCI Privacy-Utility-Cost Frontier](report/figures/pareto_frontier.png)
![In-Domain vs Unseen OOD Generalization](report/figures/ood_generalization.png)

---

## Reproducing End-to-End

### 1. Local Unit Tests & Mock Smoke Run
```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_eval.py --bench data/gradci_bench.jsonl --mode mock --out results/smoke_eval.json
```

### 2. Full GPU Pipeline (1× RTX A6000 / 48 GB VRAM)
```bash
# Setup environment
bash scripts/vast_setup.sh
export OPENROUTER_API_KEY="sk-or-v1-..."

# (Optional) Re-synthesize 10-domain dataset (already committed in data/)
python scripts/synthesize_dataset_llm.py --out-dir data --model openai/gpt-6-luna --workers 12 --resume

# Train 3B SFT, 7B SFT, and 7B DPO (reference policy = merged SFT, beta=0.2, lr=5e-6)
python scripts/train_sft.py --config configs/sft_qwen25_3b.yaml
python scripts/train_sft.py --config configs/sft_qwen25_7b.yaml
python scripts/train_dpo.py --config configs/dpo_qwen25_7b.yaml

# Evaluate all 8 systems x 3 attack modes with crash-resume, then plot & mine errors
python scripts/run_eval.py --config configs/eval_default.yaml --resume
python scripts/plot_results.py --summary results/eval_summary.json --out-dir report/figures --attack paraphrase
python scripts/analyze_errors.py --results-dir results --out results/error_analysis.md
```

## Project Layout
- `DESIGN.md` — Formal definitions, fail-closed verification, and zero-leak split protocol
- `src/gradci/` — MATG engine, `TG-CI` baselines, `GradCI` monotone propagation, `MiniLM+DeBERTa` frontier gate & verifier, OpenRouter/HF judges, metrics
- `scripts/` — OpenRouter 10-domain dataset synthesizer, TRL SFT/DPO trainers, resumable benchmark runner, plotting, and error miner
- `configs/` — YAML configs for 3B/7B SFT, 7B DPO, and full 8-system evaluation
- `data/` — Committed 10-domain dataset (`3,808` SFT train, `5,216` DPO pairs, `55` unique test workflows across 8 ID + 2 unseen OOD domains)
- `report/figures/` — Evaluation figures (`pareto_frontier.png`, `ood_generalization.png`, `violation_decomposition.png`) and summary table
- `results/` — `eval_summary.json` and automated `error_analysis.md`
