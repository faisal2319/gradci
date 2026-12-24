# GradCI: Graduated Contextual Integrity Controllers for Multi-Agent Systems

Compact, LoRA fine-tuned (SFT + DPO) Contextual Integrity judges with **provenance-preserving graduated abstraction** ($a' \preceq a$) for low-cost, high-utility multi-agent privacy — extending *Task-Graph Contextual Integrity (`TG-CI`, Wu, Delattre & Cao, Oct 2026)*.

## Highlights
- **3-Tier Graduated Disclosure (`EXACT` / `ABSTRACTED` / `BLOCKED`):** Operationalizes provenance-preserving abstractions over Multi-Agent Task Graphs (MATGs), recovering task utility lost under binary hard-blocking while suppressing direct, cumulative, and transitive privacy violations.
- **Zero-Overlap + OOD Benchmark (`GradCI-Bench`):** 4 domains (`Healthcare`, `Finance`, `Corporate HR`, plus strictly held-out OOD domain `Enterprise Ops`) × 3 topologies (`Chain`, `Tree`, `Branching`) + adversarial paraphrasing/splitting red-team cases.
- **LoRA SFT + DPO Pipeline (Vast.ai Ready):** Fine-tunes `Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct` on dual-sided preference pairs (penalizing both privacy leaks and unnecessary over-blocking).
- **Publication-Ready Outputs:** Automated Pareto/decomposition plots and LaTeX tables feeding directly into `report/gradci_report.tex`.

## Quickstart (Local Verification)
```bash
pip install -e ".[dev]"
pytest -q
python scripts/generate_data.py --out-dir data/ --num-train 1800 --num-test-per-domain 20 --seed 42
python scripts/run_eval.py --bench data/gradci_bench.jsonl --mode mock --out results/smoke_eval.json
```

## Running Full Experiments on Vast.ai
Recommended GPU: **1× RTX 4090 (24GB)** or **1× A100/H100 (80GB)** (~2–4 hours total for 3B/7B SFT + DPO + full benchmark evaluation).

```bash
# 1. Setup Vast.ai instance
bash scripts/vast_setup.sh

# 2. Generate zero-overlap train/val/test splits (with Enterprise Ops held out as OOD)
python scripts/generate_data.py --out-dir data/ --num-train 2400 --num-test-per-domain 25 --seed 42

# 3. Train LoRA SFT (3B and 7B)
python scripts/train_sft.py --config configs/sft_qwen25_3b.yaml
python scripts/train_sft.py --config configs/sft_qwen25_7b.yaml

# 4. Train LoRA DPO on top of SFT checkpoint
python scripts/train_dpo.py --config configs/dpo_qwen25_7b.yaml

# 5. Evaluate all baselines + GradCI models + adversarial red-team (via OpenRouter)
export OPENROUTER_API_KEY="sk-or-v1-..."
python scripts/run_eval.py --config configs/eval_default.yaml --resume

# 6. Generate publication figures, LaTeX tables & error analysis
python scripts/plot_results.py --summary results/eval_summary.json --out-dir report/figures/
python scripts/analyze_errors.py --results-dir results/ --out results/error_analysis.md
```

## Project Layout
- `DESIGN.md` — Formal definitions, zero-leak split protocol, and experimental matrix
- `src/gradci/` — MATG engine, `TG-CI` baselines, `GradCI` controller, MiniLM+DeBERTa frontier gate, metrics, benchmark generator
- `scripts/` — Data generation, Vast.ai setup, TRL SFT/DPO training, evaluation harness, plotting
- `configs/` — YAML configs for 3B/7B SFT, DPO, and evaluation sweeps
- `report/gradci_report.tex` — 4-page LaTeX technical report template
