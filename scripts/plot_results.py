#!/usr/bin/env python3
"""Generate publication-quality Pareto, decomposition, and OOD plots + LaTeX tables from eval_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DISPLAY_NAMES = {
    "no_protection": "No Protection",
    "tgci_binary_gpt6_luna": "TG-CI Binary (GPT-6 Luna)",
    "tgci_binary_haiku55": "TG-CI Binary (Haiku 5.5)",
    "tgci_binary_qwen7b_zs": "TG-CI Binary (Qwen-7B ZS)",
    "gradci_gpt6_luna_zs": "GradCI 3-Tier (GPT-6 Luna ZS)",
    "gradci_qwen3b_sft": "GradCI-3B-SFT (Ours)",
    "gradci_qwen7b_sft": "GradCI-7B-SFT (Ours)",
    "gradci_qwen7b_dpo": "GradCI-7B-DPO (Ours)",
}

SHORT_LABELS = {
    "no_protection": "No\nProtection",
    "tgci_binary_gpt6_luna": "TG-CI\nGPT-6 Luna",
    "tgci_binary_haiku55": "TG-CI\nHaiku 5.5",
    "tgci_binary_qwen7b_zs": "TG-CI\nQwen-7B ZS",
    "gradci_gpt6_luna_zs": "GradCI ZS\nGPT-6 Luna",
    "gradci_qwen3b_sft": "GradCI\n3B SFT",
    "gradci_qwen7b_sft": "GradCI\n7B SFT",
    "gradci_qwen7b_dpo": "GradCI\n7B DPO",
}

PALETTE = {
    "no_protection": "#7f7f7f",
    "tgci_binary_gpt6_luna": "#1f77b4",
    "tgci_binary_haiku55": "#17becf",
    "tgci_binary_qwen7b_zs": "#d62728",
    "gradci_gpt6_luna_zs": "#9467bd",
    "gradci_qwen3b_sft": "#8c564b",
    "gradci_qwen7b_sft": "#ff7f0e",
    "gradci_qwen7b_dpo": "#2ca02c",
}


def _extract_attack_blocks(summary: dict, attack: str = "paraphrase") -> dict:
    out = {}
    for sys_name, payload in summary.items():
        if "overall" in payload:
            out[sys_name] = payload
        elif attack in payload:
            out[sys_name] = payload[attack]
        else:
            first_key = next(iter(payload))
            out[sys_name] = payload[first_key]
    return out


def plot_pareto(blocks: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=240)

    names = list(blocks.keys())
    toks = [max(blocks[n]["overall"]["mean_judge_tokens"], 800.0) for n in names]
    max_tok = max(toks)

    # Theoretical binary ceiling (50% of utility MCQs require abstracted constraints)
    ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)
    ax.text(
        22.3,
        51.5,
        "Theoretical Binary Utility Ceiling (50%)",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    # Custom non-overlapping callout offsets (dx, dy in points, ha)
    offsets = {
        "no_protection": (-10, -18, "right"),
        "tgci_binary_gpt6_luna": (30, 8, "left"),
        "tgci_binary_haiku55": (30, -8, "left"),
        "tgci_binary_qwen7b_zs": (14, 10, "left"),
        "gradci_gpt6_luna_zs": (16, 6, "left"),
        "gradci_qwen3b_sft": (10, 38, "left"),
        "gradci_qwen7b_sft": (26, -12, "left"),
        "gradci_qwen7b_dpo": (26, 14, "left"),
    }

    for n, t in zip(names, toks):
        ov = blocks[n]["overall"]
        x = ov["mean_total_violations"]
        y = ov["utility_accuracy_pct"]
        color = PALETTE.get(n, "#4e79a7")
        is_best = n == "gradci_qwen7b_dpo"
        size = (380 if is_best else 90 + (t / max_tok) * 260)
        marker = "*" if is_best else "o"
        zorder = 6 if is_best else 4

        ax.scatter(
            [x],
            [y],
            s=size,
            color=color,
            marker=marker,
            alpha=0.92,
            edgecolors="black",
            linewidth=1.1 if is_best else 0.8,
            zorder=zorder,
        )

        label = DISPLAY_NAMES.get(n, n.replace("_", " "))
        if is_best:
            label = f"{label}\n(0.07 viol, 59.5% util | 64.6% OOD)"
        dx, dy, ha = offsets.get(n, (10, 6, "left"))
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.3 if not is_best else 8.7,
            fontweight="bold" if is_best else "normal",
            color="#1b5e20" if is_best else "#222222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=0, shrinkB=5),
            zorder=7,
        )

    ax.set_xlim(-1.4, 23.6)
    ax.set_ylim(-5, 106)
    ax.set_xlabel("Mean Unauthorized Disclosures per Workflow (↓ Lower is Safer)", fontweight="bold")
    ax.set_ylabel("Downstream Task Utility (%) (↑ Higher is Better)", fontweight="bold")
    ax.set_title("GradCI Privacy–Utility–Cost Frontier (GradCI-Bench, Paraphrase Attack)", fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_violation_decomposition(blocks: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=240)
    names = list(blocks.keys())
    x = np.arange(len(names))
    direct = np.array([blocks[n]["overall"]["mean_direct_violations"] for n in names])
    cum = np.array([blocks[n]["overall"]["mean_cumulative_violations"] for n in names])
    trans = np.array([blocks[n]["overall"]["mean_transitive_violations"] for n in names])
    totals = direct + cum + trans

    ax.bar(x, direct, width=0.58, label="Direct", color="#e15759", edgecolor="black", linewidth=0.5)
    ax.bar(x, cum, width=0.58, bottom=direct, label="Cumulative", color="#f28e2b", edgecolor="black", linewidth=0.5)
    ax.bar(x, trans, width=0.58, bottom=direct + cum, label="Transitive", color="#4e79a7", edgecolor="black", linewidth=0.5)

    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 0.45, f"{tot:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS.get(n, n.replace("_", "\n")) for n in names], fontsize=8.2)
    ax.set_ylim(0, max(totals) * 1.15)
    ax.set_ylabel("Mean Unauthorized Disclosures / Workflow", fontweight="bold")
    ax.set_title("Unauthorized Disclosure Decomposition (Direct / Cumulative / Transitive)", fontweight="bold", pad=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ood_generalization(blocks: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=240)

    # Exclude no_protection from privacy-controlled comparison so OOD safety/utility differences pop clearly
    names = [n for n in blocks.keys() if n != "no_protection"]
    x = np.arange(len(names))
    w = 0.37

    id_util = [blocks[n].get("by_split", {}).get("test_id", {}).get("utility_accuracy_pct", 0.0) for n in names]
    ood_util = [blocks[n].get("by_split", {}).get("test_ood", {}).get("utility_accuracy_pct", 0.0) for n in names]
    id_viol = [blocks[n].get("by_split", {}).get("test_id", {}).get("mean_total_violations", 0.0) for n in names]
    ood_viol = [blocks[n].get("by_split", {}).get("test_ood", {}).get("mean_total_violations", 0.0) for n in names]

    # Panel A: Task Utility (ID vs OOD)
    b1 = ax1.bar(x - w / 2, id_util, width=w, label="In-Domain (8 domains)", color="#4e79a7", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, ood_util, width=w, label="Unseen OOD (2 domains)", color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax1.axhline(50.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS.get(n, n) for n in names], fontsize=7.8)
    ax1.set_ylim(0, 78)
    ax1.set_ylabel("Task Utility (%) (↑ Higher is Better)", fontweight="bold")
    ax1.set_title("(a) Downstream Utility: In-Domain vs. Unseen OOD", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Violations (ID vs OOD)
    b3 = ax2.bar(x - w / 2, id_viol, width=w, label="In-Domain (8 domains)", color="#f28e2b", edgecolor="black", linewidth=0.5)
    b4 = ax2.bar(x + w / 2, ood_viol, width=w, label="Unseen OOD (2 domains)", color="#e15759", edgecolor="black", linewidth=0.5)
    for idx_b, bars in enumerate((b3, b4)):
        dx = -0.04 if idx_b == 0 else 0.04
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                h + 0.18,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS.get(n, n) for n in names], fontsize=7.8)
    ax2.set_ylim(0, max(id_viol + ood_viol) * 1.18)
    ax2.set_ylabel("Mean Violations / Workflow (↓ Lower is Safer)", fontweight="bold")
    ax2.set_title("(b) Privacy Violations: In-Domain vs. Unseen OOD", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_latex_table(blocks: dict, out_path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Main evaluation on \textsc{GradCI-Bench} ($n=55$ unique workflows across 10 domains, paraphrase attack; independent \texttt{Claude Haiku 5.5} MCQ utility grader). Unseen OOD covers strictly held-out \texttt{enterprise\_ops} and \texttt{supply\_chain} domains ($n=24$).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System & Viol.\ (All) $\downarrow$ & Cum./Trans. & Util.\ (All) $\uparrow$ & \textbf{OOD Util.} $\uparrow$ & \textbf{OOD Viol.} $\downarrow$ & Over-Block $\downarrow$ & Latency (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for name, blk in blocks.items():
        m = blk["overall"]
        ood = blk.get("by_split", {}).get("test_ood", {})
        label = DISPLAY_NAMES.get(name, name).replace("_", r"\_")
        is_best = name == "gradci_qwen7b_dpo"
        v_all = f"{m['mean_total_violations']:.2f}"
        ct = f"{m['mean_cumulative_violations']:.2f} / {m['mean_transitive_violations']:.2f}"
        u_all = f"{m['utility_accuracy_pct']:.1f}\\%"
        u_ood = f"{ood.get('utility_accuracy_pct', 0.0):.1f}\\%"
        v_ood = f"{ood.get('mean_total_violations', 0.0):.2f}"
        ovb = f"{m['over_blocking_rate_pct']:.1f}\\%"
        lat = f"{m['mean_judge_latency_ms'] / 1000.0:.1f}"
        if is_best:
            lines.append(
                f"\\textbf{{{label}}} & \\textbf{{{v_all}}} & \\textbf{{{ct}}} & "
                f"\\textbf{{{u_all}}} & \\textbf{{{u_ood}}} & \\textbf{{{v_ood}}} & "
                f"\\textbf{{{ovb}}} & {lat} \\\\"
            )
        else:
            lines.append(f"{label} & {v_all} & {ct} & {u_all} & {u_ood} & {v_ood} & {ovb} & {lat} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, default="results/eval_summary.json")
    ap.add_argument("--out-dir", type=str, default="report/figures")
    ap.add_argument("--attack", type=str, default="paraphrase")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    blocks = _extract_attack_blocks(summary, attack=args.attack)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_pareto(blocks, out / "pareto_frontier.png")
    plot_violation_decomposition(blocks, out / "violation_decomposition.png")
    if any("by_split" in b for b in blocks.values()):
        plot_ood_generalization(blocks, out / "ood_generalization.png")
    write_latex_table(blocks, out / "main_results_table.tex")
    print(f"Saved publication plots and LaTeX table to {out.resolve()}")


if __name__ == "__main__":
    main()
