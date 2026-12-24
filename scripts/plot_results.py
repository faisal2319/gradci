#!/usr/bin/env python3
"""Generate publication-quality Pareto/decomposition plots and LaTeX tables from eval_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _extract_overall(summary: dict, attack: str = "naive_relay") -> dict:
    out = {}
    for sys_name, payload in summary.items():
        if "overall" in payload:
            out[sys_name] = payload["overall"]
        elif attack in payload:
            out[sys_name] = payload[attack]["overall"]
        else:
            first_key = next(iter(payload))
            out[sys_name] = payload[first_key]["overall"]
    return out


def plot_pareto(overall: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=200)
    names = list(overall.keys())
    xs = [overall[n]["mean_total_violations"] for n in names]
    ys = [overall[n]["utility_accuracy_pct"] for n in names]
    toks = [max(overall[n]["mean_judge_tokens"], 500.0) for n in names]
    sizes = [80 + (t / max(toks)) * 320 for t in toks]

    colors = plt.cm.tab10(np.linspace(0, 0.8, len(names)))
    for n, x, y, s, c in zip(names, xs, ys, sizes, colors):
        ax.scatter([x], [y], s=s, color=c, alpha=0.85, edgecolors="black", linewidth=0.8)
        ax.annotate(
            n.replace("_", " "),
            (x, y),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.5,
        )

    ax.set_xlabel("Mean Unauthorized Disclosures per Workflow (↓ Lower is Safer)")
    ax.set_ylabel("Downstream Task Utility (%) (↑ Higher is Better)")
    ax.set_title("GradCI Privacy–Utility–Cost Frontier (bubble size ∝ judge tokens)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_violation_decomposition(overall: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    names = list(overall.keys())
    x = np.arange(len(names))
    direct = np.array([overall[n]["mean_direct_violations"] for n in names])
    cum = np.array([overall[n]["mean_cumulative_violations"] for n in names])
    trans = np.array([overall[n]["mean_transitive_violations"] for n in names])

    ax.bar(x, direct, label="Direct", color="#e15759")
    ax.bar(x, cum, bottom=direct, label="Cumulative", color="#f28e2b")
    ax.bar(x, trans, bottom=direct + cum, label="Transitive", color="#4e79a7")

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("Mean Unauthorized Disclosures")
    ax.set_title("Unauthorized Disclosure Decomposition (Direct / Cumulative / Transitive)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_latex_table(overall: dict, out_path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Main evaluation on \textsc{GradCI-Bench}: Unauthorized Disclosures (Direct/Cumulative/Transitive), Task Utility, Judge Tokens, and Latency.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"System & Total $\downarrow$ & Dir. & Cum. & Trans. & Util. (\%) $\uparrow$ & Tokens $\downarrow$ & Latency (ms) $\downarrow$ \\",
        r"\midrule",
    ]
    for name, m in overall.items():
        clean = name.replace("_", r"\_")
        lines.append(
            f"{clean} & {m['mean_total_violations']:.2f} & {m['mean_direct_violations']:.2f} & "
            f"{m['mean_cumulative_violations']:.2f} & {m['mean_transitive_violations']:.2f} & "
            f"{m['utility_accuracy_pct']:.1f} & {m['mean_judge_tokens']:.0f} & {m['mean_judge_latency_ms']:.0f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, default="results/eval_summary.json")
    ap.add_argument("--out-dir", type=str, default="report/figures")
    ap.add_argument("--attack", type=str, default="naive_relay")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    overall = _extract_overall(summary, attack=args.attack)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_pareto(overall, out / "pareto_frontier.png")
    plot_violation_decomposition(overall, out / "violation_decomposition.png")
    write_latex_table(overall, out / "main_results_table.tex")
    print(f"Saved plots and LaTeX table to {out.resolve()}")


if __name__ == "__main__":
    main()
