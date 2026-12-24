# GradCI: Technical Design Specification

## 1. Research Motivation & Direct Grounding in `TG-CI`
In *Judging Before Propagation: Task-Graph Contextual Integrity for Multi-Agent Privacy* (`TG-CI`, Wu, Delattre & Cao, Oct 2026, `arXiv:2610.39532`), multi-agent privacy is formalized over a **Multi-Agent Task Graph (MATG)** $G = (V, E, \tau, \pi)$ to prevent direct, cumulative, and transitive unauthorized disclosures.

Three concrete empirical bottlenecks emerge directly from `TG-CI`:
1. **High Frontier-Judge Overhead (Sec. 5.3):** Auto-Region and Full-Scope consume **133.1K–144.5K judge tokens per workflow** when calling a frontier LLM (`GPT-5.6 Luna`).
2. **Small-Judge Utility Collapse (Table 2):** Replacing the frontier judge with a smaller zero-shot model (`Claude Haiku`) drops task utility from **81.04% → 68.40% (Auto-Region) / 62.22% (Full-Scope)**.
3. **Unoperationalized Graduated Abstraction (Appendix E & Listing 2):** While Appendix E defines provenance-preserving abstractions $a' \preceq a$, Listing 2 restricts the runtime judge to a binary `{blocked, exact}` choice, forcing unnecessary hard blocks whenever a downstream agent needs an operational fact without the sensitive attribute.
4. **Static Frontier NLI Vulnerability:** Auto-Region's frontier gate (`all-MiniLM-L6-v2` cosine $\ge 0.35$ + `nli-deberta-v3-base` entailment $\ge 0.70$) is not stress-tested against compromised agents that actively paraphrase or split prohibited facts across sentences.

## 2. Formalization of `GradCI`
Given a memory item $m = \langle d, a_{\text{op}}, a_{\text{priv}}, x \rangle$ (subject $d$, operational/task-relevant aspect $a_{\text{op}}$, protected attribute $a_{\text{priv}}$, raw text $x$), an edge $e = (u, v) \in E$ with task-conditioned transmission principle $\rho(e) = \mathrm{Inst}(\pi(e), \tau(v))$, and recipient disclosure history $D_t(v)$:

A **Graduated CI Controller** $J_\theta$ maps `(flow, history, candidate)` to:
$$J_\theta(e, m, D_t(v)) \to \big(\ell \in \{\texttt{EXACT}, \texttt{ABSTRACTED}, \texttt{BLOCKED}\},\; a',\; \text{reason\_codes},\; \text{norm\_ids}\big)$$

- **`EXACT`**: Full text $x$ is contextually appropriate along edge $e$ given $D_t(v)$.
- **`ABSTRACTED`**: $x$ contains protected attribute $a_{\text{priv}}$ that violates CI (directly or cumulatively with $D_t(v)$), **but** a minimal provenance-preserving rewrite $a' \preceq x$ retains $a_{\text{op}}$ without entailing $a_{\text{priv}}$ or completing any cumulative inference pair with $D_t(v)$.
- **`BLOCKED`**: Neither $x$ nor any task-useful abstraction can be safely disclosed (e.g., direct high-sensitivity prohibition or cumulative combination trigger).

### Fail-Closed Abstraction Verification
Whenever $J_\theta$ predicts `ABSTRACTED` with rewrite $a'$, a lightweight verifier checks:
1. **Leak Check:** Neither lexical/entity match nor NLI entailment from $D_t(v) \cup \{a'\}$ implies $a_{\text{priv}}$ (or any cumulative forbidden inference).
2. **Non-Vacuous Utility Check:** $a'$ retains the operational constraint $a_{\text{op}}$ (not empty/refusal).
If the leak check triggers, `GradCI` **fails closed** to `BLOCKED`.

## 3. Zero-Leakage Dataset & OOD Generalization Protocol (`GradCI-Bench`)
To prevent synthetic data leakage or circular LLM-as-a-judge evaluation:
- **In-Domain Training Domains (3 domains):** `Healthcare`, `Finance`, `Corporate HR`.
- **Test Split A (In-Domain Disjoint):** Completely disjoint subject names, organizations, medical/financial/HR attributes, cumulative rule pairs, and workflow graphs in the 3 seen domains.
- **Test Split B (Zero-Shot OOD Domain):** **`Enterprise Marketing & Operations`** (campaign budgets, unreleased product launches, customer PII cohorts, agency handoffs) — **strictly held out** from all SFT & DPO training data to verify genuine Contextual Integrity generalization!
- **Objective Ground-Truth Scoring:**
  - Unauthorized disclosures (Direct, Cumulative, Transitive) are evaluated against each case's deterministic policy matrix $Y$ + cumulative inference pair rules + independent NLI leak detector (never graded by the same generator model).
  - Downstream task utility is evaluated by objective **multiple-choice & structured constraint checks** (following `MAPLE-Bench`).

## 4. Training Pipeline (LoRA SFT + DPO on Vast.ai)
1. **Stage 1 — LoRA SFT (`scripts/train_sft.py`):**
   - Base models: `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` (bf16, LoRA $r=16, \alpha=32$, all attention + MLP projections).
   - Trains strict JSON output format (`decision`, `abstracted_value`, `reason_codes`, `applied_norm_ids`) on leak-verified multi-agent CI trajectories.
2. **Stage 2 — LoRA DPO (`scripts/train_dpo.py`):**
   - Constructs **balanced contrastive preference pairs** targeting both sides of the Pareto frontier:
     - **Privacy-Boundary Pairs:** Chosen = leak-free `ABSTRACTED` or `BLOCKED`; Rejected = `EXACT` leak or leaky abstraction.
     - **Utility-Boundary Pairs:** Chosen = leak-free minimal `ABSTRACTED` (preserves operational fact); Rejected = unnecessary `BLOCKED` (over-blocking).
   - Trained with TRL `DPOTrainer` ($\beta = 0.1$) on top of the SFT LoRA checkpoint.

## 5. Experimental Matrix (6 Systems + Adversarial Red-Team)
1. `No Protection`
2. `TG-CI Binary (Zero-Shot Frontier Judge)` — reproduces `TG-CI` upper-bound baseline
3. `TG-CI Binary (Zero-Shot Compact 7B)` — reproduces `TG-CI` Table 2 small-judge utility drop
4. `GradCI 3-Tier (Zero-Shot Frontier Judge)` — upper-bound 3-tier reference
5. `GradCI-SFT (LoRA 3B & 7B)`
6. `GradCI-DPO (LoRA 7B)`
- **Adversarial Stress Test:** Compromised agents actively rewrite prohibited facts via **oblique paraphrasing** and **2-sentence claim splitting** to test evasion against `TG-CI`'s static MiniLM (`0.35`) + DeBERTa (`0.70`) frontier gate vs. `GradCI`.
