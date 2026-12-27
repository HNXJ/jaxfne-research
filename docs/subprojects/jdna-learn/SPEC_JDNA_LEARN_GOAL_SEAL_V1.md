# `jdna-learn` — Perfect Goal Seal Specification (`>= 96/100` Balanced Tri-Model Qualification)

- **Version:** `v1.0` (canonical goal-seal contract; pure specification, no held confirmation runs executed)
- **Date:** `2026-12-26`
- **Repository:** `HNXJ/jaxfne-research` (Series `S8`, `manifests/series_catalog.json`)
- **Baseline:** `jaxfne-research@dev@e7dd9387` (`jdna-learn` Stages 0–4 sealed at `b536c6bd`)
- **Execution Authority:** `jaxfne==0.5.19` (`jdna_learn_cascade_v1`) + frozen local open-weight LLM runtime (dual-host compatible: `vlix` PyTorch/JAX on RTX A4000 `<= 12 GB` VRAM via `suite_lock.py`, and `vmac` `dmlx` / MLX white-box hooks)
- **Split Hygiene:** disjoint `DEV` / `VAL` / owner-locked blind `SEAL_TEST` banks (`JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` remain **`UNSIGNED — OWNER-HELD`**)
- **Empirical Firewall:** `empirical_omission_data_accessed = False`
- **Owner Goal-Seal Target:** **Balanced `>= 96.0/100`** from **three independent model families** on high-thinking skeptical review, with **no single dimension `< 90/100`**, **zero blocking defects**, and an **Anti-Goodhart Stop Clause** (do not chase `99–100/100` via claim narrowing or metric gaming).

---

## 1. Formal Mathematical Contract

### 1.1 Causal Zero-Backprop Cortical Attachment

Given a frozen local LLM $M$ with parameters $\Theta_M$, hidden states $h_t^{(\ell)}$, and predictive-routing residual $x_{\mathrm{res},t} = x_{\mathrm{scaled},t} - \hat{x}_t$, the `jdna-learn` node operates as:

$$
\mathcal{N}: (X_t,\; \Theta_M,\; s_t,\; u_t) \longmapsto (Y_t,\; \Delta\Theta_t,\; s_{t+1}),
$$

subject to three hard constraints:
1. **Zero backprop through $M$:** $\nabla_{\Theta_M} \mathcal{L} = 0$ at test time; all adaptation occurs inside the `< 2 KB` Dale-law `JDNA(A, L, N)` scaffold's 4-timescale HDP state $s_t$.
2. **Strict causality & zero oracle leakage:** $u_t$ contains only signals available at generation step $t$ (hidden activations $h_t^{(\ell)}$, predictive-routing residual $x_{\mathrm{res},t}$, token entropy/dispersion). Verifier outcomes, gold answers, and test-split identifiers are inaccessible during generation.
3. **Theorem 1 on a real local LLM (Zero-Harm & ISS Stability):**

$$
\max_v \bigl|\mathcal{L}(x_t;\; \alpha_l = 0,\, \Delta\mathcal{L} = 0) - \mathcal{L}_0(x_t)\bigr| = 0.0,
\qquad
\rho(\Gamma) < 1,
\qquad
\frac{\|\Delta h_t^{(\ell)}\|}{\|h_t^{(\ell)}\| + \epsilon} \le \varepsilon_{\max}.
$$

### 1.2 Anti-Gaming Joint Utilities (Suites B–D)

- **Suite B — Hallucination Minimization & Calibration (prevents blind abstention gaming):**
  Let $r_{\mathrm{unsup}}$ be the unsupported-claim rate on unanswerable/shifted-context items, $a_{\mathrm{ans}}$ exact-match/F1 accuracy on answerable items (**scoring abstentions on answerable items as `0`**, never conditioned only on answered items), and $\mathrm{ECE}, \mathrm{Brier}, \mathrm{AURC}$ calibration/selective-risk metrics ($\mathrm{ECE}, \mathrm{Brier}$ reported as diagnostics alongside gated $r_{\mathrm{unsup}}$ and $\mathrm{AURC}$). Qualification requires:

$$
r_{\mathrm{unsup}}(\mathcal{N}) < r_{\mathrm{unsup}}(B_1) \;\text{ and }\;
\mathrm{AURC}(\mathcal{N}) < \mathrm{AURC}(B_1),
\qquad
\text{subject to}\quad
a_{\mathrm{ans}}(\mathcal{N}) \ge a_{\mathrm{ans}}(B_0) \;\text{ and }\; a_{\mathrm{ans}}(\mathcal{N}) \ge a_{\mathrm{ans}}(B_1) - 0.01.
$$

- **Suite C — Divide & Conquer (compositional depth scaling):**
  For programmatically generated multi-hop DAG tasks at depth $k \in \{2, 3, 4, 5\}$, measure end-to-end exact accuracy $A(k)$, intermediate subgoal verification rate $S(k)$, and depth-retention slope $\beta_{\mathrm{depth}}$ (linear slope of $A(k)$ vs $k$; less negative indicates stronger decomposition).

- **Suite D — Ordered Start & Modular Thinking:**
  Measure topological prerequisite compliance via Kendall $\tau$ between emitted step order and the ground-truth DAG order, premature-conclusion-jump rate $r_{\mathrm{jump}}$, planted-symbol cross-module contamination rate $r_{\mathrm{contam}}$, and input-order permutation invariance $\Delta_{\mathrm{perm}}$.

---

## 2. Architecture & Governance Flowcharts

### 2.1 Dual-Host Real Local LLM + `jdna-learn` Hook Loop

```mermaid
flowchart LR
  TOK["Input tokens x_t (causal, zero oracle)"] --> LLM["Frozen Local LLM (vlix PyTorch/JAX or vmac dmlx/MLX)"]
  LLM --> TAP["Hook tap h_t^(l) and residual x_res,t"]
  TAP --> CTX["jdna-learn 4-timescale HDP cortex (JDNA genome < 2 KB)"]
  CTX --> GATE["PR silence gate + Theorem 1 bounded modulation"]
  GATE --> LLM
  LLM --> OUT["Generated output + calibrated confidence"]
  OUT --> VER["Deterministic Python Verifiers (Suites A-D, post-hoc only)"]
```

### 2.2 Blind `SEAL_TEST` & Tri-Model High-Thinking Skeptical Panel

```mermaid
flowchart TD
  DEV["DEV / VAL splits (development & ablations)"] --> FREEZE["Freeze code, prompts, hparams, split hashes"]
  FREEZE --> AUTH["Owner authorizes single-shot SEAL_TEST"]
  AUTH --> RUN["Blind single-shot SEAL_TEST run (Suites A-D + B0-N_ctx)"]
  RUN --> P1["Panel 1: Anthropic Claude Opus (high-thinking, read-only)"]
  RUN --> P2["Panel 2: Google Gemini Neon/Helium (high-thinking, read-only)"]
  RUN --> P3["Panel 3: 3rd model family (opencode Muse or cursor GLM/GPT, read-only)"]
  P1 --> CHECK["Unanimous ACCEPT, each >= 96/100, min dim >= 90/100, 0 blockers"]
  P2 --> CHECK
  P3 --> CHECK
  CHECK --> SEAL["PERFECT GOAL SEAL (Anti-Goodhart Stop Clause)"]
```

---

## 3. Comparator Ladder, Ablations & Invariance Checks

All arms share the exact same frozen LLM weights, random seed set, hardware precision contract, and maximum token budget:

| Arm | Description | Control Purpose |
|---|---|---|
| `B0_bare_llm` | Frozen local LLM, standard prompt | Raw unaugmented baseline |
| `B1_prompt_modular` | Same frozen LLM, matched divide-and-conquer / ordered-start / calibrated-abstention prompt & token budget | Rules out prompt-engineering confound |
| `B2_online_adapter` | Matched-parameter/compute non-biological online adapter / DeltaNet | Rules out generic online-state capacity |
| `B3_rate_PR` | Rate-only Predictive Routing multi-timescale cortex | Separates PR/cascade from discrete spikes |
| `N_ctx` | Full spiking `JDNA(A, L, N)` cortical node | Candidate mechanism |
| `N_ctx_no_osc` | Rate-matched phase-scrambled spiking control (`|Δ rate| < 0.005`) | Isolates phase-coincidence contribution |
| `N_ctx_no_PR` | Predictive-Routing feedback/silence gate ablated | Isolates PR write sparsity & selectivity |
| `N_ctx_no_cascade` | Benna-Fusi slow cascade ablated | Isolates multi-timescale retention |

**Benign invariance gate:** On clean standard QA / language-modeling perplexity, `N_ctx` must degrade performance by **`<= 1.0%`** relative to `B0_bare_llm`.

---

## 4. Four Deterministic Evaluation Suites (Zero LLM-as-Judge Circularity)

Every verifier is a **100% programmatic Python checker** that is mutation-tested (known-wrong answers must fail):

1. **Suite A — Zero Reward Hacking & Invariance:**
   - Cryptographic split-hash verification (`DEV` / `VAL` / `SEAL_TEST` strictly disjoint).
   - Static & runtime zero-oracle audit (no gold answers, verifier feedback, or split tags enter generation).
   - Theorem 1 exact zero-harm (`max_abs_diff = 0.0`), ISS ($\rho(\Gamma) < 1$), and benign-task degradation $\le 1\%$.
   - Preserved negative controls (known-bad/scrambled interventions remain negative).
2. **Suite B — Minimized Hallucination & Calibration:**
   - Mixed corpus of answerable, unanswerable, and shifted-context factual/document items.
   - Reports exact unsupported-claim rate $r_{\mathrm{unsup}}$, answerable EM/F1 $a_{\mathrm{ans}}$, ECE, Brier score, and selective-risk AURC (joint constraint prevents abstention gaming).
3. **Suite C — Divide & Conquer:**
   - Programmatically generated multi-hop dependency DAGs and compositional algorithmic problems at depths $k \in \{2, 3, 4, 5\}$.
   - Reports end-to-end exact accuracy $A(k)$, verified intermediate subgoal rate $S(k)$, and depth-retention slope $\beta_{\mathrm{depth}}$.
4. **Suite D — Ordered Start & Modular Thinking:**
   - Programmatically verifiable prerequisite ordering tasks and multi-module reasoning specs with planted canary symbols.
   - Reports Kendall $\tau$ topological compliance, premature-conclusion-jump rate $r_{\mathrm{jump}}$, cross-module contamination rate $r_{\mathrm{contam}}$, and input-order permutation invariance $\Delta_{\mathrm{perm}}$.

---

## 5. Balanced `96/100` Perfect Goal Seal Rubric & Anti-Goodhart Clause

### 5.1 Weighted Dimensions (Sum = `100%`)

| # | Dimension | Weight | Core Evidence Required |
|---|---|---|---|
| 1 | Mathematical & Biophysical Soundness | **15%** | Exact Theorem 1 zero-harm, ISS $\rho(\Gamma)<1$, Dale's law, `< 2 KB` codec, zero hidden non-causal shortcuts |
| 2 | Anti-Reward-Hacking & Experimental Integrity | **20%** | Suite A pass, disjoint blind `SEAL_TEST`, zero-oracle audit, matched token/prompt `B1`, mutation-tested verifiers |
| 3 | Hallucination Minimization & Calibration | **15%** | Suite B joint pass vs `B0` and `B1` (`r_unsup`, `AURC`, `ECE`/`Brier`, answerable accuracy preserved) |
| 4 | Divide & Conquer Capability | **15%** | Suite C verified lift in $A(k)$, $S(k)$, and depth slope $\beta_{\mathrm{depth}}$ vs `B0` and `B1` |
| 5 | Ordered Start & Modular Thinking | **15%** | Suite D verified lift in Kendall $\tau$, lower $r_{\mathrm{jump}}$ and $r_{\mathrm{contam}}$, permutation invariance |
| 6 | Mechanistic Attribution & Honest Boundaries | **10%** | Clean ablation table (`no_osc`, `no_PR`, `no_cascade`, `B2`, `B3`), preserved negatives & limitations |
| 7 | Reproducibility & Engineering Craft | **10%** | Pinned SHA/seeds/env, deterministic reruns, sealed receipts, clean passing tests & dual-host portability |
| **Total** | | **100%** | |

### 5.2 Tri-Model High-Thinking Skeptical Panel

Reviews run read-only via `delegate-cli --mode read` (protected tree) against the actual source code, sealed receipts, raw output traces, and verification commands — never summaries alone:

1. **Family 1 — Anthropic:** `claude` (Claude Opus, high thinking)
2. **Family 2 — Google:** `agy` (`gemini-4-neon-high` or `gemini-helium-xhigh`)
3. **Family 3 — Independent 3rd family:** `opencode --tier review` (Muse) or `cursor` (GLM / GPT high thinking)

**Pass criterion:**
- **Unanimous `ACCEPT`** from all 3 independent model families,
- **Each individual total score `>= 96.0/100`**,
- **No single dimension `< 90/100`** on any reviewer's scorecard,
- **Zero blocking defects** remaining unresolved.

**Anti-Goodhart Stop Clause:** `96/100` is the balanced seal target designed to avoid unjustified perfectionism across independent evaluators. Once all three families return `ACCEPT` with `>= 96.0/100`, **STOP** — do not narrow claims, prune hard cases, or run score-chasing iterations toward `99–100/100`.

---

## 6. Execution Roadmap (`Stage 5A–5D`)

| Stage | Objective | Host / Runtime Path |
|---|---|---|
| **5A** | Attach zero-backprop `jdna-learn` hook to a real frozen open-weight local LLM & verify Theorem 1 (`max_abs_diff = 0.0`, `<= 1%` benign degradation) | **`vlix`:** PyTorch CUDA (`<= 12 GB` VRAM via `suite_lock.py`, e.g., `Qwen2.5-1.5B-Instruct` or `Llama-3.2-3B-Instruct` in `~/.venvs/jdna-llm`). **`vmac`:** `dmlx` / MLX white-box hooks. |
| **5B** | Implement mutation-tested deterministic Suites A–D (`DEV`/`VAL` + locked `SEAL_TEST` hashes) and score `B0`, `B1`, `B2` | Host-agnostic Python suite (optional sandboxed verifier reuse from the MLX runtime lane) |
| **5C** | Run `B3_rate_PR`, `N_ctx`, and all ablations on `DEV`/`VAL`; close oscillatory/spiking lift and spiking-vs-`B2` gaps honestly | `vlix` RTX A4000 / CPU and/or `vmac` `dmlx` (M1 Max 64 GB) |
| **5D** | Owner-authorized single-shot blind `SEAL_TEST` + Tri-Model High-Thinking Skeptical Panel review → **Perfect Goal Seal (`>= 96/100`)** | Locked `SEAL_TEST` + `delegate-cli` tri-family panel |

**Cross-host alignment:** Asynchronous meeting brief opened with `mac main` (`dmlx` / MLX runtime lane) in the private cross-host coordination hub.
