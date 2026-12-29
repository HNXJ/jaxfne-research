# Stage 6A — Minimal Shared Causal `JDNA` Nonstationary-Shift Benchmark (`V1`)

**Status:** Assay-sensitive (`7/7` checks `A1–A7` PASS). Pure-NumPy analytical + synthetic falsification baseline executed across `DEV_SEEDS_8 = [12018..12025]`; **no passive `xl_surprise` reopening, no GPU/runtime expansion, no confirmation seeds consumed.**

- **Module:** `jomission/jdna_learn/causal_shift_bench.py`
- **Runner:** `scripts/run_jdna_learn_stage6a_synthetic_assay.py` (`script_sha256 = e826ed2ca73d82b4b1ae696c7c3368e4a82163d9eb54ad747ec99b7b48495b3f`)
- **Receipt:** `results/jdna_learn_stage6a_causal_shift_assay_v1.json` (`git_sha = 0591f9f99745015e1a17bea2d77204ec3ba0fa8c`, `code_dirty = true`, `elapsed = 7.90 s`)
- **Tests:** `tests/test_jdna_learn_stage6_causal_bench.py` (`3 passed in 0.31s`)
- **Firewall & holds:** `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`.

## 1. Benchmark Definition (`S0`–`S3`)

Strict causal predict-then-observe protocol over vocabulary $V = 8$, frozen host representation dimension $d = 32$, stream length $T = 640$, calibration split $D_0$ (`cal_len = 640`, always regime `A`), dominant transition probability $p_{\mathrm{dom}} = 0.85$ with uniform slip $p_{\mathrm{slip}} = (1 - p_{\mathrm{dom}})/(V - 1) = 0.15/7 \approx 0.02143$. No arm ever receives regime IDs, boundary cues, or future tokens $y_{t'}$ ($t' > t$).

Frozen host encoder applies a per-seed orthogonal rotation $Q \in O(32)$ to the normalized 4-block 2-token feature vector $\phi(x_{t-1}, x_t) = \tfrac{1}{2}[e_{x_t};\, e_{x_{t-1}};\, e_{(x_t + x_{t-1})\bmod 8};\, e_{(2x_t + x_{t-1})\bmod 8}]$, with frozen head $W_0 \in \mathbb{R}^{8 \times 32}$ fit offline on $D_0$ ($\ell_2 = 8.0$).

| Regime | Phase Schedule ($T = 640$) | Scientific Role |
|---|---|---|
| `S0_stationary` | `0..639`: $P_A: (x_t + 1) \bmod 8$ | Stability ceiling & stationary noise drift |
| `S1_transition_shift` | `0..159`: $P_A$; `160..639`: $P_B: (x_t + 4) \bmod 8$ | Disjoint Markov transition shift |
| `S2_rule_switch` | `0..159`: $R_1: (x_t + 1)$; `160..399`: $R_2: (x_t + x_{t-1})$; `400..639`: $R_3: (2x_t + x_{t-1} + 3) \bmod 8$ | Multi-stage 2-token conjunctive rule switching |
| `S3_domain_recurrence` | `0..159`: $P_{A1}$; `160..399`: $P_B$; `400..639`: $P_{A2}$ | Retention & rapid reinstatement under domain recurrence |

```mermaid
flowchart LR
    S["Causal Stream (S0-S3, no cues)"] --> H["Frozen Host W0 (d=32 -> V=8)"]
    H --> A1["JDNA_online_plasticity_fb (256 plastic + 128 slow)"]
    H --> A2["B_online_lora (rank 8, 320 plastic)"]
    H --> A3["Static: B_static_lora, B_hidden_probe"]
    H --> A4["Nulls: N_rand_norm_matched, N_alpha0_null"]
    A1 --> M["Regret, Recovery (tau_80), Retention (ret16), Stability"]
    A2 --> M
    A3 --> M
    A4 --> M
```

## 2. Analytical Bounds & Two-Timescale Tradeoff

### 2.1 Bayes-Optimal & Disjoint-Shift Static Bounds (`analytical_bayes_bounds`)

$$
\mathrm{Acc}_{\mathrm{Bayes}} = p_{\mathrm{dom}} = 0.85, \qquad
\mathrm{NLL}_{\mathrm{Bayes}} = -p_{\mathrm{dom}} \ln p_{\mathrm{dom}} - (1 - p_{\mathrm{dom}}) \ln p_{\mathrm{slip}} = 0.7146
$$

$$
\mathrm{Acc}_{\mathrm{static,disjoint}} = p_{\mathrm{slip}} = 0.0214, \qquad
\mathrm{NLL}_{\mathrm{static,disjoint}} = -\ln p_{\mathrm{slip}} = 3.8430
$$

Assay headroom: $\Delta \mathrm{Acc} = 0.8286$, $\Delta \mathrm{NLL} = 3.1284$.

### 2.2 Two-Timescale Plasticity–Stability Tradeoff (`analytical_plasticity_stability_tradeoff`)

For fast readout weight $w_f$ with learning rate $\eta_f$, elastic pull $\lambda_f (w_s - w_f)$, and slow anchor $w_s$ tracking at rate $\eta_s$ during exposure to an orthogonal target for $L_B = 240$ steps:

$$
\begin{pmatrix} w_f(t+1) \\ w_s(t+1) \end{pmatrix}
= \underbrace{\begin{pmatrix} 1 - \eta_f - \lambda_f & \lambda_f \\ \eta_s & 1 - \eta_s \end{pmatrix}}_{A}
\begin{pmatrix} w_f(t) \\ w_s(t) \end{pmatrix},
\qquad
\mathrm{drag}_{\infty} = \frac{\lambda_f}{\eta_f + \lambda_f}.
$$

At Stage 6A config ($\eta_f = 0.60$, $\lambda_f = 0.04$, $\eta_s = 0.015$, $L_B = 240$):
- Spectral radius $\rho(A) = 0.9860 < 1$ (stable).
- Non-returning anchor drag $\lambda_f / (\eta_f + \lambda_f) = 0.0625$.
- Old-memory fraction remaining: two-timescale $w_s = 0.0343$ ($w_f = 0.0022$) vs single-timescale $(1 - \eta_f)^{240} = 3.12 \times 10^{-96}$.
- Unit-noise variance ratio (exact Lyapunov): $\sigma^2_{\mathrm{two,fast}} / \sigma^2_{\mathrm{single}} = 0.4137 / 0.4286 = 0.9654$.

## 3. Information Availability & Matched Budgets

Every active arm observes only the frozen host hidden vector $h_t$ (and for `JDNA`, previous revealed one-hot class $p_{t-1}$ strictly after step $t-1$), predicts logits $z_t = z_0(h_t) + \Delta z_t$ subject to $\|\Delta z_t\|_2 \le \epsilon_z = 8.0$ and $\|W\|_F \le 6.0$, is scored on $y_t$, and only then receives $y_t$ for **1** update step per token. Zero backprop through $W_0$ occurs.

| Arm | Active Plastic Params | Consolidation State | Total State Floats | Frozen Proj | Updates/tok | Approx FLOPs/tok |
|---|---:|---:|---:|---:|---:|---:|
| `JDNA_online_plasticity_fb` | 256 | 128 (`W_slow`) | 384 | 512 (`< 2 KB` genome) | 1 | 2048 |
| `B_online_lora` | 320 | 0 | 320 | 0 | 1 | 1280 |
| `B_static_lora` | 0 | 320 | 320 | 0 | 0 | 640 |
| `B_hidden_probe` | 0 | 256 | 256 | 0 | 0 | 512 |
| `N_rand_norm_matched` | 0 | 256 | 256 | 0 | 0 | 512 |
| `N_alpha0_null` | 0 | 0 | 0 | 0 | 0 | 0 |

Both `JDNA_online_plasticity_fb` and `B_online_lora` share the **identical** base step size $\eta = 0.60$. *(Disclosure notes: (i) `JDNA` scales its effective fast rate by surprise neuromodulator $m_t \in [0, 1]$ as $\eta_{\mathrm{eff}} = \eta_f(1 + 0.5 m_t) \in [0.60, 0.90]$, whereas `B_online_lora` uses fixed `0.60`; (ii) because $V = 8 = r_{\mathrm{LoRA}}$, the rank-8 SVD `B_static_lora` equals `B_hidden_probe` identically; (iii) on `S0_stationary`, `ret16` reports `mean(correct[:16])` at stream start rather than a recurrence window; (iv) `a_lora` init uses fixed seed `77001` across outer seeds; (v) an initial pre-calibration run at $\eta = 1.20$ destabilized bilinear `B_online_lora` on `S0_stationary` [`0.6789` acc, regret `260.92`], so base $\eta$ was lowered to non-oscillatory `0.60` for both arms equally.)*

## 4. Primary Metrics & Stage 6A Assay-Sensitivity Gate

- **Cumulative post-shift regret:** $R_{\mathrm{post}} = \sum_{t \ge t_0} \bigl(\ell_t(\mathrm{arm}) - \ell_t(\mathrm{Oracle})\bigr)$ (lower is better).
- **Recovery speed ($\tau_{\mathrm{rec}}(80\%)$):** first step offset after shift where a trailing $w = 16$ rolling window reaches $\ge \mathrm{Acc}_{\mathrm{static}} + 0.80\,(\mathrm{Acc}_{\mathrm{Bayes}} - \mathrm{Acc}_{\mathrm{static}})$ (lower is better; censored at segment length $+1$ if unreached).
- **Retention (`S3` `ret16`):** mean accuracy on the first 16 steps upon returning to $P_{A2}$ (`t = 400..415`).
- **Stability:** zero NaN/Inf, bounded $\|\Delta z_t\|_2 \le 8.0$, exact `N_alpha0_null` identity `max|z - z0| = 0.0`, exact `N_rand_norm_matched` norm match error `< 1e-12`.

All **7/7** automated assay-sensitivity gates passed (`all_passed = true`):
`A1_stationary_ceiling = true`, `A2_shift_headroom = true`, `A3_static_fails_shift = true`, `A4_online_solvable = true` (`B_online_lora` `post_acc >= 0.50` and `rec80 <= 120` on `S1/S2/S3`), `A5_rand_null_nonbeneficial = true`, `A6_exact_alpha0_identity = true`, `A7_stability_no_nan = true`.

## 5. Verbatim Stage 6A Results (`DEV_SEEDS_8`, `η = 0.60`)

| Regime | Arm | `post_acc` | `post_regret` | `rec80` | `ret16` | `max\|z-z0\|` |
|---|---|---:|---:|---:|---:|---:|
| `S0_stationary` | `JDNA_online_plasticity_fb` | **0.8359** | 73.97 | 0.0 | 0.7969 | 1.800 |
| `S0_stationary` | `B_online_lora` | 0.8284 | 96.35 | 0.0 | 0.8047 | 2.485 |
| `S0_stationary` | `B_static_lora` | 0.8391 | **68.71** | 0.0 | 0.8047 | 0.927 |
| `S0_stationary` | `B_hidden_probe` | 0.8391 | **68.71** | 0.0 | 0.8047 | 0.927 |
| `S0_stationary` | `N_rand_norm_matched` | 0.7982 | 162.90 | 0.0 | 0.7891 | 1.603 |
| `S0_stationary` | `N_alpha0_null` | 0.8385 | 140.41 | 0.0 | 0.8047 | 0.000 |
| `S1_transition_shift` | `JDNA_online_plasticity_fb` | **0.6323** | **316.16** | 55.5 | 0.0000 | 3.178 |
| `S1_transition_shift` | `B_online_lora` | 0.5672 | 325.47 | **51.4** | 0.0000 | 6.146 |
| `S1_transition_shift` | `B_static_lora` | 0.0203 | 872.18 | 481.0 | 0.0000 | 0.927 |
| `S1_transition_shift` | `B_hidden_probe` | 0.0203 | 872.18 | 481.0 | 0.0000 | 0.927 |
| `S1_transition_shift` | `N_rand_norm_matched` | 0.0794 | 870.42 | 481.0 | 0.0000 | 2.515 |
| `S1_transition_shift` | `N_alpha0_null` | 0.0203 | 785.52 | 481.0 | 0.0000 | 0.000 |
| `S2_rule_switch` | `JDNA_online_plasticity_fb` | 0.2602 | 595.70 | 225.9 | 0.0000 | 2.349 |
| `S2_rule_switch` | `B_online_lora` | **0.5203** | **361.29** | **77.8** | 0.0000 | 5.720 |
| `S2_rule_switch` | `B_static_lora` | 0.1242 | 804.42 | 241.0 | 0.0000 | 0.927 |
| `S2_rule_switch` | `B_hidden_probe` | 0.1242 | 804.42 | 241.0 | 0.0000 | 0.927 |
| `S2_rule_switch` | `N_rand_norm_matched` | 0.1107 | 774.69 | 234.6 | 0.0000 | 2.049 |
| `S2_rule_switch` | `N_alpha0_null` | 0.1242 | 733.58 | 241.0 | 0.0000 | 0.000 |
| `S3_domain_recurrence` | `JDNA_online_plasticity_fb` | 0.6581 | 253.12 | 55.5 | **0.6406** | 3.080 |
| `S3_domain_recurrence` | `B_online_lora` | **0.6589** | **236.71** | **51.4** | 0.5391 | 5.796 |
| `S3_domain_recurrence` | `B_static_lora` | 0.4263 | 465.39 | 241.0 | 0.7734 | 0.927 |
| `S3_domain_recurrence` | `B_hidden_probe` | 0.4263 | 465.39 | 241.0 | 0.7734 | 0.927 |
| `S3_domain_recurrence` | `N_rand_norm_matched` | 0.4344 | 502.80 | 241.0 | 0.7109 | 2.391 |
| `S3_domain_recurrence` | `N_alpha0_null` | 0.4266 | 458.38 | 241.0 | 0.7734 | 0.000 |

### Paired Bootstrap 95% CIs (`JDNA_online_plasticity_fb` − `B_online_lora`, 2000 resamples)

| Regime | $\Delta R_{\mathrm{post}}$ | $\Delta \mathrm{Acc}_{\mathrm{post}}$ | $\Delta \tau_{\mathrm{rec}}(80\%)$ | $\Delta \mathrm{ret}_{16}$ |
|---|---|---|---|---|
| `S0_stationary` | **−22.39 [−28.63, −16.66]** | **+0.0076 [+0.0018, +0.0128]** | 0.0 [0.0, 0.0] | −0.0078 [−0.0234, 0.0000] |
| `S1_transition_shift` | −9.31 [−32.53, +19.15] (tie) | **+0.0651 [+0.0477, +0.0771]** | +4.13 [−10.38, +18.75] (tie) | 0.0 |
| `S2_rule_switch` | **+234.41 [+214.32, +256.53]** | **−0.2602 [−0.2849, −0.2372]** | **+148.19 [+127.81, +166.01]** | 0.0 |
| `S3_domain_recurrence` | +16.40 [−0.39, +37.84] (tie) | −0.0008 [−0.0167, +0.0138] (tie) | +4.13 [−10.38, +18.75] (tie) | **+0.1016 [+0.0469, +0.1641]** |

### Mechanistic Ablation Diagnostics (`JDNA_no_slow_anchor`, `JDNA_no_fb`)

| Regime | Variant | `post_acc` | `post_regret` | `rec80` | `ret16` |
|---|---|---:|---:|---:|---:|
| `S0_stationary` | `JDNA_no_slow_anchor` | 0.8339 | 68.36 | 0.0 | 0.7891 |
| `S0_stationary` | `JDNA_no_fb` | 0.8273 | 88.44 | 0.0 | 0.7969 |
| `S1_transition_shift` | `JDNA_no_slow_anchor` | 0.6188 | 320.67 | 57.6 | 0.0000 |
| `S1_transition_shift` | `JDNA_no_fb` | **0.5534** | **408.03** | **94.9** | 0.0000 |
| `S2_rule_switch` | `JDNA_no_slow_anchor` | 0.2964 | 572.65 | 197.4 | 0.0000 |
| `S2_rule_switch` | `JDNA_no_fb` | 0.2672 | 590.17 | 219.1 | 0.0000 |
| `S3_domain_recurrence` | `JDNA_no_slow_anchor` | 0.6719 | 242.70 | 57.6 | 0.6484 |
| `S3_domain_recurrence` | `JDNA_no_fb` | **0.6143** | **292.63** | **94.9** | 0.6484 |

## 6. Mechanistic Findings & Pre-LLM Transfer Criteria

1. **Predictive feedback (`W_fb`) is causally helpful on Markov shifts:** ablating `W_fb` raises `S1` regret `316.16 → 408.03` (`rec80: 55.5 → 94.9`) and `S3` regret `253.12 → 292.63` (`rec80: 55.5 → 94.9`).
2. **Frozen `P_in` is the clear failure mode on `S2_rule_switch`:** `B_online_lora` beats `JDNA` by `−234.41` regret and `+26.0 pp` accuracy because `B_online_lora` adapts its input projection $A$ to the newly active 2-token feature blocks while `JDNA`'s Dale-law `P_in` is fixed.
3. **Slow anchor (`W_slow`) retention advantage is NOT yet isolated from smaller disruption:** `JDNA` beats `B_online_lora` on `S3 ret16` (`+10.2 pp [+4.7, +16.4]`), but `JDNA_no_slow_anchor` matches `ret16` (`0.6484` vs `0.6406`) and slightly reduces `S3` and `S2` regret.
4. **Pre-LLM gate before any small-model or larger-model integration:**
   - Do **not** scale `JDNA` with a frozen `P_in` expecting rule-switching gains.
   - Next analytical/synthetic check (Stage 6B): test whether **plastic/modulated `P_in`** (strictly local 3-factor Hebbian input-basis adaptation, zero backprop through host) closes the `S2_rule_switch` gap against `B_online_lora` **without** losing `S0` stability or `S1/S3` predictive-feedback lift, and verify whether a **non-trivial `W_slow` gate** beats `JDNA_no_slow_anchor` on `S3` reinstatement.
   - Preserve exact `N_alpha0_null` (`0.0`), `N_rand_norm_matched` (`< 1e-12`), `B_hidden_probe`, and `B_online_lora` comparators across all downstream experiments.
