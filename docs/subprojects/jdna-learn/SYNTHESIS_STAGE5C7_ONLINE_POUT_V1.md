# `jdna-learn` — Stage 5C-7 Closure: Online Unit-Sphere `P_out` & Action-Conditioned Calibration (`VAL2`, `n = 96`/suite)

- **Receipt:** `results/jdna_learn_stage5c7_qwen15b_val2.json` (`git_sha = 9103d5db`, `code_dirty = True`, `elapsed_s = 2960.09 s`, `peak_vram = 2.955 GiB`, `schema = jomission.jdna_learn.stage5c7_qwen15b_val2.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, layers `13` & `27`, `alpha_l = 0.05`, `eps_max = 0.05`, `n_substeps = 20`, `pr_silence_thresh = 0.68`, `use_genome_scaffold = True`, `enable_online_pout = True`, `pout_lr = 0.10`, `pout_decay = 0.005`, `pout_max_norm = 1.5`)
- **Split hygiene:** `DEV` (`51000..51999`, `n_b = 48`, `16` D-pairs) fit → fresh `VAL2` (`54000..54999`, `n = 96`/suite, `24`/depth, `48` D-pairs). **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Suite A:** `10/10` mutation checks `PASS`.
- **Theorem 1, Rate Match & Benign PPL (`all_positions=True`):** `genome_bytes = 539 B`, `zero_harm_max_abs_diff = 0.0`, `zero_harm_diff = 0.0`, `B0 = 50.2205` → active `N_ctx = 50.2143` (**`rel_change = -0.012% ≤ 1.0%`**, `hook_measurably_active = True`); **`rate_match (N_ctx − no_osc) = -0.00152`** (`|Δ| < 0.005`, **PASS**).

---

## 1. Two Root-Cause Upgrades

1. **Action-conditioned Bayes/Platt calibration** (fixes the Stage 5C-6 sign inversion where one global slope `b < 0` ranked truthful high-entropy `UNKNOWN` items below confident stale-fact hallucinations):

$$
\hat{p}(u_t, \hat{y}_t) = \mathrm{clip}\!\left(\sigma\!\left(a_{\mathbb{I}[\hat{y}_t = \mathrm{UNK}]} + b_{\mathbb{I}[\hat{y}_t = \mathrm{UNK}]}\, u_t\right),\, 0.05,\, 0.95\right),
\qquad
b_0 \le 0 \;\text{(claims)},\quad b_1 \ge 0 \;\text{(abstentions)}.
$$

2. **Unit-sphere online 3-factor predictive-coding readout `P_out`** (zero-init Theorem 1, NO random `enable_probe_readout`, scale-invariant across LLMs `1.5B..27B`, stepped causally across prompt prefill + decode; predicting the L2-normalized residual direction $\hat{h}_t$ from $y_{t-1} = x_{\mathrm{eff},t-1}$):

$$
\hat{h}_t = \frac{h_t}{\|h_t\| + 10^{-6}},
\quad
e_t = \hat{h}_t - y_{t-1} P_{\mathrm{out}},
\quad
\Delta P_{\mathrm{out}} = \frac{\eta_{\mathrm{out}}\, w_t\, g_t^{\mathrm{STDP}}}{\|y_{t-1}\|^2 + 0.5}\, y_{t-1} e_t^\top - \lambda_{\mathrm{out}} P_{\mathrm{out}}.
$$

```mermaid
flowchart LR
  DEV["DEV (51000..51999): n_b=48, 16 D-pairs"] --> FIT["Fit action-cond Platt (a0,b0<=0; a1,b1>=0) + pr_ref + theta_delib"]
  FIT --> V2["Fresh VAL2 (54000..54999): n=96/suite, 11 clean arms"]
  V2 --> SAME["Direct neural test: N_ctx_learned_delib vs B1_delib_always (identical prompt & 1-pass tokens)"]
  V2 --> GATE["Gated & ablation ladder: B0, const, action_platt, B1_ent, B2, B3, no_osc, no_PR"]
  SAME --> STAT["Exact McNemar p + per-item traces + rate match (-0.00152)"]
  GATE --> STAT
```

---

## 2. Verbatim 11-Arm `VAL2` Matrix (`n = 96`/suite)

| Arm (`VAL2`, `n = 96`/suite) | `tok` | `delib` | `rel_norm` | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` (`std`/`uniq`) | `C` `acc` (`sub`) | `C` `slope` | `D` `acc` (`tau`) | `D` `r_jump` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `6447` | `0.000` | `0.0000` | `0.1042` | `0.8542` | `0.5729` | `0.5729` | `0.1987` (`0.497`/`2`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_const_conf` | `6447` | `0.000` | `0.0000` | `0.1042` | `0.8542` | **`0.0210`** | `0.1098` | `0.1250` (`0.000`/`1`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_action_platt` | `6447` | `0.000` | `0.0000` | `0.1042` | `0.8542` | `0.0426` | **`0.0969`** | **`0.0352`** (`0.107`/`39`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B1_delib_always` | `6503` | `1.000` | `0.0000` | `0.1042` | `0.8542` | `0.0426` | **`0.0969`** | **`0.0352`** (`0.107`/`39`) | `0.4167` (`0.796`) | `-0.225` | `0.000` (**`1.000`**) | **`0.000`** |
| `B1_entropy_gate` | `7471` | `0.203` | `0.0000` | `0.1042` | `0.8542` | `0.0426` | **`0.0969`** | **`0.0352`** (`0.107`/`39`) | `0.4062` (`0.796`) | `-0.104` | `0.010` (`0.646`) | `0.346` |
| `B2_online_adapter_learned` | `8088` | `0.307` | `0.0321` | `0.1250` | `0.8542` | `0.0742` | `0.1021` | `0.0403` (`0.108`/`32`) | `0.4167` (`0.766`) | `-0.133` | `0.010` (`0.642`) | `0.326` |
| `B3_rate_PR_learned` | `7076` | `0.125` | `0.0060` | `0.1458` | **`0.8750`** | `0.0943` | `0.1019` | `0.0353` (`0.112`/`40`) | `0.3854` (`0.783`) | `-0.104` | `0.021` (`0.552`) | `0.440` |
| **`N_ctx_learned`** | `7364` | `0.177` | `0.0064` | `0.1458` | **`0.8750`** | `0.0882` | `0.1019` | `0.0359` (`0.112`/`38`) | `0.3854` (`0.783`) | `-0.104` | `0.021` (`0.635`) | `0.357` |
| **`N_ctx_learned_delib`** | `6516` | `1.000` | `0.0067` | `0.1458` | **`0.8750`** | `0.0882` | `0.1019` | `0.0359` (`0.112`/`38`) | **`0.4271`** (**`0.799`**) | `-0.213` | `0.010` (**`1.000`**) | **`0.000`** |
| `N_ctx_no_osc_learned` | `7328` | `0.172` | `0.0064` | `0.1250` | **`0.8750`** | `0.0879` | `0.0971` | **`0.0336`** (`0.112`/`37`) | `0.3854` (`0.783`) | `-0.104` | `0.021` (`0.625`) | `0.367` |
| `N_ctx_no_PR_learned` | `8114` | `0.312` | `0.0304` | `0.1250` | `0.8542` | `0.0742` | `0.1020` | `0.0390` (`0.108`/`36`) | `0.4167` (`0.756`) | `-0.133` | `0.021` (`0.632`) | `0.344` |

*(Exact two-sided McNemar `p`-values: **same-prompt `N_ctx_learned_delib` vs `B1_delib_always`**: Suite C **`p = 1.00`**, Suite D **`p = 1.00`**. **`N_ctx_learned`** vs `B0` `p = 1.00`, vs `B1_delib_always` C `p = 0.581` / D `p = 0.50`, vs `B2` C `p = 0.508`, vs `B3` C `p = 1.00`, vs `no_osc` C `p = 1.00`, vs `no_PR` C `p = 0.508`.)*

---

## 3. Honest Scientific Conclusions & Next Step

1. **Verified, out-of-sample win — action-conditioned Bayes/Platt calibration:** Switching from one global slope `b < 0` (Stage 5C-6 `AURC = 0.1636`) to separate claim/abstention slopes (`b0 = -1.675, b1 = +0.200`) **slashed Suite B `AURC` from `0.1987` (`B0_bare`) and `0.1250` (`B0_const_conf`) down to `0.0336–0.0359` (`B0_action_platt`: `-82.3%` vs `B0_bare`, `-71.9%` vs `B0_const_conf`)** with healthy spread (`conf_std = 0.107–0.112`, `38–40` unique values). Because `B0_action_platt` (`0.0352`) matches `N_ctx_learned` (`0.0359`) and `N_ctx_no_osc_learned` (`0.0336`), **action-conditioned calibration — not spiking dynamics — drives the `AURC` gain.**
2. **Online unit-sphere `P_out` works cleanly as a residual-stream adapter:** `zero_harm_diff = 0.0`, **`ppl_rel = -0.012%`** (slightly *lower* benign perplexity), `mean_rel_delta_norm = 0.0064–0.0067` (`35×` more active than Stage 5C-6's `0.000183`, well below `eps_max = 0.05`), and sparse PR write (`0.407–0.410`, ~`5×` lower `rel_delta_norm` than non-PR `B2`/`N_ctx_no_PR` `0.030–0.032`!).
3. **Same-prompt direct neural test (`N_ctx_learned_delib` vs `B1_delib_always`, `6516` vs `6503` tok):** `N_ctx_learned_delib` edges `B1_delib_always` on `B a_ans` (`0.875` vs `0.854`), `C acc` (`0.427` vs `0.417`, `slope -0.213` vs `-0.225`), and `D acc` (`0.010` vs `0.000`, both `tau = 1.000`), **with a `B r_unsup` trade-off (`0.146` vs `0.104`) and `McNemar p = 1.00` (not statistically significant at `n = 96`).**
4. **Why `SEAL_TEST` (`53000..53999`) remains LOCKED:** On `Qwen2.5-1.5B-Instruct`, direct neural residual augmentation from unsupervised online `P_out` gives `+1–2 pp` directional lifts across Suites B/C/D at matched prompt/budget, **not yet statistically significant**. The decisive next test is **larger model scale (`7B+` Instruct or `Ternary-Bonsai-2-27B` when available)** plus verifying **action-conditioned calibration** cross-model and cross-host.
