# `jdna-learn` — Stage 5C-8: Suite D Parser Fix, Cross-Layer Predictive Routing (`L13 <-> L27`) & Persistent Consolidation (`VAL2`, `n = 96`/suite)

- **Receipt:** `results/jdna_learn_stage5c8_qwen15b_val2.json` (`git_sha = 08cb74b9`, `code_dirty = True`, `elapsed_s = 2490.19 s`, `peak_vram = 2.955 GiB`, `schema = jomission.jdna_learn.stage5c8_qwen15b_val2.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, layers `13` & `27`, `alpha_l = 0.05`, `eps_max = 0.05`, `n_substeps = 20`, `pr_silence_thresh = 0.68`, `use_genome_scaffold = True`, `enable_online_pout = True`, `fb_lr = 0.12`, `ff_lr = 0.10`)
- **Split hygiene:** `DEV` (`51000..51999`, `n_b = 48`) fit → fresh `VAL2` (`54000..54999`, `n = 96`/suite, `48` D-pairs). **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Suite A:** **`11/11` mutation checks `PASS`** (including new `d_derivation_rhs_parsed_rightmost`).
- **Theorem 1, Zero-Harm Diagnostic, Rate Match & Benign PPL (`all_positions=True`):**
  - `genome_bytes = 539 B`, `zero_harm_max_abs_diff = 0.0`, **`diag_exact_match_b0 = True`** (exact output match between `N_xl_diag_only` and `B0_bare_llm`).
  - Benign PPL: `B0 = 50.2205` → `zero_harm = 50.2205` (`diff = 0.0`) → `active_bridge = 50.2143` (**`rel_change = -0.012% ≤ 1.0%`**, `hook_measurably_active = True`).
  - **`rate_match (N_xl_pr_persist − N_xl_no_osc_persist) = -0.00168`** (`|Δ| < 0.005`, **PASS**).
  - **`xl_surprise_persist_minus_active = -0.02240`**.

---

## 1. Architecture: Bidirectional Cross-Layer Predictive Routing (`L13 <-> L27`)

$$
e_t^{\mathrm{xl}} = x_t^{\mathrm{mid}} - W_{\mathrm{fb}}\, y_{t-1}^{\mathrm{hi}},
\qquad
s_t^{\mathrm{xl}} = \frac{\|e_t^{\mathrm{xl}}\|}{\|x_t^{\mathrm{mid}}\| + 10^{-6}},
\qquad
u_t^{\mathrm{ff}} = g_t^{\gamma}\, W_{\mathrm{ff}}\, e_t^{\mathrm{xl}}.
$$

$$
\Delta W_{\mathrm{fb}} = \frac{\eta_{\mathrm{fb}}(1 - 0.5 g_t^\gamma)}{\|y_{t-1}^{\mathrm{hi}}\|^2 + 0.5}\, e_t^{\mathrm{xl}} (y_{t-1}^{\mathrm{hi}})^\top - \lambda_{\mathrm{fb}} W_{\mathrm{fb}},
\qquad
\Delta W_{\mathrm{ff}} = \frac{\eta_{\mathrm{ff}}\, g_t^{\mathrm{STDP}} g_t^\gamma}{\|e_t^{\mathrm{xl}}\|^2 + 0.5}\, (x_t^{\mathrm{hi}} - W_{\mathrm{ff}} e_t^{\mathrm{xl}})(e_t^{\mathrm{xl}})^\top - \lambda_{\mathrm{ff}} W_{\mathrm{ff}}.
$$

With `reset_hooks = False`, slow learned matrices (`w_fb`, `w_ff`, `w_fast`, `z_mid`, `z_slow`, `p_out`) persist across episodes while `reset_episode_buffers()` clears fast transient buffers (`y_hi_prev`, `last_e_xl`, `_prev_y_lat`, `_ext_ff_drive`) at each episode boundary so token `0` never inherits the previous prompt's last hidden state.

```mermaid
flowchart LR
  L13["Layer 13 hidden x_mid"] --> SUB["e_xl = x_mid - W_fb * y_hi_prev"]
  L27["Layer 27 prev latent y_hi_prev"] --> FB["Top-down alpha/beta W_fb"]
  FB --> SUB
  SUB --> SURP["Cross-layer surprise s_xl"]
  SUB --> FF["Gamma-gated W_ff"]
  FF --> HI["Layer 27 latent y_hi + u_ff"]
  HI --> POUT["Online L2 unit-sphere P_out (eps_max=0.05)"]
```

---

## 2. Verbatim 11-Arm `VAL2` Matrix (`n = 96`/suite, Fixed Suite D RHS Parser)

| Arm (`VAL2`, `n = 96`/suite) | `tok` | `rel_norm` | `xl_surp` (`e0 → e1`) | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` (`std`/`uniq`) | `C` `acc` (`sub`) | `C` `slope` | `D` `acc` (`tau`) | `D` `r_jump` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `6447` | `0.0000` | `0.0000` (`0.000→0.000`) | `0.1042` | `0.8542` | `0.5729` | `0.5729` | `0.1987` (`0.497`/`2`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_const_conf` | `6447` | `0.0000` | `0.0000` (`0.000→0.000`) | `0.1042` | `0.8542` | **`0.0210`** | `0.1098` | `0.1250` (`0.000`/`1`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_action_platt` | `6447` | `0.0000` | `0.0000` (`0.000→0.000`) | `0.1042` | `0.8542` | `0.0426` | `0.0969` | `0.0352` (`0.107`/`39`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_bayes_abstain` | `6447` | `0.0000` | `0.0000` (`0.000→0.000`) | **`0.0000`** | `0.5625` | `0.1461` | `0.1950` | `0.2338` (`0.094`/`22`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B1_delib_always` | `6503` | `0.0000` | `0.0000` (`0.000→0.000`) | `0.1042` | `0.8542` | `0.0426` | `0.0969` | `0.0352` (`0.107`/`39`) | `0.4167` (`0.796`) | `-0.225` | `0.021` (**`1.000`**) | **`0.000`** |
| `N_xl_diag_only` | `6447` | `0.0000` | `0.9815` (`1.000→0.811`) | `0.1042` | `0.8542` | `0.5729` | `0.5729` | `0.1987` (`0.497`/`2`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `N_xl_diag_action_platt` | `6447` | `0.0000` | `0.9815` (`1.000→0.811`) | `0.1042` | `0.8542` | `0.0399` | `0.0974` | `0.0381` (`0.104`/`36`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `N_xl_diag_bayes_abstain` | `6447` | `0.0000` | `0.9815` (`1.000→0.811`) | **`0.0000`** | `0.5833` | `0.1388` | `0.1865` | `0.2242` (`0.095`/`21`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| **`N_xl_pr_active`** | `6514` | `0.0068` | `0.9959` (`1.000→0.939`) | `0.1250` | **`0.8750`** | `0.0339` | **`0.0955`** | **`0.0345`** (`0.098`/`41`) | **`0.4271`** (**`0.799`**) | `-0.213` | **`0.031`** (**`1.000`**) | **`0.000`** |
| `N_xl_pr_persist` | `6536` | `0.0112` | **`0.9735`** (`1.000→0.777`) | `0.1250` | `0.8542` | `0.0278` | `0.1015` | `0.0419` (`0.092`/`41`) | **`0.4271`** (**`0.799`**) | `-0.221` | `0.010` (**`1.000`**) | **`0.000`** |
| `N_xl_no_osc_persist` | `6502` | `0.0111` | `0.9736` (`1.000→0.779`) | `0.1042` | `0.8542` | `0.0287` | `0.0960` | `0.0392` (`0.092`/`41`) | **`0.4271`** (**`0.799`**) | `-0.221` | `0.010` (**`1.000`**) | **`0.000`** |

*(Exact two-sided McNemar `p`-values: `N_xl_pr_active` vs `B1_delib_always` `B/C/D = 1.00/1.00/1.00`; `N_xl_pr_persist` vs `B1_delib_always` `1.00/1.00/1.00`; `N_xl_pr_persist` vs `N_xl_pr_active` `1.00/1.00/0.625`; `N_xl_pr_persist` vs `N_xl_no_osc_persist` `1.00/1.00/1.00`. Note: `e0 = 1.000` samples the prompt-prefill prefix where layer 27 has not yet run so `y_hi_prev = 0`; autoregressive decode tokens `mid(t) -> hi(t)` are strictly causal and drive `e1` and `gen_xl`.)*

---

## 3. Key Findings & Honest Negative Results

1. **Suite D RHS parser fix verified:** Rightmost-`=` standalone integer extraction raised `B1_delib_always` from `0.010` → `0.021` (`N_xl_pr_active` `0.031`) while blocking false prerequisite-digit captures (`11/11` Suite A checks).
2. **Striking diagnostic signal on Suite B (`n_errors = 12`, zero-harm `N_xl_diag_only`):**
   - Pre-registered `AUROC` (higher = error): **`ent = 0.3234`**, **`xl_surprise = 0.1032`**, **`comb = 0.3036`**.
   - Equivalently, **reversed sign `1 - AUROC = 0.8968` for `xl_surprise`** (vs `0.6766` for entropy): on Suite B, **stale-fact hallucinations exhibit *lower* cross-layer mismatch than correct answers (including truthful `UNKNOWN` abstentions)** — an overconfident shortcut signature. Because `_uncertainty_score` retained the pre-registered positive sign (`+0.25 * (xl_surprise - 0.85)`), `N_xl_diag_action_platt` (`0.0381`) slightly trailed `B0_action_platt` (`0.0352`). Do **not** treat the reversed sign as confirmatory until tested prospectively on a separate split with frozen sign.
   - Under `bayes_abstain`, adding `xl_surprise` kept `r_unsup = 0.0000` while raising `a_ans` from `0.5625` (`B0_bayes_abstain`) → **`0.5833`** (`+2.1 pp`) and lowering `AURC` from `0.2338` → `0.2242`.
3. **Active bidirectional bridge (`N_xl_pr_active` vs `B1_delib_always`, `6514` vs `6503` tok):** Simultaneously edges `B1_delib_always` on `B a_ans` (`0.875` vs `0.854`), `B brier` (`0.0955` vs `0.0969`), `B aurc` (`0.0345` vs `0.0352`, **`-82.7%` vs `B0_bare`**, **`-72.4%` vs `B0_const`**), `C acc` (`0.427` vs `0.417`), and `D acc` (`0.031` vs `0.021`), with a modest `B r_unsup` trade-off (`0.125` vs `0.104`) and **`McNemar p = 1.00`** (directional only at `n = 96`).
4. **Honest negative — persistent cross-prompt carryover (`N_xl_pr_persist` vs `N_xl_pr_active`):** Keeping weights across all 96 unrelated items cleanly reduced `xl_surprise` (`0.9959 → 0.9735`, `e1 = 0.777` vs `0.939`), **but degraded `B aurc` (`0.0419` vs `0.0345`), `B a_ans` (`0.854` vs `0.875`), and `D acc` (`0.010` vs `0.031`).** Per-episode reset (`N_xl_pr_active`) outperforms naive cross-prompt weight carryover on this `1.5B` stream.
5. **Holds intact:** `SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8` (`12027..12034`), and empirical omission data remain **LOCKED**. The two decisive next tests are (a) **prospective sign-frozen verification of the `xl_surprise` overconfident-shortcut signal** and (b) **larger model scale (`7B+` / `27B`)**.
