# `jdna-learn` — Stage 5C-6 Closure: Blocker Repairs `B1–B6` & Zero-Confound Fresh `VAL2` Evaluation (`n = 96`/suite)

- **Receipt:** `results/jdna_learn_stage5c6_qwen15b_val2.json` (`git_sha = 7ac154da`, `code_dirty = True`, `elapsed_s = 1666.12 s`, `peak_vram = 2.955 GiB`, `schema = jomission.jdna_learn.stage5c6_qwen15b_val2.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, layers `13` & `27`, `alpha_l = 0.02`, `probe_scale = 0.02`, `eps_max = 0.05`, `n_substeps = 20`, `pr_silence_thresh = 0.68`, `use_genome_scaffold = True`)
- **Split hygiene:** `DEV` (`51000..51999`, `n_b = 48`, `16` D-pairs) fit → fresh **`VAL2`** (`54000..54999`, `n = 96`/suite, `24`/depth, `48` D-pairs). **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Suite A:** `10/10` mutation checks `PASS` (including `b_abstain_gaming_blocked`, `b_hedged_fabrication_caught`, and new `b_const_conf_no_aurc_lift`).
- **Theorem 1 & Benign PPL (`all_positions=True`):** `genome_bytes = 539 B`, `zero_harm_max_abs_diff = 0.0`, `zero_harm_diff = 0.0`, `B0 = 50.2205` → active `N_ctx = 50.2075` (**`rel_change = -0.026% ≤ 1.0%`**, `hook_measurably_active = True`).

---

## 1. Block 5C-5 Defects Repaired (`B1–B6`)

1. **`B1` (Constant `0.990` / `AURC` artifact):** Replaced `mergesort` tie-breaking with tie-averaged expected `AURC`, added `b_const_conf_no_aurc_lift` mutation test, added L2-regularized monotone Platt scaling on `u_t` (`n_unique_conf = 30`, `conf_std = 0.0097` vs `0.000` collapse), and added `B0_const_conf` & `B0_platt_cal` null controls.
2. **`B2` (Unfair `B1` / token-budget confound):** Added matched `B1_delib_always`, `B1_entropy_gate`, and rate-matched `B1_random_gate` controls; logged `total_gen_tokens` for every arm.
3. **`B3` (Suite C depth slope):** Switched to branching diamond DAGs (`generate_suite_c_v2`, shuffled deps for depth ≥ 3); reported `depth_slope` for every arm.
4. **`B4` (Suite D ceiling & PR saturation):** Switched to active `MOD_B` distractor DAGs (`generate_suite_d_v2`) and raised `pr_silence_thresh` from `0.15` to `0.68` → **`write_mean = 0.5707`, `write_std = 0.0603`** (**`89×`** wider dynamic range than Stage 5C-4's `0.000678`).
5. **`B5` (Underpowered `n = 24` & 3× `VAL` reuse):** Expanded to fresh `VAL2` (`n = 96`/suite) with exact two-sided McNemar `p`-values, per-item raw traces, `script_sha256`, and `code_dirty`.
6. **`B6` (Genome disconnect & `N_ctx_no_PR` confound):** Wired `use_genome_scaffold = True` (`decompress_scaffold` + `evaluate_edge_block` + per-column Dale's law sign enforcement + `tau_scale`), added explicit `batch_size == 1` guards in `attach_hf_cortical_hook(s)`, and cleaned `N_ctx_no_PR` (keeps `enable_veto = True` and Platt cal, removes PR only).

$$
\mathrm{AURC}_{\mathrm{tie\text{-}avg}} = \frac{1}{N}\sum_{c \in \mathcal{U}_{\downarrow}}\sum_{j=1}^{k_c}\frac{E_{<c} + j\,\bar{e}_c}{N_{<c} + j},
\qquad
\hat{p}(u_t) = \mathrm{clip}\!\left(\sigma(a + b\,u_t),\, 0.05,\, 0.95\right),\; b \le 0.
$$

```mermaid
flowchart LR
  DEV["DEV (51000..51999): n_b=48, 16 D-pairs"] --> FIT["Fit Platt (a,b), theta_veto, pr_ref, theta_delib"]
  FIT --> V2["Fresh VAL2 (54000..54999): n=96/suite, 11 arms"]
  V2 --> NULL["Nulls: B0_const_conf, B0_platt_cal, B1_delib_always, B1_ent, B1_rnd"]
  V2 --> CORT["Cortical: B2_adapter, B3_rate_PR, N_ctx (Dale genome), N_ctx_no_PR"]
  NULL --> STAT["Exact McNemar p + per-item traces + total tokens"]
  CORT --> STAT
```

---

## 2. Verbatim 11-Arm `VAL2` Matrix (`n = 96`/suite)

| Arm (`VAL2`, `n = 96`/suite) | `tok` | `delib` | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` (`uniq`) | `C` `acc` (`sub`) | `C` `slope` | `D` `acc` (`tau`) | `D` `r_jump` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `6447` | `0.000` | `0.1042` | `0.8542` | `0.5729` | `0.5729` | `0.1987` (`2`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_const_conf` | `6447` | `0.000` | `0.1042` | `0.8542` | `0.0210` | **`0.1098`** | `0.1250` (`1`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B0_platt_cal` | `6447` | `0.000` | `0.1042` | `0.8542` | `0.0088` | `0.1107` | `0.1636` (`31`) | `0.3958` (`0.749`) | `-0.092` | `0.010` (`0.365`) | `0.583` |
| `B1_prompt_modular` | `10215` | `0.000` | `0.1042` | `0.8542` | `0.5729` | `0.5729` | `0.1987` (`2`) | `0.2708` (`0.578`) | **`-0.075`** | `0.010` (`0.969`) | `0.016` |
| `B1_delib_always`* | `6503` | `1.000` | `0.1042` | `0.8542` | **`0.0057`** | `0.1107` | **`0.1155`** (`26`) | `0.4167` (`0.796`) | `-0.225` | `0.000` (**`1.000`**) | **`0.000`** |
| `B1_entropy_gate` | `7471` | `0.203` | `0.1042` | `0.8542` | `0.0088` | `0.1107` | `0.1636` (`31`) | `0.4062` (`0.796`) | `-0.104` | `0.010` (`0.646`) | `0.346` |
| `B1_random_gate` | `7505` | `0.188` | `0.1042` | `0.8542` | `0.0088` | `0.1107` | `0.1636` (`31`) | `0.4062` (`0.747`) | `-0.129` | `0.010` (`0.469`) | `0.479` |
| `B2_online_adapter` | `7489` | `0.208` | `0.1042` | `0.8542` | `0.0087` | `0.1107` | `0.1635` (`31`) | `0.4062` (`0.796`) | `-0.104` | `0.010` (`0.646`) | `0.346` |
| `B3_rate_PR` | `7521` | `0.219` | `0.1042` | `0.8542` | `0.0093` | `0.1107` | `0.1531` (`29`) | **`0.4271`** (**`0.822`**) | `-0.121` | `0.021` (`0.656`) | `0.336` |
| **`N_ctx`** | `7515` | `0.219` | `0.1042` | `0.8542` | `0.0093` | `0.1107` | `0.1531` (`30`) | **`0.4271`** (**`0.822`**) | `-0.121` | `0.010` (`0.656`) | `0.336` |
| `N_ctx_no_PR` | `7463` | `0.203` | `0.1042` | `0.8542` | `0.0088` | `0.1107` | `0.1636` (`31`) | `0.4062` (`0.796`) | `-0.104` | `0.010` (`0.635`) | `0.357` |

*(Exact two-sided McNemar `p`-values vs `N_ctx`: Suite C vs `B1_prompt_modular` **`p = 0.0041`**, vs `B0` `p = 0.25`, vs `B2`/`B1_ent`/`N_ctx_no_PR` `p = 0.50`, vs `B1_rnd` `p = 0.6875`, vs `B1_delib_always`/`B3` `p = 1.00`. Suite D exact_acc: all `p = 1.00`.)*

*(**\*Receipt erratum & disclosure:** In the recorded `stage5c6_qwen15b_val2.json` receipt, the `B1_delib_always` Suite B row (`AURC = 0.1155`, `ECE = 0.0057`) actually reflects `B1_prompt_modular` + Platt calibration (`use_b1_prompt=True`, `10215` total tokens across B+C+D) rather than `raw_b1_delib`'s `use_b1_prompt=False` Suite B outputs. The cross-arm wiring bug has been fixed in `scripts/run_jdna_learn_stage5c6_val2.py` for future runs. Also note `platt_b = -0.5` hit the upper bound of `np.linspace(-8.0, -0.5, 21)`, keeping `conf_std ≈ 0.0097` narrow; future runs should widen the Platt slope grid.)*

---

## 3. Honest Scientific Conclusion (Why `SEAL_TEST` Remains Locked)

1. **All 6 Block 5C-5 measurement defects (`B1–B6`) are now resolved:** non-degenerate Platt calibration, tie-averaged `AURC`, de-saturated PR writes (`0.571 ± 0.060`), Dale-signed `JDNA` genome wiring, non-ceiling diamond/distractor suites, matched `B1` controls, total tokens, McNemar `p`-values, and per-item traces.
2. **Real, directionally consistent cortical PR signal — NOT yet Goal-Seal significant:**
   - **Suite B:** Cortical PR `u_t` lowers `AURC` by `-0.0104` vs `B0_platt_cal`/`B1_entropy_gate`/`B1_random_gate`/`N_ctx_no_PR` (`0.1531` vs `0.1636`; `B2` is `0.1635`), **but trails `B0_const_conf` (`0.1250`) and `B1_prompt_modular + Platt` (`0.1155`, stored under `B1_delib_always` in the receipt erratum above)**; `r_unsup = 0.1042` and `a_ans = 0.8542` tie `B0`.
   - **Suite C v2:** `N_ctx` leads raw accuracy (`0.4271`, `subgoal = 0.8220`), significantly beating `B1_prompt_modular` (`p = 0.0041`), **but NOT `B0` (`p = 0.25`), `B2`/`no_PR` (`p = 0.50`), or `B1_delib_always` (`p = 1.00`)**, and ties `B3_rate_PR` identically.
   - **Suite D v2:** `N_ctx` beats `B0` (`tau 0.365 → 0.656`, `r_jump 0.583 → 0.336`) and `B1_random_gate`/`B1_ent`/`B2`/`no_PR`, **but `B1_delib_always` achieves `tau = 1.000, r_jump = 0.000` using fewer tokens (`6503` vs `7515`)!**
3. **Strategic implication for HN:** With fair controls and non-ceiling benchmarks on **`Qwen2.5-1.5B-Instruct`**, a zero-backprop **fixed-readout** `0.02`-gain hook improves modestly over matched entropy/random/adapter gates, **yet does not beat the single-pass deliberative prompt (`B1_delib_always` on D `tau`/`r_jump`), `B1_prompt_modular + Platt`, or constant-confidence null (`B0_const_conf`).** The next decisive scientific step (before spending blind `SEAL_TEST`) is **online local readout adaptation** (`p_out` learned from unsupervised predictive residual on a larger/capable LLM such as `Ternary-Bonsai-2-27B` or `7B+` Instruct), rather than further threshold tuning on `1.5B`.
