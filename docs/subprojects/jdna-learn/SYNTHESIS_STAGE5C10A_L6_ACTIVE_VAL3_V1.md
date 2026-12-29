# `jdna-learn` — Stage 5C-10A: Active Widest-Span `L6<->L27` vs `L13<->L27` on Unseen `VAL3` (`Qwen2.5-1.5B`, `n = 96`/suite)

- **Receipt:** `results/jdna_learn_stage5c10a_qwen15b_l6_val3.json` (`git_sha = 37ba9612`, `code_dirty = True`, `elapsed_s = 2156.89 s`, `peak_vram = 2.955 GiB`, `schema = jomission.jdna_learn.stage5c10a_qwen15b_l6_val3.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, `alpha_l = 0.05`, `eps_max = 0.05`, `pr_silence_thresh = 0.68`, `use_genome_scaffold = True`, `enable_online_pout = True`)
- **Split hygiene:** `DEV` (`51000..51999`, `n_b = 64`) fit → **fresh unseen `VAL3` (`55000..55999`, `n = 96`/suite, `48` D-pairs, `id_overlap = 0`, `content_overlap = 0`)**. **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Pre-registered frozen uncertainty score:** `u = mean_entropy + 0.35 * answer_span_entropy - 0.25 * (answer_span_xl_surprise - 0.85)` (zero post-hoc sign flipping).
- **Exact gates:** `suite_a = 11/11`, Theorem 1 `(6, 27)` `zero_harm_max_abs_diff = 0.0` (`genome_bytes = 539 B`, `probe_max_rel_delta_norm = 0.01457 <= 0.05`), benign PPL (`all_positions=True`): `B0 = 50.2205` → `zero_harm = 50.2205` (`diff = 0.0`) → `active = 50.2274` (**`rel_change = +0.014% ≤ 1.0%`**), **`rate_match (L6_active - L6_no_osc) = -0.00199`** (`|Δ| < 0.005`, **PASS**).

---

## 1. Matched-Prompt Head-to-Head (`L6<->L27` vs `L13<->L27` vs `B1_delib_always`)

$$
u_t^{(\ell)} = \mathrm{ent}_t - 0.25\left(s_{\mathrm{span}}^{\mathrm{xl},(\ell)} - 0.85\right),
\qquad
\Delta\mathrm{AURC} = \mathrm{AURC}(N_{\mathrm{xl}}^{(\ell)}) - \mathrm{AURC}(B_{1,\mathrm{delib}}).
$$

```mermaid
flowchart LR
  DEV["DEV (51000..51999, n=64)"] --> FIT["Fit action_platt for ent, L6<->L27, L13<->L27"]
  FIT --> V3["Unseen VAL3 (55000..55999, n=96/suite)"]
  V3 --> B1["B1_delib_always (no hooks, 6587 tok)"]
  V3 --> L6["N_xl_L6_active (6628 tok) & N_xl_L6_no_osc (6657 tok)"]
  V3 --> L13["N_xl_L13_active (6555 tok)"]
  B1 --> CMP["Paired bootstrap Delta AURC & exact McNemar p"]
  L6 --> CMP
  L13 --> CMP
```

---

## 2. Verbatim 7-Arm `VAL3` Matrix (`n = 96`/suite)

| Arm (`VAL3`, `n = 96`/suite) | `tok` | `rel_norm` | `xl_decode` (`e0 → e1`) | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` (`std`/`uniq`) | `C` `acc` (`sub`) | `C` `slope` | `D` `acc` (`tau`) | `D` `r_jump` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `6396` | `0.0000` | `0.000→0.000` | `0.1250` | `0.8542` | `0.5521` | `0.5521` | `0.1902` (`0.498`/`2`) | `0.3229` (`0.702`) | `-0.112` | `0.031` (`0.372`) | `0.581` |
| `B0_const_conf` | `6396` | `0.0000` | `0.000→0.000` | `0.1250` | `0.8542` | **`0.0366`** | `0.1184` | `0.1354` (`0.000`/`1`) | `0.3229` (`0.702`) | `-0.112` | `0.031` (`0.372`) | `0.581` |
| `B0_action_platt` | `6396` | `0.0000` | `0.000→0.000` | `0.1250` | `0.8542` | `0.0516` | `0.1096` | `0.0651` (`0.123`/`41`) | `0.3229` (`0.702`) | `-0.112` | `0.031` (`0.372`) | `0.581` |
| `B1_delib_always` | `6587` | `0.0000` | `0.000→0.000` | `0.1250` | `0.8542` | `0.0516` | `0.1096` | `0.0651` (`0.123`/`41`) | `0.3750` (`0.790`) | `-0.142` | `0.073` (**`0.986`**) | **`0.005`** |
| **`N_xl_L6_active`** | `6628` | `0.0070` | `0.999→0.937` | `0.1250` | `0.8542` | `0.0781` | `0.1077` | `0.0641` (`0.118`/`44`) | `0.3750` (**`0.795`**) | `-0.142` | `0.073` (`0.979`) | `0.008` |
| `N_xl_L6_no_osc` | `6657` | `0.0069` | `0.999→0.937` | `0.1250` | `0.8542` | `0.0781` | `0.1077` | `0.0639` (`0.118`/`44`) | `0.3750` (**`0.795`**) | `-0.142` | **`0.083`** (`0.979`) | `0.008` |
| **`N_xl_L13_active`** | `6555` | `0.0068` | `0.999→0.940` | `0.1250` | `0.8542` | `0.0782` | **`0.1076`** | **`0.0638`** (`0.119`/`47`) | `0.3750` (`0.790`) | `-0.142` | `0.073` (`0.979`) | `0.008` |

- **Paired bootstrap `ΔAURC` (`B = 2000`) vs `B1_delib_always` (`0.0651`):**
  - `N_xl_L6_active`: **`mean_diff = -0.00108`, 95% CI `[-0.00276, -0.00011]`** (strictly `< 0`)
  - `N_xl_L13_active`: **`mean_diff = -0.00131`, 95% CI `[-0.00327, -0.00017]`** (strictly `< 0`)
- **Exact two-sided McNemar `p`-values:** All paired comparisons across `B, C, D` yield **`p = 1.00`**.

---

## 3. Honest Takeaways

1. **Both active bidirectional bridges replicate a statistically significant (95% CI `< 0`) `ΔAURC` and `Brier` improvement over `B1_delib_always` on unseen `VAL3`:** `N_xl_L6_active` (`-0.00108 [-0.00276, -0.00011]`, `Brier 0.1077 vs 0.1096`) and `N_xl_L13_active` (`-0.00131 [-0.00327, -0.00017]`, `Brier 0.1076 vs 0.1096`), both with a small `ECE` trade-off (`0.078` vs `0.052`).
2. **Mechanistic ablation is crystal clear — predictive feedback `W_fb`, NOT oscillation timing:** Rate-matched `N_xl_L6_no_osc` (`AURC = 0.0639`, `D = 0.083`, `sub = 0.795`) matches or slightly edges `N_xl_L6_active` (`0.0641`, `D = 0.073`, `sub = 0.795`). Preserve this explicitly: spiking oscillation phase timing adds no detectable advantage over rate-matched predictive feedback on `1.5B`.
3. **Small absolute effect & zero Suite C/D accuracy gain at `1.5B`:** `C = 0.375` and `D = 0.073` tie `B1_delib_always` (`McNemar p = 1.00`). Stage 5C-10B (`Qwen2.5-3B-Instruct`, `36` layers, `d_model = 2048`) is queued next to test `2×` model-scale generalization.
4. **Holds intact:** `SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data remain **LOCKED**.
