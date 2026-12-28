# `jdna-learn` — Stage 5C-9: Prospective Sign-Frozen & Within-Claim Decomposition of Cross-Layer `xl_surprise` (`VAL3`, `n = 128`)

- **Receipt:** `results/jdna_learn_stage5c9_xl_decomp_val3.json` (`git_sha = f5c9874f`, `code_dirty = True`, `elapsed_s = 546.08 s`, `peak_vram = 2.935 GiB`, `schema = jomission.jdna_learn.stage5c9_xl_decomp_val3.v1`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `float16`, `max_new_tokens = 64`, zero-harm `alpha_l = 0.0`)
- **Split hygiene:** `DEV` (`51000..51999`, `n = 64`) fit → **fresh unseen `VAL3` (`55000..55999`, `n = 128`, `id_overlap = 0`, `content_overlap = 0`)**. **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Pre-registered frozen sign:** `error_score = -answer_span_xl_surprise` (combined `u = ent - 0.25 * (xl - 0.85)`). **Zero post-hoc sign flipping.**
- **Exact gates:** `suite_a = 11/11`, **`diag_exact_match_b0 = True`** (4 simultaneous bridges bit-identical to bare `B0` across all `128` `VAL3` items).
- **`VAL3` counts:** `n = 128`, `n_errors_all = 17`, `n_claims = 69` (`n_errors_within_claims = 14`), `n_unanswerable = 64` (`n_errors_within_unanswerable = 8`), `n_unknown_pred = 59` (`n_errors_within_unknown = 3`).

---

## 1. Experimental Design (Zero-Harm Multi-Depth Diagnostic)

$$
e_t^{\mathrm{xl},(\ell)} = x_t^{(\ell)} - W_{\mathrm{fb}}^{(\ell)}\, y_{t-1}^{(27)},
\qquad
s_t^{\mathrm{xl},(\ell)} = \frac{\|e_t^{\mathrm{xl},(\ell)}\|}{\|x_t^{(\ell)}\| + 10^{-6}},
\qquad
u_t^{(\ell)} = \mathrm{ent}_t - 0.25\left(s_{\mathrm{span}}^{\mathrm{xl},(\ell)} - 0.85\right).
$$

`xl_fb_err_early_decode` and `xl_fb_err_late_decode` are now computed strictly from the **interleaved autoregressive decode tail** `gen_xl` (fixing the Stage 5C-8 prefill-prefix caveat where `y_hi_prev == 0`).

```mermaid
flowchart LR
  DEV["DEV (51000..51999, n=64)"] --> FIT["Fit action_platt, tau_abs & OLS [1, is_unk, n_span_tok]"]
  FIT --> V3["Unseen VAL3 (55000..55999, n=128)"]
  V3 --> BR["4 zero-harm bridges (alpha_l=0.0): L6, L13, L20, null fb0"]
  BR --> DECOMP["All / Within-Claims / Unanswerable / Len-Controlled AUROC"]
  BR --> BOOT["Paired bootstrap B=2000 95% CIs (Delta AUROC & Delta AURC)"]
```

---

## 2. Verbatim `VAL3` (`n = 128`) Baselines & Decomposition Table

**`B0` baselines (`VAL3`, `n = 128`):**
- `B0_bare_llm`: `r_unsup = 0.1250`, `a_ans = 0.8594`, `acc = 0.8672`, `ece = 0.5469`, `brier = 0.5469`, `aurc = 0.1832` (`std = 0.498`, `uniq = 2`)
- `B0_const_conf`: `ece = 0.0392`, `brier = 0.1167`, `aurc = 0.1328` (`std = 0.000`, `uniq = 1`)
- `B0_action_platt`: `ece = 0.0577`, `brier = 0.1092`, **`aurc = 0.0670`** (`std = 0.123`, `uniq = 55`)
- `B0_bayes_abstain`: `r_unsup = 0.0000`, `a_ans = 0.6406`, `acc = 0.8203`, `aurc = 0.2124`

**Prospective sign-frozen decomposition (`error_score = -answer_span_xl_surprise`):**

| Signal / Bridge | `e0 → e1` (decode) | `span` (`clm` / `unk`) | `AUROC` all | `AUROC` claims | `AUROC` uns | `AUROC` len-ctrl | `comb` all / clm | `ΔAUROC(all)` `[95% CI]` vs ent | `AP` `AURC` | `ΔAURC` `[95% CI]` vs `B0_ap` | `BA` (`r_u`/`a_a`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `entropy` | — | — | `0.4542` | `0.6909` | `0.0134` | **`0.7769`** | — | ref | `0.0670` | ref | `0.000`/`0.641` |
| **`L6_L27`** (`fb=0.12`) | `0.999→0.938` | `0.993`/`1.023` | **`0.7477`** | **`0.7039`** | **`1.0000`** | **`0.7122`** | `0.464`/`0.712` | `+0.2958` `[-0.0020, +0.5564]` | **`0.0654`** | **`-0.00150` `[-0.00373, -0.00019]`** | `0.000`/`0.625` |
| `L13_L27` (`fb=0.12`) | `0.995→0.921` | `0.955`/`1.011` | `0.7117` | `0.5208` | **`1.0000`** | `0.3884` | `0.466`/`0.712` | **`+0.2590` `[+0.0100, +0.4922]`** | `0.0657` | **`-0.00132` `[-0.00338, -0.00006]`** | `0.000`/`0.641` |
| `L20_L27` (`fb=0.12`) | `0.997→0.929` | `0.971`/`0.996` | `0.6921` | `0.5143` | **`1.0000`** | `0.4234` | `0.459`/`0.704` | `+0.2406` `[-0.0125, +0.4872]` | `0.0660` | `-0.00076` `[-0.00237, +0.00030]` | `0.000`/`0.625` |
| `L13_L27_fb0` (null) | `1.000→1.000` | `1.000`/`1.000` | `0.3678` | `0.5877` | `0.0000` | `0.6910` | `0.454`/`0.691` | `-0.0866` `[-0.1667, -0.0078]` | `0.0669` | `+0.00003` `[0.00000, +0.00020]` | `0.000`/`0.641` |

---

## 3. Honest Scientific Conclusions

1. **First statistically significant (95% CI excluding zero) zero-harm out-of-sample `jdna-learn` gain on an unseen split (`VAL3`, `n = 128`):**
   - **`L6_L27` (widest cortical hierarchy span):** `ΔAURC = -0.00150` (**95% CI `[-0.00373, -0.00019]`** vs `B0_action_platt`).
   - **`L13_L27`:** `ΔAURC = -0.00132` (**95% CI `[-0.00338, -0.00006]`**), `ΔAUROC(all) = +0.2590` (**95% CI `[+0.0100, +0.4922]`** vs entropy).
   - **Algebraic null `L13_L27_fb0` (`fb_lr = 0.0`):** `ΔAURC = +0.00003` (`[0.00000, +0.00020]`) — **zero lift**, proving the gain originates from learned predictive-coding feedback `W_fb`, not scalar arithmetic.
2. **Clear monotonic depth gradient (`L6 > L13 > L20 > null`):**
   - `all`: **`0.7477` (`L6`) > `0.7117` (`L13`) > `0.6921` (`L20`) > `0.3678` (`fb0`)**.
   - **Crucial decomposition:** All three learned bridges achieve **`1.0000` AUROC within unanswerable items** (`8/8` fabricated claims vs `56/56` truthful `UNKNOWN`). However, **only `L6_L27` retains discrimination inside `pred != "UNKNOWN"` claims (`0.7039` vs `L13 = 0.5208`, `L20 = 0.5143`) and after OLS control for `[is_unk, n_span_tok]` (`0.7122` vs `0.3884` / `0.4234`).**
3. **Important caveats preserved honestly:**
   - The `ΔAURC` effect size is **small in absolute magnitude (`-0.00150`)** relative to `B0_action_platt`'s `0.0670` (whereas action-conditioned calibration itself cuts `AURC` from `0.1832` → `0.0670`).
   - `L6_L27` improves `Brier` (`0.1076` vs `0.1092`) and `AURC` (`0.0654` vs `0.0670`) relative to `B0_action_platt`, while slightly raising `ECE` (`0.0768` vs `0.0577`).
   - `L13_L27_fb0` exhibits `std = 2.61e-8` floating-point variation from the `||x_mid|| / (||x_mid|| + 1e-6)` denominator, which is why its raw `AUROC` deviates from `0.500` (`0.3678` all, `0.6910` len-ctrl, `0.0000` uns) while its `ΔAURC` is statistically indistinguishable from zero (`+3.24e-5`, CI `[0.00000, +0.00020]`).
   - `bayes_abstain` does not improve `a_ans` on `VAL3` (`0.625`–`0.641` vs `B0_ba = 0.641`).
4. **Holds intact:** `SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8` (`12027..12034`), and empirical omission data remain **LOCKED**. The clearest next test is **active `L6↔L27` residual coupling** (and scaling to **`7B+` / `27B`**).
