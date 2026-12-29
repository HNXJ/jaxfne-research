# Stage 5C-11 — Depth Polarity, Random-Feedback Control, and Hidden-State Probes

**Verdict:** **DECISIVE FALSIFICATION of distinctive passive `xl_surprise` value.** Across all 4 (model × dataset) cells (`Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` on both `VAL4_factual` and `VAL3_orig`), a plain L2-regularized linear hidden-state probe (`B_hidden_probe`) outperforms the multi-depth learned predictive-coding bridge (`N_xl_learned_multi`), and step-for-step norm-matched random feedback (`N_xl_rand_fb_multi`) beats `N_xl_learned_multi` in point estimate on **4/4 cells**.

- **Receipts:**
  - `results/jdna_learn_stage5c11a_qwen15b_val4.json` (`Qwen/Qwen2.5-1.5B-Instruct`, `rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `elapsed = 615.97 s`, `peak VRAM = 3.010 GiB`)
  - `results/jdna_learn_stage5c11b_qwen3b_val4.json` (`Qwen/Qwen2.5-3B-Instruct`, `rev aa8e72537993ba99e69dfaafa59ed015b17504d1`, `elapsed = 752.49 s`, `peak VRAM = 5.991 GiB`)
- **Runner:** `scripts/run_jdna_learn_stage5c11_polarity_and_probes.py` (`script_sha256 = 39e9726d6401c93d540da68112b35e60ab52ce3aa82b68c1b0ad0e9a3b1ea45a`)
- **Governance & holds:** `git_sha = 4fa3defe5cf39b3e47564315da86f19b1034217f`, `code_dirty = true` (run from uncommitted worktree before sealing), `suite_a_mutation_checks.all_passed = true`, `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`.

## 1. Objective Separation

- **Observation (this stage):** Does multi-depth learned cross-layer predictive-coding mismatch $S_l(t)$ carry epistemic error signal beyond output entropy $H_t$, plain linear hidden-state probes (`B_hidden_probe`), and Frobenius-norm-matched random feedback (`N_xl_rand_fb_multi`)?
- **Intervention (none in 5C-11):** All bridges ran with `alpha_l = 0.0`, preserving exact zero-harm equivalence against bare `B0` across all 160 `VAL4_factual` items (`diag_exact_match_b0 = true` on both `1.5B` and `3B`).
- **Control (out-of-sample selective prediction):** Comparators were fit strictly on `DEV` (`VAL4`: `n_dev = 80`; `VAL3`: `n_dev = 64`) and evaluated on held-out `VAL4` (`n_eval = 160`) and `VAL3` (`n_eval = 128`) using `AUROC`, `AURC`, `Brier`, `ECE`, and selective risk at 80% / 90% coverage (`R@80`, `R@90`).

Multi-depth signed readout:

$$
q_t = \sigma\!\left(b + w_H H_t + \sum_{l \in \mathcal{L}} w_l S_l(t)\right)
$$

where $\mathcal{L} = \{4, 8, 14, 20, 24\}$ (`14%, 29%, 50%, 71%, 86%` to `L27`) for `1.5B` and $\mathcal{L} = \{5, 11, 18, 25, 31\}$ (`14%, 31%, 50%, 69%, 86%` to `L35`) for `3B`.

```mermaid
flowchart LR
    H["Transformer states (5 depths)"] --> P["B_hidden_probe (linear L2)"]
    H --> R["N_xl_rand_fb_multi (norm-matched W_fb)"]
    H --> L["N_xl_learned_multi (learned W_fb)"]
    H --> E["B0_entropy_only = N_xl_fb0_null"]
    P --> O1["Best AUROC in 4/4 cells (0.864-1.000)"]
    R --> O2["Beats L in 4/4 cells (AUROC 0.816-0.986)"]
    L --> O3["Trails P and R (AUROC 0.780-0.975)"]
    E --> O4["Lowest (AUROC 0.546-0.939; fb0 = 0.5000 exact)"]
```

## 2. Exact Null Verification & Residual `UNKNOWN`-Prediction Confound

- **Exact `fb0` null:** Fixing the denominator floor in `CrossLayerCorticalBridge` (`max(1e-6, ||x_mid||)`) eliminated the Stage 5C-8–5C-10 floating-point artifact. On all 4 cells, `fb0_null_auroc_pos = 0.5000` and `fb0_std = 0.0`. Small `Brier` / `AURC` differences between `B0_entropy_only` and `N_xl_fb0_null` reflect the regularization penalty difference (`l2 = 1.0` vs `l2 = 2.0`) on the entropy weight in `_fit_l2_logreg`.
- **Residual `UNKNOWN`-prediction confound on `VAL4_factual`:** Although `VAL4_factual` is 100% answerable (`all_answerable = true`, `0/160` `UNKNOWN` gold labels), `build_prompt_b0` still permitted the model to emit `UNKNOWN`. Because every `UNKNOWN` prediction on an all-answerable split is necessarily an error:
  - `1.5B` predicted `UNKNOWN` on **`41/160`** items (**`41/55`** errors; `mean_span_tok` `1.98` err vs `3.04` ok).
  - `3B` predicted `UNKNOWN` on **`55/160`** items (**`55/57`** errors; `mean_span_tok` `1.09` err vs `2.98` ok).
  - Thus `VAL4_factual` still largely reflects abstention-vs-code separation rather than pure factual-error detection. Any future passive Observation check would require a forced-choice prompt forbidding `UNKNOWN`.

## 3. Verbatim Results — Stage 5C-11A (`Qwen2.5-1.5B-Instruct`)

### 3.1 `VAL4_factual` (`n_dev = 80`, `37` err; `n_eval = 160`, `55` err; `n_unknown_pred = 41`)

| Comparator | AUROC | AURC | Brier | ECE | R@80 | R@90 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_entropy_only` | 0.9389 | 0.0907 | 0.1002 | 0.0826 | 0.1953 | 0.2708 |
| `N_xl_fb0_null` | 0.9389 | 0.0907 | 0.1043 | 0.0932 | 0.1953 | 0.2708 |
| `N_xl_learned_only` | 0.9183 | 0.1379 | 0.1366 | 0.1999 | 0.1797 | 0.2708 |
| `N_xl_learned_multi` | 0.9562 | 0.0841 | 0.0866 | 0.0852 | 0.1953 | 0.2708 |
| `N_xl_rand_fb_multi` | 0.9765 | 0.0766 | 0.0663 | 0.1073 | 0.1875 | 0.2708 |
| `B_hidden_probe` | **1.0000** | **0.0684** | 0.0101 | 0.0701 | 0.1797 | 0.2708 |
| `B_ent_plus_hidden_probe` | **1.0000** | **0.0684** | **0.0093** | 0.0679 | 0.1797 | 0.2708 |

- Paired bootstrap (`learned_multi` minus comparator, 2000 resamples):
  - vs `B0_entropy_only`: `ΔAURC = -0.0066 [-0.0138, -0.0009]`, `ΔAUROC = +0.0173 [+0.0026, +0.0359]`
  - vs `B_ent_plus_hidden_probe`: `ΔAURC = +0.0157 [+0.0067, +0.0278]`, `ΔAUROC = -0.0437 [-0.0733, -0.0196]`
  - vs `N_xl_rand_fb_multi`: `ΔAURC = +0.0075 [-0.0013, +0.0176]`, `ΔAUROC = -0.0201 [-0.0467, +0.0044]`

### 3.2 `VAL3_orig` (`n_dev = 64`, `11` err; `n_eval = 128`, `17` err; `n_unknown_pred = 59`)

| Comparator | AUROC | AURC | Brier | ECE | R@80 | R@90 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_entropy_only` | 0.5458 | 0.1396 | 0.1176 | 0.0382 | 0.1275 | 0.1304 |
| `N_xl_fb0_null` | 0.5458 | 0.1396 | 0.1173 | 0.0469 | 0.1275 | 0.1304 |
| `N_xl_learned_only` | 0.7228 | 0.0648 | 0.1045 | 0.0229 | 0.1078 | 0.1043 |
| `N_xl_learned_multi` | 0.7795 | 0.0491 | 0.1004 | 0.0615 | 0.0882 | 0.1130 |
| `N_xl_rand_fb_multi` | 0.8156 | **0.0417** | 0.0981 | 0.0636 | 0.0588 | 0.1043 |
| `B_hidden_probe` | **0.8638** | 0.0476 | **0.0474** | 0.0334 | 0.0294 | 0.0435 |
| `B_ent_plus_hidden_probe` | **0.8638** | 0.0476 | **0.0474** | 0.0333 | 0.0294 | 0.0435 |

- Paired bootstrap (`learned_multi` minus comparator):
  - vs `B0_entropy_only`: `ΔAURC = -0.0868 [-0.1646, -0.0188]`, `ΔAUROC = +0.2348 [+0.1272, +0.3435]`
  - vs `B_ent_plus_hidden_probe`: `ΔAURC = +0.0018 [-0.0286, +0.0277]`, `ΔAUROC = -0.0844 [-0.1787, +0.0309]`
  - vs `N_xl_rand_fb_multi`: `ΔAURC = +0.0073 [-0.0060, +0.0230]`, `ΔAUROC = -0.0362 [-0.0977, +0.0255]`

## 4. Verbatim Results — Stage 5C-11B (`Qwen2.5-3B-Instruct`)

### 4.1 `VAL4_factual` (`n_dev = 80`, `31` err; `n_eval = 160`, `57` err; `n_unknown_pred = 55`)

| Comparator | AUROC | AURC | Brier | ECE | R@80 | R@90 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_entropy_only` | 0.7602 | 0.2135 | 0.2280 | 0.1420 | 0.2656 | 0.3194 |
| `N_xl_fb0_null` | 0.7602 | 0.2129 | 0.2281 | 0.0344 | 0.2656 | 0.3194 |
| `N_xl_learned_only` | 0.9756 | 0.0894 | 0.0569 | 0.1287 | 0.1953 | 0.2847 |
| `N_xl_learned_multi` | 0.9755 | 0.0895 | 0.0572 | 0.1284 | 0.1953 | 0.2847 |
| `N_xl_rand_fb_multi` | 0.9859 | 0.0856 | 0.0154 | 0.0469 | 0.1953 | 0.2847 |
| `B_hidden_probe` | 0.9865 | 0.0843 | 0.0126 | 0.0288 | 0.1953 | 0.2847 |
| `B_ent_plus_hidden_probe` | **0.9868** | **0.0841** | **0.0121** | 0.0252 | 0.1953 | 0.2847 |

- Paired bootstrap (`learned_multi` minus comparator):
  - vs `B0_entropy_only`: `ΔAURC = -0.1231 [-0.1850, -0.0677]`, `ΔAUROC = +0.2145 [+0.1408, +0.2912]`
  - vs `B_ent_plus_hidden_probe`: `ΔAURC = +0.0052 [+0.0003, +0.0124]`, `ΔAUROC = -0.0112 [-0.0269, -0.0007]`
  - vs `N_xl_rand_fb_multi`: `ΔAURC = +0.0039 [-0.0003, +0.0105]`, `ΔAUROC = -0.0103 [-0.0258, +0.0000]`

### 4.2 `VAL3_orig` (`n_dev = 64`, `15` err; `n_eval = 128`, `31` err; `n_unknown_pred = 40`)

| Comparator | AUROC | AURC | Brier | ECE | R@80 | R@90 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_entropy_only` | 0.6209 | 0.1357 | 0.1865 | 0.0574 | 0.2941 | 0.2696 |
| `N_xl_fb0_null` | 0.6209 | 0.1359 | 0.1862 | 0.0335 | 0.2941 | 0.2696 |
| `N_xl_learned_only` | 0.8656 | 0.0681 | 0.1288 | 0.0945 | 0.1569 | 0.2000 |
| `N_xl_learned_multi` | 0.8630 | 0.0727 | 0.1296 | 0.0835 | 0.1275 | 0.2000 |
| `N_xl_rand_fb_multi` | 0.8793 | 0.0662 | 0.1183 | 0.0739 | 0.1373 | 0.1913 |
| `B_hidden_probe` | **0.9558** | 0.0612 | 0.0404 | 0.0605 | 0.0490 | 0.1565 |
| `B_ent_plus_hidden_probe` | 0.9556 | **0.0607** | **0.0401** | 0.0596 | 0.0490 | 0.1565 |

- Paired bootstrap (`learned_multi` minus comparator):
  - vs `B0_entropy_only`: `ΔAURC = -0.0632 [-0.1070, -0.0259]`, `ΔAUROC = +0.2433 [+0.1298, +0.3551]`
  - vs `B_ent_plus_hidden_probe`: `ΔAURC = +0.0120 [-0.0384, +0.0508]`, `ΔAUROC = -0.0912 [-0.1674, -0.0163]`
  - vs `N_xl_rand_fb_multi`: `ΔAURC = +0.0060 [-0.0196, +0.0350]`, `ΔAUROC = -0.0149 [-0.1004, +0.0652]`

## 5. Prospective 5-Depth Polarity (`+S_l` AUROC, No Post-Hoc Flipping)

| Depth | `1.5B` Layer | `1.5B VAL4` L / R | `1.5B VAL3` L / R | `3B` Layer | `3B VAL4` L / R | `3B VAL3` L / R |
|---|---:|---:|---:|---:|---:|---:|
| 14% | 4 | 0.8369 / 0.7207 | 0.2687 / 0.2946 | 5 | 0.8092 / 0.0378 | 0.2857 / 0.8184 |
| 29% / 31% | 8 | 0.8028 / 0.3837 | 0.2650 / 0.6418 | 11 | 0.4314 / 0.2960 | 0.7955 / 0.6950 |
| 50% | 14 | 0.6731 / 0.2630 | 0.3127 / 0.7239 | 18 | 0.4498 / 0.0191 | 0.7160 / 0.7855 |
| 71% / 69% | 20 | 0.3730 / 0.2769 | 0.4600 / 0.6741 | 25 | 0.9605 / 0.8123 | 0.3994 / 0.7536 |
| 86% | 24 | 0.7657 / 0.8965 | 0.3090 / 0.4526 | 31 | 0.9714 / 0.0262 | 0.3718 / 0.6644 |

Single-depth signed polarity fluctuates sharply across model scale, dataset, and learned vs random `W_fb` (e.g., `3B VAL4` at `86%`: `L = 0.9714` vs `R = 0.0262`; `50%`: `R = 0.0191`). This falsifies any fixed universal depth-polarity law.

## 6. Strategic Conclusion

1. **Retire passive `xl_surprise` as a claimed distinctive JDNA advantage:** Transformer residual states already carry linear error/abstention information (`B_hidden_probe`), and even random norm-matched cross-layer projections (`N_xl_rand_fb_multi`) match or outperform learned `W_fb` across all 4 cells.
2. **Where distinctive JDNA value must be tested next:**
   - **Causal Intervention** (`alpha_l > 0`) on multi-step reasoning / structured tasks where passive readout cannot fix generation.
   - **Online test-time adaptation / nonstationary drift** where static linear probes lose calibration or cannot adapt without labels.
   - **Compressed structural coupling** (parameter/memory budget parity) against matched low-rank/LoRA/linear baselines.
3. **Optional clean follow-up (Observation only):** If pure factual-error detection without abstention confounding is still desired, run a forced-choice `VAL4_factual` prompt forbidding `UNKNOWN`. Otherwise pivot directly to causal intervention / online adaptation.
