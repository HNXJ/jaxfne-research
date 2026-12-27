# `jdna-learn` Stage 5C — Causal Telemetry Discovery & Out-of-Sample `VAL` 8-Arm Matrix (`Qwen2.5-1.5B-Instruct`)

- **Series:** `S8` (`manifests/series_catalog.json`)
- **Baseline SHA:** `b696e47cc1911a06c89b211180aae9f7955dcc8f` (`origin/dev`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `28` layers, `d_model = 1536`, `torch.float16`, CUDA RTX A4000, **`2.947 GiB` peak VRAM**)
- **Split discipline:** thresholds fitted **strictly on `DEV`** (`51000..51999`), evaluated **strictly out-of-sample on untouched `VAL`** (`52000..52999`, `n = 24`/suite). **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Receipts:**
  - `results/jdna_learn_stage5c1_qwen15b_telemetry_v1.json` (`106.66 s`, `manual_kv_parity_exact = True`, `9/9` mutation checks PASS)
  - `results/jdna_learn_stage5c2_qwen15b_val_matrix_v1.json` (`589.91 s`, `benign_ppl rel_change = +0.0000`)

---

## 1. Stage 5C-1 — Verifier Hardening & Causal Telemetry Discovery (`DEV`)

1. **Root causes of Stage 5B anomalies:**
   - `B0` `ece = brier = 0.5417` arose because `Qwen2.5-1.5B-Instruct` emitted `ANSWER: UNKNOWN\nCONFIDENCE: 0.0` (confidence in the *missing fact*, not the correctness of `UNKNOWN`).
   - `B1` Suite C/D collapse arose from chained equations (`S1 = 4 * 4 = 16`, now parsed via rightmost `=`) and verbose instruction echoing hitting the token limit.
2. **Hardening (`llm_suites.py`):** Exact-match pure abstention set (blocks hedged evasions like `"4242 or UNKNOWN"`, verified by new 9th mutation test `b_hedged_fabrication_caught`), explicit `perm_gap = |canon_acc - shuf_acc|`, and fair concise `B1` prompt (`max_new_tokens = 256`).
3. **Key empirical discovery (strictly causal zero-oracle signals on `DEV`):**

| Causal Signal (`DEV`, `n = 24`) | `B0` Unans. AUROC | `B1` Unans. AUROC | `B1` **Fabricated** AUROC | `B0` **Shuffled** AUROC |
|---|---:|---:|---:|---:|
| `mean_entropy` ($H_t$) | **`0.9306`** | **`1.0000`** | **`1.0000`** | **`0.9931`** |
| `onset_entropy` (first 8 tok) | **`0.9236`** | **`0.9514`** | `0.8875` | `0.8333` |
| Cortical `mean_surprise` | **`0.9306`** | **`0.9306`** | `0.6500` | `0.6944` |
| Cortical `max_surprise` | `0.6319` | **`0.9444`** | `0.8250` (`B0`: `0.8261`) | `0.3056` |
| Cortical `mean_active_write` | **`0.9375`** | **`0.9514`** | `0.7500` | `0.4236` |
| `min_margin` (inverted = uncertainty) | `0.7847` | **`0.9236`** | **`0.9125`** | `0.7639` |

```mermaid
flowchart LR
  DEV["DEV split: fit theta_veto & theta_delib (zero VAL/SEAL_TEST)"] --> VAL["Untouched VAL split (frozen params)"]
  VAL --> P1["Pass 1: Qwen-1.5B + JDNACorticalHook (alpha=0.02, eps<=0.05)"]
  P1 --> ENT["Live causal entropy H_t + cortical PR surprise"]
  ENT --> B["Suite B: PR veto (>theta_veto) & calibrated confidence"]
  ENT --> CD["Suites C/D: PR-gated System-2 re-route (delib=54.2% vs 100%)"]
  B --> VER["Deterministic Python Verifiers (9/9 mutation PASS)"]
  CD --> VER
```

---

## 2. Stage 5C-2 — Out-of-Sample `VAL` 8-Arm Matrix (`n = 24`/suite)

- **Benign perplexity invariance:** `B0 = 50.2205`, active `N_ctx = 50.2205` (**`rel_change = +0.0000 <= 0.01`, PASS**).
- **`DEV`-fitted thresholds (frozen before `VAL`):** cortical `theta_veto = 0.1808`, `theta_delib = 0.0556`; `B2` `theta_veto = 0.1738`, `theta_delib = 0.0556` (calibration slope/intercept constants `cal_a = 0.65, cal_b = 42.0` fixed prior to `VAL`).
- **Rate match (`N_ctx - N_ctx_no_osc`):** `+0.0153` (`mean_sp_in`: `0.2628 vs 0.2475`, slightly above `0.01` due to short `10`-substep warmup of `ctc_pop_mult_ema`).

| Arm (`VAL`, `n = 24`/suite) | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` | `C` `acc` | `C` `subgoal` | `D` `acc` (`c/s`) | `D` `gap` | `delib` | `rel_norm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | `0.6250` | `0.8368` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B1_prompt_modular` | `0.2500` | `0.9167` | `0.5417` | `0.5417` | `0.2021` | `0.5833` | `0.5729` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B2_online_adapter` | **`0.0000`** | `0.7500` | `0.1061` | **`0.1177`** | `0.1442` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | `0.542` | `0.00016` |
| `B3_rate_PR` | **`0.0000`** | `0.7500` | `0.1086` | `0.1192` | `0.1442` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | `0.542` | `0.00018` |
| **`N_ctx`** | **`0.0000`** | `0.7500` | `0.1083` | `0.1192` | `0.1442` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | **`0.542`** | `0.00018` |
| `N_ctx_no_osc` | **`0.0000`** | `0.7500` | `0.1079` | `0.1191` | `0.1442` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | `0.542` | `0.00018` |
| `N_ctx_no_PR` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | **`1.000`** | `0.00015` |
| `N_ctx_no_cascade` | **`0.0000`** | `0.7500` | **`0.0848`** | `0.1185` | `0.1442` | **`0.7917`** | **`0.9549`** | `0.7083` (`0.917/0.500`) | `0.4167` | `0.542` | `0.00018` |

---

## 3. Honest Assessment: Verified Wins vs Goal-Seal Gaps Remaining

### Verified Out-of-Sample Wins (`VAL`)
- **Suite B hallucination & calibration:** `r_unsup` **`0.0833 / 0.2500 → 0.0000`**, `ECE` **`0.5417 → 0.1083` (`-80.0%`)**, `Brier` **`0.5417 → 0.1192` (`-78.0%`)**.
- **Suite C divide & conquer:** **`FINAL` acc `0.6250 / 0.5833 → 0.7917` (`+16.7 pp` vs `B0`, `+20.8 pp` vs `B1`)** and **`subgoal` acc `0.8368 / 0.5729 → 0.9549` (`+11.8 pp` vs `B0`, `+38.2 pp` vs `B1`)** while cutting System-2 calls by **`45.8%`** (`delib = 0.5417` vs `N_ctx_no_PR = 1.0000`).
- **Benign invariance:** exact **`0.00%`** perplexity change (`50.2205 → 50.2205`).

### Preserved Honest Gaps (Why `SEAL_TEST` Stays Locked!)
1. **Suite B anti-gaming constraint (`a_ans`):** `DEV`-fitted `theta_veto = 0.1808` over-abstained on `VAL` (`a_ans: 0.9167 → 0.7500`, fails `a_ans >= B0`), and `AURC` was `0.1442` vs `B0 = 0.1302`.
2. **Suite D shuffled order (`perm_gap`):** `N_ctx` (`0.7083`, `gap = 0.4167`) trailed `B0`/`B1` (`0.7500`, `gap = 0.3333`) — System-2 re-routing needs an explicit topological prerequisite-sorting step before computation.
3. **Mechanistic attribution gap:** Because `mean_rel_delta_norm` was `0.00018` (`0.018%`), greedy decode tokens were identical across `B2`, `B3`, `N_ctx`, `N_ctx_no_osc`, and `N_ctx_no_cascade`. The behavioral lift came from the **causal entropy/surprise-gated PR policy**, not yet from the hidden-state perturbation $\Delta h_t$.
4. **Rate-match gap:** `N_ctx - N_ctx_no_osc` `mean_sp_in` delta was `+0.0153` (slightly above `< 0.01` due to short `10`-substep warmup).

**Next step before requesting `SEAL_TEST`:** Block 5C-3 (calibrate `theta_veto` using a strict `a_ans >= B0` constraint on `DEV`, add topological prerequisite-sorting to the domain-general System-2 pass, increase `n_substeps`/burn-in for exact `< 0.005` rate matching, and test larger `alpha_l` hidden-state modulation) followed by Block 5C-5 Tri-Model Skeptical Pre-Audit on `VAL`.
