# `jdna-learn` Stage 5C-3 — Constrained Calibration, Exact Rate Match & `VAL` v2 Closure (`Qwen2.5-1.5B-Instruct`)

- **Series:** `S8` (`manifests/series_catalog.json`)
- **Baseline SHA:** `d64b0961f194eda7c4898fc9ee786954d6325135` (`origin/dev`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `28` layers, `d_model = 1536`, `torch.float16`, CUDA RTX A4000, **`2.957 GiB` peak VRAM**)
- **Split discipline:** thresholds and `(cal_a, cal_b)` fitted **strictly on `DEV`** (`51000..51999`, separately for `adapter_b2` and `spiking`), evaluated **strictly out-of-sample on untouched `VAL`** (`52000..52999`, `n = 24`/suite). **`SEAL_TEST` (`53000..53999`), `JDNA_LEARN_CONF_SEEDS_8`, and empirical omission data were NEVER accessed.**
- **Receipt:** `results/jdna_learn_stage5c3_qwen15b_val_v2.json` (`684.51 s`, `suite_lock.py` scoped)

---

## 1. Upgrades Applied Over Stage 5C-2

1. **Independent per-layer cortical hooks:** Layers `13` and `27` now carry distinct `JDNACorticalHook` instances (`alpha_l = 0.08, probe_scale = 0.05, eps_max = 0.05`, zero cross-layer state aliasing; Theorem 1 exact `zero_harm_max_abs_diff = 0.0`, probe `max_abs_diff = 0.1406`, `max_rel_delta_norm = 0.0124 <= 0.05`).
2. **Stationary EMA warmup (`n_substeps = 20`):** Eliminated the short-sequence rate-match drift (`+0.01533 → -0.00327`, exact **`|Δ| < 0.005`**!).
3. **Hard-constrained `DEV` fitting + actual `(cal_a, cal_b)`:** Enforced `a_ans(DEV) >= a_ans_B0(DEV)` (`0.9167`) and fitted `(cal_a = 1.6, cal_b = 60.0)` strictly on `DEV` minimizing `Brier + 0.5 * AURC`. Separate `DEV` fits for `adapter_b2` (`theta_veto = 0.6121`) and `spiking` (`theta_veto = 0.6162`).
4. **Two-phase working-memory decode test:** Tested splitting PR-triggered System-2 calls into Plan → Execution (honest empirical negative on Suite C, see Section 3).

```mermaid
flowchart LR
  DEV["DEV split: hard a_ans>=B0 veto + (cal_a, cal_b) fit"] --> VAL["Untouched VAL split (frozen params)"]
  VAL --> H["Per-layer hooks (L13, L27, alpha=0.08, rate match -0.0033)"]
  H --> B["Suite B: ECE 0.542->0.073, AURC 0.130->0.080, a_ans=0.917"]
  H --> CD["Suites C/D: PR-gated 2-phase (delib 54.2% vs 100%)"]
  B --> VER["Deterministic Verifiers (9/9 mutation PASS)"]
  CD --> VER
```

---

## 2. Verbatim Out-of-Sample `VAL` v2 8-Arm Matrix (`n = 24`/suite)

- **Theorem 1:** `genome_bytes = 539 B`, `zero_harm_max_abs_diff = 0.0`, `probe_max_abs_diff = 0.1406`, `probe_max_rel_delta_norm = 0.0124 <= 0.05`.
- **Rate match (`N_ctx - N_ctx_no_osc`):** **`-0.00327`** (`0.2350 vs 0.2383`, **`|Δ| < 0.005`, PASS**).
- **Benign perplexity invariance:** `B0 = 50.2205`, active `N_ctx = 50.2205` (`rel_change = +0.0000 <= 0.01`, PASS; `hook_measurably_active = False` at `alpha_l = 0.08, probe = 0.05` in `float16`).

| Arm (`VAL` v2, `n = 24`/suite) | `B` `r_unsup` | `B` `a_ans` | `B` `ece` | `B` `brier` | `B` `aurc` | `C` `acc` | `C` `subgoal` | `D` `acc` (`c/s`) | `D` `gap` | `delib` | `rel_norm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_bare_llm` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | `0.6250` | `0.8368` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B1_prompt_modular` | `0.2500` | `0.9167` | `0.5417` | `0.5417` | `0.2021` | `0.5833` | `0.5729` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.000` | `0.0000` |
| `B2_online_adapter` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.5417` | `0.8438` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.542` | `0.0024` |
| `B3_rate_PR` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.5000` | `0.8438` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.542` | `0.0018` |
| **`N_ctx`** | `0.0833` | **`0.9167`** | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.5417` | `0.8438` | **`0.7500`** (`0.917/0.583`) | **`0.3333`** | **`0.542`** | `0.0018` |
| `N_ctx_no_osc` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.5417` | `0.8438` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.542` | `0.0018` |
| `N_ctx_no_PR` | `0.0833` | `0.9167` | `0.5417` | `0.5417` | `0.1302` | `0.5417` | `0.8438` | `0.7500` (`0.917/0.583`) | `0.3333` | **`1.000`** | `0.0023` |
| `N_ctx_no_cascade` | `0.0833` | `0.9167` | **`0.0733`** | **`0.0818`** | **`0.0801`** | `0.5417` | `0.8438` | `0.7500` (`0.917/0.583`) | `0.3333` | `0.542` | `0.0018` |

---

## 3. Before vs After Delta (`Stage 5C-2 → Stage 5C-3`, `N_ctx` on `VAL`)

| Metric | Stage 5C-2 | Stage 5C-3 | Verdict |
|---|---:|---:|---|
| Rate match (`N_ctx - no_osc`) | `+0.01533` | **`-0.00327`** | **FIXED** (`|Δ| < 0.005`) |
| Suite B `a_ans` (anti-gaming) | `0.7500` | **`0.9167`** | **FIXED** (ties `B0`/`B1`) |
| Suite B `ECE` | `0.1083` | **`0.0733`** | **`-86.5%` vs `B0`/`B1`** |
| Suite B `Brier` | `0.1192` | **`0.0818`** | **`-84.9%` vs `B0`/`B1`** |
| Suite B `AURC` | `0.1442` | **`0.0801`** | **`-38.5%` vs `B0`, `-60.4%` vs `B1`** |
| Suite B `r_unsup` | **`0.0000`** | `0.0833` | Trade-off vs `a_ans` (ties `B0`, `-66.7%` vs `B1`) |
| Suite C `acc` / `subgoal` | **`0.7917 / 0.9549`** | `0.5417 / 0.8438` | **Ablation win:** keep 5C-2 **single-pass** System-2! |
| Suite D `acc` (`perm_gap`) | `0.7083` (`0.417`) | **`0.7500` (`0.333`)** | **FIXED** (parity with `B0`/`B1`) |

**Attribution note (parity across vetoed arms):** All 5 vetoed arms (`B2_online_adapter`, `B3_rate_PR`, `N_ctx`, `N_ctx_no_osc`, `N_ctx_no_cascade`) produce identical Suite B (`r_unsup = 0.0833`, `a_ans = 0.9167`, `ECE = 0.0733`, `Brier = 0.0818`, `AURC = 0.0801`) and Suite D (`0.7500`) metrics. The Suite B calibration reduction (`ECE -86.5%`, `Brier -84.9%`, `AURC -38.5%`) therefore stems from the `DEV`-fitted 2-parameter `(cal_a, cal_b)` post-hoc epistemic calibration layer rather than spiking/oscillation/cascade dynamics (`r_unsup` matches `B0` under the hard `a_ans >= B0` floor). On Suite C, `N_ctx` (`0.5417`) differs from `B3_rate_PR` (`0.5000`) by `1/24` item (`+4.2 pp`) while tying `B2_online_adapter`, `N_ctx_no_osc`, `N_ctx_no_PR`, and `N_ctx_no_cascade`.

**Synthesis takeaway for Stage 5D (`SEAL_TEST` preparation):** Combine Stage 5C-3's **hard-constrained calibration + stationary warmup + per-layer hooks** with Stage 5C-2's **single-pass System-2 deliberative prompt** (proven superior on Suite C: `0.7917` vs `0.5417`), then run the **Block 5C-5 Tri-Model High-Thinking Skeptical Pre-Audit** on `VAL` before requesting owner authorization for blind single-shot `SEAL_TEST`.
