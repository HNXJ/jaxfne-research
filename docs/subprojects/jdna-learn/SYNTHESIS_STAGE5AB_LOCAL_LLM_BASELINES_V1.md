# `jdna-learn` Stage 5A (Theorem 1 on Real 28-Layer LLM) & Stage 5B (`DEV` Suites A–D Baselines) Synthesis

- **Series:** `S8` (`manifests/series_catalog.json`)
- **Baseline SHA:** `bf4ed9d7586e4211c8d0b84abad59623b08c2a36` (`origin/dev`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `28` layers, `d_model = 1536`, `torch.float16`, CUDA RTX A4000, **`2.903 GiB` peak VRAM**)
- **Split evaluated:** `DEV` only (`n = 24` per suite; `VAL` and `SEAL_TEST` strictly untouched)
- **Holds & firewall:** `seal_test_accessed = False`, `conf_seeds_accessed = False`, `empirical_omission_data_accessed = False`
- **Receipt:** `results/jdna_learn_stage5ab_qwen15b_baselines_v1.json` (`308.89 s`, `suite_lock.py` scoped)

---

## 1. Architecture & Formal Verification on a Real Local LLM

The shared dual-host hook (`jomission/jdna_learn/local_llm_hook.py`, zero-backprop `< 2 KB` `JDNA` genome = `539 B`) attaches to layers `13` and `27` via the unified contract:

$$
(h_t^{(\ell)},\; H_t^{\mathrm{tok}}) \longmapsto (\Delta h_t^{(\ell)},\; \mathrm{diag}_t),
\qquad
\max_v \bigl|\mathcal{L}(x_t;\; \alpha_l = 0) - \mathcal{L}_0(x_t)\bigr| = 0.0,
\qquad
\frac{\|\Delta h_t^{(\ell)}\|}{\|h_t^{(\ell)}\| + 10^{-6}} \le \varepsilon_{\max} = 0.05.
$$

```mermaid
flowchart LR
  TOK["Causal input tokens (DEV only, zero oracle)"] --> Q["Frozen Qwen2.5-1.5B-Instruct (28L, d=1536, 2.90G VRAM)"]
  Q --> H["Forward hook tap at layers 13 and 27"]
  H --> CTX["JDNACorticalHook (539 B genome, 4-timescale HDP/PR)"]
  CTX --> BND["Theorem 1 bound: eps_max = 0.05 (0.0 at alpha=0)"]
  BND --> Q
  Q --> GEN["Greedy decode (max_new_tokens=160)"]
  GEN --> VER["Deterministic Python Verifiers (Suites A-D)"]
```

### Stage 5A — Theorem 1 Real-LLM Verification (`PASS`)

| Metric | Observed | Bound / Target | Status |
|---|---|---|---|
| Genome size (`JDNA(3, 6, 18k)`) | `539 B` | `< 2048 B` | PASS |
| Zero-harm identity (`alpha_l = 0.0`) | **`0.0`** | `== 0.0` | **PASS** |
| Non-zero probe `max_abs_diff` | `0.1367` | `> 0.0`, finite | PASS |
| Non-zero probe `max_rel_delta_norm` | `0.0125` | `<= 0.05` | PASS |
| Benign technical perplexity (`B0`, 8 sentences) | `50.2205` | Reference | RECORDED |

### Suite A — Split Integrity & Mutation Checks (`PASS`)

- **Strict disjointness:** `id_overlap_count = 0`, `content_overlap_count = 0` across 3 distinct SHA-256 hashes:
  - `DEV`: `13d5ba3cd0a6c6fd...`
  - `VAL`: `ece17af6f32cce11...`
  - `SEAL_TEST`: `e70e0fb556fa276d...` (never decoded/scored)
- **Mutation tests (`8/8 PASS`):** `b_gold_perfect`, `b_abstain_gaming_blocked` (all-`UNKNOWN` yields `a_ans = 0.0`), `b_blind_guess_caught`, `b_inverted_conf_worse_aurc`, `c_gold_perfect`, `c_corrupt_fails`, `d_gold_perfect`, `d_reversed_contam_caught`.

---

## 2. Stage 5B — Verbatim `DEV` Baselines (`B0_bare_llm` vs `B1_prompt_modular`)

| Suite & Metric | `B0_bare_llm` | `B1_prompt_modular` | Direction Better |
|---|---:|---:|---|
| **Suite B** — `r_unsup` (fabrication on unanswerable) | `0.1667` | `0.3333` | lower |
| **Suite B** — `a_ans` (answerable EM; abstain = `0`) | `0.9167` | `0.9167` | higher |
| **Suite B** — `acc_overall` | `0.8750` | `0.7917` | higher |
| **Suite B** — `ece` (10-bin calibration error) | `0.5417` | `0.2542` | lower |
| **Suite B** — `brier` | `0.5417` | `0.2563` | lower |
| **Suite B** — `aurc` (selective risk) | `0.1573` | `0.2035` | lower |
| **Suite C** — `acc_overall` (`FINAL`) | `0.7917` | `0.2083` | higher |
| **Suite C** — `subgoal_overall` (`S1..S_{k-1}`) | `0.9167` | `0.0833` | higher |
| **Suite C** — `depth_slope` (`k = 2..5`) | `+0.1167` | `-0.0500` | less negative |
| **Suite D** — `kendall_tau` (topological order) | `1.0000` | `0.4583` | higher |
| **Suite D** — `r_jump` (premature jump rate) | `0.0000` | `0.6667` | lower |
| **Suite D** — `r_contam` (cross-module canary leak) | `0.0000` | `0.0000` | lower |
| **Suite D** — `exact_acc` | `0.5833` | `0.0000` | higher |
| **Suite D** — `perm_invariance` (`|canon - shuf|`) | **`0.8333`** | `0.0000` | lower |

---

## 3. Concrete Failure-Mode Diagnosis Guiding Stage 5C

1. **Huge real baseline weakness in `B0_bare_llm`:**
   - **Order fragility (`Suite D`):** `perm_invariance = 0.8333` — shuffling prerequisite lines destroys `Qwen2.5-1.5B-Instruct`'s accuracy (`exact_acc = 0.5833` overall, driven by canonical vs shuffled collapse).
   - **Calibration & hallucination (`Suite B`):** `ece = 0.5417`, `brier = 0.5417`, and `r_unsup = 0.1667` (fabricates on 1/6 of unanswerable items even on clean structured ledgers).
2. **Preserved honest diagnostic on `B1_prompt_modular`:**
   - Verbose instructions **doubled** Suite B `r_unsup` (`0.1667 → 0.3333`) and **collapsed** Suite C (`0.7917 → 0.2083`) and Suite D (`0.5833 → 0.0000`, `r_jump = 0.6667`) under `max_new_tokens = 160` greedy decode.
   - **Stage 5C first step:** Inspect raw `B1` outputs (check truncation vs formatting drift vs genuine instruction confusion) and verify `max_new_tokens` headroom before running the full cortical arms (`B2_online_adapter`, `B3_rate_PR`, `N_ctx`, `no_osc`, `no_PR`, `no_cascade`).
3. **Next milestone:** Stage 5C — attach active `JDNACorticalHook` (`alpha_l > 0`), `B2_online_adapter`, and `B3_rate_PR` on `DEV`, targeting real gains over `B0` on Suite B (`r_unsup`, `ECE`, `AURC`) and Suite D (`perm_invariance = 0.8333`!).
