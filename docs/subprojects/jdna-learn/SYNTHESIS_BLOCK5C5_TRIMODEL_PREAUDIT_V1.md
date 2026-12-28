# `jdna-learn` — Block 5C-5 Skeptical Pre-Audit (`VAL` at `be8498da`) & Cross-Host Reference

- **Baseline audited:** `HNXJ/jaxfne-research@dev@be8498da` (Stage 5C-4 `VAL` v3 receipt `results/jdna_learn_stage5c4_qwen15b_val_v3.json` + cross-host reference `results/jdna_learn_step_numpy_ref_v1.json`)
- **Rubric:** [`SPEC_JDNA_LEARN_GOAL_SEAL_V1.md`](SPEC_JDNA_LEARN_GOAL_SEAL_V1.md) (`>= 96.0/100` from 3 independent model families, min dim `>= 90/100`, 0 blocking defects)
- **Outcome:** **`REVISE_BEFORE_SEAL_TEST`** (**`2/2` reachable independent model families unanimously returned `REVISE_BEFORE_SEAL_TEST`**; 3rd external CLI family unavailable due to subscription/usage limits — recorded transparently below). **Do NOT unlock blind `SEAL_TEST` (`53000..53999`) yet.**

---

## 1. Aggregation Equation & Decision Gate

Let $w = (0.15, 0.20, 0.15, 0.15, 0.15, 0.10, 0.10)$ be the 7 rubric weights and $s_{m,j} \in [0,100]$ be reviewer $m$'s score on dimension $j$:

$$
S_m = \sum_{j=1}^{7} w_j s_{m,j},
\qquad
\text{SEAL\_TEST READY} \iff
\bigl(\forall m:\; S_m \ge 96.0 \;\land\; \min_j s_{m,j} \ge 90\bigr)
\;\land\;
\#\text{blockers} = 0.
$$

```mermaid
flowchart LR
  REF["be8498da: Stage 5C-4 VAL v3 + step_numpy_ref_v1"] --> P1["Panel 1: Anthropic Claude Opus High (52.3/100, REVISE)"]
  REF --> P2["Panel 2: Google Gemini Neon High (55.05/100, REVISE)"]
  REF --> P3["Panel 3: 3rd External Family (Outage: timeout / 403 / quota)"]
  P1 --> ADJ["Source-level Rule H1 Verification (6 Blockers Confirmed)"]
  P2 --> ADJ
  ADJ --> HOLD["KEEP SEAL_TEST LOCKED -> Fix Blockers Before Re-Audit"]
```

---

## 2. Verbatim Pre-Audit Scorecard (`be8498da`)

| # | Dimension | Weight | Panel 1: Claude Opus High | Panel 2: Gemini Neon High | Panel 3: 3rd Family |
|---|---|---:|---:|---:|---|
| 1 | Mathematical & Biophysical Soundness | **15%** | `62` (`9.30`) | `58` (`8.70`) | *unavailable* |
| 2 | Anti-Reward-Hacking & Experimental Integrity | **20%** | `55` (`11.00`) | `55` (`11.00`) | *unavailable* |
| 3 | Hallucination Minimization & Calibration | **15%** | `35` (`5.25`) | `35` (`5.25`) | *unavailable* |
| 4 | Divide & Conquer Capability | **15%** | `45` (`6.75`) | `52` (`7.80`) | *unavailable* |
| 5 | Ordered Start & Modular Thinking | **15%** | `40` (`6.00`) | `50` (`7.50`) | *unavailable* |
| 6 | Mechanistic Attribution & Honest Boundaries | **10%** | `68` (`6.80`) | `70` (`7.00`) | *unavailable* |
| 7 | Reproducibility & Engineering Craft | **10%** | `72` (`7.20`) | `78` (`7.80`) | *unavailable* |
| **Total** | | **100%** | **`52.30 / 100`** | **`55.05 / 100`** | *unavailable* |
| **Verdict** | | | **`REVISE_BEFORE_SEAL_TEST`** | **`REVISE_BEFORE_SEAL_TEST`** | *no 3rd vote* |

*(Panel 3 outage record, observed directly: `opencode-go/muse-ember-1.1` timed out at `900s` with `0` events; `opencode-go/deepseek-v4-pro` returned `403 provider.auth` workspace subscription ended; `cursor` `glm-5p3-flash` returned `ActionRequiredError` monthly usage limit reached. No substitute 3rd family was fabricated.)*

---

## 3. Source-Verified Blocking Defects (Adjudicated Under Rule H1)

All 6 converging blocking defects were independently reproduced against source code at `be8498da`:

| ID | Defect | Direct Source Evidence (`be8498da`) | Required Repair Before `SEAL_TEST` |
|---|---|---|---|
| **B1** | **Suite B constant `0.990` confidence & `AURC` index-order artifact** | `scripts/run_jdna_learn_stage5c4_val_v3.py:264` (`cal_b=60.0` clipped at `0.99`). At `22/24` correct: `ECE = |22/24 - 0.99| = 0.0733333`, `Brier = (22·0.01² + 2·0.99²)/24 = 0.0817667` (exact match). `mergesort` tie-breaking in `llm_suites.py` awards `AURC = 0.0801` from dataset index order; chance AURC is `0.0833`. | Implement tie-averaged expected `AURC`, add constant-confidence mutation check, fit non-degenerate monotone calibration (Platt/isotonic) with `std(conf) > 0.05`, include constant-conf and calibrated `B0`/`B1` controls. |
| **B2** | **Unfair `B1_prompt_modular` & 2× token-budget confound** | `scripts/run_jdna_learn_stage5c4_val_v3.py:424` gives `B1` 1 pass (`256` tokens) with weaker prompt while gated arms get a 2nd pass (`single_pass_deliberative_decode`, up to `512` tokens). `N_ctx_no_PR` matches `N_ctx` identically on Suite C (`0.7917/0.9028`). | Add matched `B1_delib`, `B1_entropy_gate`, and rate-matched random gate controls; log total generated tokens per arm. |
| **B3** | **Undisclosed Suite C depth-slope regression** | Receipt `depth_slope`: `N_ctx = -0.0833`, `B0 = +0.1500`, `B1 = +0.0333`, `B2 = -0.0333` (`+4` at depth 2, `0` at depth 3, `+1` at depth 4, `-1` at depth 5). Omitted from Stage 5C-4 synthesis. | Report `depth_slope` for every arm, switch to format-tolerant parser on all arms, and extend to branching diamond DAGs. |
| **B4** | **Suite D ceiling, saturated PR gate & zero net PR lift vs `B2`** | Every arm including `B0` hits `kendall_tau = 1.0`, `r_jump = 0.0`, `r_contam = 0.0`. `N_ctx` vs `B2` totals `39/48` vs `39/48` (`+1` on D, `-1` on C at `28` vs `26` System-2 calls). `pr_ref.write_std = 0.000678` (PR gate ~`98%` open). | Redesign Suite D with non-ceiling ordering/distractor tasks (free-form derivation, active `MOD_B`), recalibrate `pr_silence_thresh` for sparse writes (`0.2–0.5`). |
| **B5** | **Severely underpowered `n = 24` sample & 3× `VAL` reuse** | Best-case exact McNemar $p$: Suite C vs `B0` = `0.125`, vs `B1` = `0.0625`; Suite D vs `B0`/`B1` = `0.50`, vs `B2` = `1.00`. `VAL` was evaluated 3 times (`5C-2`, `5C-3`, `5C-4`), so it is no longer untouched. | Expand to `n >= 200` per suite on a fresh validation bank with paired CIs/McNemar + multiplicity correction; store per-item raw traces. |
| **B6** | **`< 2 KB` Dale-law `JDNA` genome disconnected from LLM hook** | `jomission/jdna_learn/local_llm_hook.py:55,161-164`: `self.genome` is built and only queried for `genome_bytes()`. `evaluate_edge_block` is never called; `p_out` is a fixed untrained random matrix; `w_fast` has no Dale sign constraint; no real-LLM `rho(Gamma)` check exists. Also `N_ctx_no_PR` (`run_jdna_learn_stage5c4_val_v3.py:429`) disables `enable_veto=False`, confounding Suite B. | Either drive the LLM hook weights/timescales from decompressed Dale-signed `JDNA` blocks with local online readout learning + real-LLM `rho(Gamma)` bound, or narrow Stage 5's claim honestly to an entropy/PR-gated re-prompting surrogate. Fix `N_ctx_no_PR` to alter PR only. |

---

## 4. Cross-Host `step_numpy` Reference & `d_model = 5120` Benchmark (`e85b8457` / `be8498da`)

Receipt `results/jdna_learn_step_numpy_ref_v1.json` (public `Qwen/Qwen2.5-1.5B-Instruct` layer 13, CPU `float32`, `T = 6, d_model = 1536`, `alpha_l = 0.02, probe_scale = 0.02, seed = 12018`):
- **Non-zero reference & zero-harm:** `max_abs_delta_h = 0.006066 > 0.0`, `zero_harm_max_abs_diff = 0.0`.
- **Replay parity & batch isolation (`tests/test_jdna_learn_stage5ab.py`):** `test_batch_sequences_do_not_share_state` (exact `0.0` cross-sequence leakage) and `test_step_numpy_reference_parity_and_zero_harm` (`<= 1e-5` float32 replay parity) both **PASS** (`56 passed, 1 skipped` total gate).
- **Single-thread BLAS `step_numpy` latency at `d_model = 5120` (`rank_r = 16`, `n_warmup = 5, n_steps = 50`):**

| Config (`d_model = 5120`) | `mean_ms` | `median_ms` | `p95_ms` | `tokens_per_sec` | `max_abs_delta_h` |
|---|---:|---:|---:|---:|---:|
| `spiking_20sub` | **`2.0246`** | `1.9232` | `2.6151` | **`493.93`** | `0.002907` |
| `spiking_1sub` | **`0.2650`** | `0.2609` | `0.2888` | **`3773.40`** | `0.002830` |
| `rate_20sub` | **`1.2411`** | `1.2147` | `1.4219` | **`805.74`** | `0.002830` |

*(Practical for single-stream autoregressive decode at `~4 ms/token` across 2 hooked layers; batched/prefill `all_positions=True` overhead requires vectorized/on-device stepping.)*

---

## 5. Firewall & Hold Verification

- **`SEAL_TEST` (`53000..53999`):** Never scored or fed to any LLM. *(Note from Panel 1: `verify_suite_a_split_integrity()` generates `SEAL_TEST` items in memory for SHA-256 disjointness checks; decoupling the generator hash check from the sealed runner will strengthen blindness further.)*
- **`JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]`:** Never accessed.
- **Empirical omission data:** Never accessed.
