# `jdna-learn` — Decompress and Fit

Modular, neurobiologically plausible, self-supervised, adaptive cortical augmentation node (`jaxfne==0.5.19`) designed to attach to **some or all parameters and/or activation streams** of an arbitrary existing model `M` (regressor, classifier, neural network, Transformer/LLM, spiking circuit, or control policy).

Core principle (**"Decompress and Fit"**):
1. **Decompress:** a compact (`< 2 KB`) biological `JDNA(A, L, N)` genome decompresses on the fly into an `A`-area, `L`-layer (`L = 6` canonical), `N`-neuron Predictive Routing scaffold with zero uncompressed weight-matrix RAM (`73.94M×` compression at `10-6-100k`).
2. **Fit:** a unified 4-timescale Hebbian/HDP plasticity stack (`jaxfne.hdp_rule`) continuously adapts the node and modulates `M`'s tapped parameters/activations **without backpropagating through `M`**.

## Organized Stage Index

| Stage | Scope / Host | Key Result (`DEV` / `VAL`) | Doc | Receipt |
|---|---|---|---|---|
| **0** | Spec & 4-factor `JDNA(A,L,N)` codec | 8 compression candidates, Theorems 1–3, comparator ladder | [`SPEC_STAGE0_JDNA_LEARN_V1.md`](SPEC_STAGE0_JDNA_LEARN_V1.md) | — |
| **1A–1B** | Rung 1 MLP `M1` (`DEV_SEEDS_8`) | `B3_rate_PR` beats `B2` (`0.1140 vs 0.1220`, `2.8×` fewer writes); `3-6-18k` `2.44M×` | [`SYNTHESIS_STAGE1_RUNG1_V1.md`](SYNTHESIS_STAGE1_RUNG1_V1.md) · [`SYNTHESIS_STAGE1B_AND_RUNG2_TRANSFORMER_V1.md`](SYNTHESIS_STAGE1B_AND_RUNG2_TRANSFORMER_V1.md) | `stage1_rung1_v1.json`, `stage1b_rung1_v2.json` |
| **2–2C** | Rung 2 Frozen 4-Layer `F` & Delayed CTC | `B3` beats `B2` acc (`58.2% vs 56.8%`, `5.2×` fewer writes); delayed scalar-pop CTC recovers `~82%` of `ch0` STDP loss (`+0.00355`) | [`SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md`](SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md) · [`SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md`](SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md) | `stage2_rung2_transformer_v1.json`, `stage2b_rung2_ctc_v1.json`, `stage2c_delayed_ctc_v1.json` |
| **3** | Rung 3 Shifting-Physics Game `P0` | `N_ctx_ctc` cuts `B0` RMSE `0.640→0.447` (`-30.1%`, `p=0.0078`); beats `B3` & all ablations | [`SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md`](SYNTHESIS_STAGE2B_CTC_AND_RUNG3_GAME_V1.md) | `stage3_rung3_game_v1.json` |
| **4** | Frozen 6-Layer `F_large` + `10-6-100k` Codec | `rho(Gamma)=0.4374<1`; `+30.8 pp` over `B0` at `4.9×` fewer writes; `541 B` = **`73.94M×`** compression, `955×` elig savings | [`SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md`](SYNTHESIS_STAGE2C_AND_STAGE4_SCALEUP_V1.md) | `stage4_scaleup_v1.json` |
| **5A–5B** | Real Local LLM (`Qwen2.5-1.5B-Instruct`) | Theorem 1 **`0.0`** exact zero-harm (`2.90G` VRAM); Suite A `8/8` mutations PASS; `DEV` `B0`/`B1` baselines | [`SYNTHESIS_STAGE5AB_LOCAL_LLM_BASELINES_V1.md`](SYNTHESIS_STAGE5AB_LOCAL_LLM_BASELINES_V1.md) | `stage5ab_qwen15b_baselines_v1.json` |
| **5C–5C-2** | Causal Telemetry & `VAL` 8-Arm Matrix | `DEV` entropy/PR AUROC `0.93–1.00`; `VAL`: `r_unsup 0.083→0.000`, `ECE 0.542→0.108`, Suite C **`0.625→0.792`** (`-45.8%` System-2) | [`SYNTHESIS_STAGE5C_LOCAL_LLM_VAL_MATRIX_V1.md`](SYNTHESIS_STAGE5C_LOCAL_LLM_VAL_MATRIX_V1.md) | `stage5c1_qwen15b_telemetry_v1.json`, `stage5c2_qwen15b_val_matrix_v1.json` |
| **5C-3** | Hard-Constrained `DEV` Fit → `VAL` v2 | Rate match **`-0.00327`**; `a_ans = 0.9167` (ties `B0`); **`ECE 0.0733` (`-86.5%`), `AURC 0.0801` (`-38.5%`)**; Suite C regression `0.542` vs `0.792`; Suite D parity `0.750` | [`SYNTHESIS_STAGE5C3_VAL_CLOSURE_V1.md`](SYNTHESIS_STAGE5C3_VAL_CLOSURE_V1.md) | `stage5c3_qwen15b_val_v2.json` |
| **5C-4** | Combined Best + PR Gate + `all_positions` Fix (`VAL` v3) | **`active=True` (`+0.091%`, `zero_harm=0.0`)**; rate match **`-0.00325`**; `B`: `a_ans=0.917, ECE=0.073, AURC=0.080`; `C`: **`0.792 / 0.903`**; `D`: **`0.833` (`gap 0.167`, beats `B2`/`no_PR`)** | [`SYNTHESIS_STAGE5C4_VAL_CLOSURE_V1.md`](SYNTHESIS_STAGE5C4_VAL_CLOSURE_V1.md) | `stage5c4_qwen15b_val_v3.json` |
| **5C-5** | Skeptical Pre-Audit (`be8498da`) + Cross-Host Ref | **`REVISE_BEFORE_SEAL_TEST`**: Opus `52.3/100`, Gemini `55.05/100` (3rd family outage); 6 blockers verified (`0.990` collapse, `B1` confound, depth slope `-0.083`, `n=24`, dead `self.genome`); `d=5120` `2.02 ms/step` | [`SYNTHESIS_BLOCK5C5_TRIMODEL_PREAUDIT_V1.md`](SYNTHESIS_BLOCK5C5_TRIMODEL_PREAUDIT_V1.md) | `step_numpy_ref_v1.json` |
| **5C-6** | Blocker Repairs `B1–B6` + Fresh `VAL2` (`n=96`/suite) | All 6 blockers fixed (`write_std 0.060`, Dale genome wired, tie-avg `AURC`, 11 fair arms + traces); honest result: beats `B1_prompt` on C (`p=0.0041`) & `B0_platt` on `AURC` (`0.153 vs 0.164`), **but trails `B0_const_conf` (`0.125`) & `B1_prompt+Platt` (`0.116`) on B `AURC`, and `B1_delib_always` (`6503 tok`) on D `tau` (`1.00 vs 0.66`)** | [`SYNTHESIS_STAGE5C6_VAL2_CLOSURE_V1.md`](SYNTHESIS_STAGE5C6_VAL2_CLOSURE_V1.md) | `stage5c6_qwen15b_val2.json` |
| **5C-7** | Online Unit-Sphere `P_out` + Action-Cond Platt (`VAL2`) | **`AURC 0.199→0.035` (`-71.9%` vs `const 0.125`, `std=0.11`)**; `ppl -0.012%`, `rate_d -0.00152`, PR keeps `rel_norm 5×` tighter; same-prompt `N_ctx_learned_delib` edges `B1_delib` (`C 0.427 vs 0.417, D 0.010 vs 0.000, B a_ans 0.875 vs 0.854`, `p=1.00`, `r_unsup 0.146 vs 0.104`) | [`SYNTHESIS_STAGE5C7_ONLINE_POUT_V1.md`](SYNTHESIS_STAGE5C7_ONLINE_POUT_V1.md) | `stage5c7_qwen15b_val2.json` |
| **Goal Seal** | **`>= 96/100` Tri-Model Panel Contract** | 7-dim rubric (`100%`), 3 distinct high-thinking families, Anti-Goodhart Stop Clause | [`SPEC_JDNA_LEARN_GOAL_SEAL_V1.md`](SPEC_JDNA_LEARN_GOAL_SEAL_V1.md) | — |
| **Confirm V1** | **`UNSIGNED — OWNER-HELD`** | Single-shot spec for `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` | [`SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md`](SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md) | — |

*(All receipt JSONs live under [`results/`](../../../results/) prefixed with `jdna_learn_`. Code lives under [`jomission/jdna_learn/`](../../../jomission/jdna_learn/).)*

## Governance & Provenance
- **Series:** `S8` (Integrated Multiscale Cortical City & Autonomous Contests, [`manifests/series_catalog.json`](../../../manifests/series_catalog.json))
- **Execution authority:** `jaxfne==0.5.19` (`results/jaxfne_0519_migration.json`) + `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa798`)
- **Stage:** Stage 5C-7 verified **action-conditioned Bayes/Platt calibration** (`AURC 0.1250 → 0.0352`, `-71.9%` vs `B0_const_conf` on fresh `VAL2`) and **online unit-sphere `P_out`** (`ppl -0.012%`, `rate_d -0.00152`, same-prompt `+1–2 pp` directional edge, `p = 1.00`). **`SEAL_TEST` (`53000..53999`) stays LOCKED** pending larger model scale (`7B+` / `27B`).
- **Locked Seed Banks (never accessed):**
  - `JDNA_LEARN_CONF_SEEDS_8 = [12027, 12028, 12029, 12030, 12031, 12032, 12033, 12034]` (`UNSIGNED — OWNER-HELD`)
  - `SEAL_TEST = [53000..53999]` (blind Goal-Seal confirmation)
- **Firewall:** strict empirical omission firewall (`empirical_omission_data_accessed = False`).
