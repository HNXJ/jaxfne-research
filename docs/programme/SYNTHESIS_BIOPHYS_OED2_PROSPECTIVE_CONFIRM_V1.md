# Synthesis: `OED-PROSPECTIVE-9901` — Single-Shot 30-Seed Confirmatory Outcome (`SCI-BIOPHYS-IDENT-OED-2`)

**Date:** `2026-12-28`  
**Author:** `HN`  
**Spec:** [`SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md`](SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md) (`spec_sha256: 15c1e1f5e740acc503cb4d89f01fa20073b66749d3ed4b16bc49a2987e228feb`)  
**Implementation SHA:** `80b3f417ef0ff64cc49489d5502ea8fb268383ec` · **Signature SHA:** `2d38b1e72ed87f61d1ebbfde9881391f379a0f8d`  
**Immutable Receipt:** [`works/biophys-oed/data/biophys_oed2_prospective_confirm_v1.json`](../../works/biophys-oed/data/biophys_oed2_prospective_confirm_v1.json) (seeds `9901..9930` now **PERMANENTLY RETIRED**)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, `float64`, `cpu`, `JAX_DEFAULT_MATMUL_PRECISION=highest`, `repeat_diff = 0.0`, `total_wall_s = 53.32 s`  
**Firewalls:** `empirical_omission_data_accessed = False` · Block 5 custom OED criterion permanently retired (`w_e = w_c = 0.0`)

## Verdict: **0 / 3 Primary Hypotheses Confirmed (Holm–Bonferroni `m = 3`, `α = 0.05`)**

Executed strictly single-shot with zero retuning. All three outcomes are preserved verbatim as informative prospective diagnostics:

| ID | Seeds (`n=10`) | Contrast | Median Diff (95% Boot CI) | Wilcoxon `p` | Holm `p_m3` | Verdict |
|---|---|---|---|---:|---:|---|
| **`H-C1`** | `9901..9910` | `A5_multistart_clipped_lm − A1_raw_lm` (`D_per_energy`, err %) | `-7.80%` `[-31.13%, +15.00%]` (`7/10` improved) | `0.2324` | `0.4648` | **NOT CONFIRMED** |
| **`H-C2`** | `9911..9920` | `E_optimal − D_optimal` (`Regime_Test_FS`, err %) | `-0.80%` `[-17.36%, +10.27%]` (`5/10` tie) | `0.4922` | `0.4922` | **NULL** |
| **`H-C3`** | `9921..9930` | `P4×O2 − P1×O1` (7-param `κ_a = g_a b_a`, sep. gap) | `-0.0234` `[-0.0483, -0.0007]` (`8/10` lower) | `0.0195` | `0.0586` | **NOT CONFIRMED (opposite sign)** |

## Secondary & Diagnostic Breakdown

- **`H-C1` tail-risk benefit preserved:** `A5` cut mean error **`42.81% → 15.32%`** and `p90` tail risk **`72.33% → 25.10%`** (`2.88×` reduction) relative to `A1` (and `A2` `p90 = 71.88%`), but low convergence fraction (`1/10`) within the `700`-eval budget prevented median significance at `n = 10`.
- **`H-C2` regime dependence:** `E_optimal` and `D_optimal` tied on `Regime_Test_FS` (`19.56%` vs `23.27%`), whereas on secondary `Regime_Test_RS_StrongAdapt`, **`D_optimal` strongly outperformed `E_optimal`** (`8.09%`, `p90 = 13.48%`, `6/10` converged vs `17.03%`, `p90 = 33.27%`, `0/10` converged).
- **`H-C3` ablation-specific mechanism:** Under `P4×O2`, separation of **`M_no_I_rec` surged `3.54×`** (`0.1085 → 0.3842`) and `M_fast_E_fixed` rose (`0.2585 → 0.2892`), **but `M_no_adapt` fell** (`0.1336 → 0.0897`) because `P4`'s shorter adaptation window provided less leverage on `κ_a` than `P1`'s `260 ms` `E`-step. Because the frozen scalar endpoint was `min(ablated) − M_full`, the `M_no_adapt` bottleneck inverted the aggregate contrast.

## Scientific Takeaway
Single-shot confirmation prevented overclaiming three dev-seed trends: (1) `A5`'s advantage is primarily **tail-risk stabilization**, not guaranteed median convergence at 700 evals; (2) `E_optimal` does **not** dominate `D_optimal` across unseen regimes; and (3) paired `E`/`I` perturbation (`P4×O2`) strongly separates inhibitory recurrence (`3.54×`) while requiring a **longer adaptation pulse** to separate `κ_a`.
