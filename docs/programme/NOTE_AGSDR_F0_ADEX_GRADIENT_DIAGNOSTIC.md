# AGSDR Block B (`F0`) & Block C (`JF-GN`) Diagnostic Report

- **Date:** `2026-12-20`
- **Scope:** Strictly downstream exploratory/qualification work in `jaxfne-research` (`_temp_agsdr_math_f0`). **No upstream promotion to `jaxfne`.**
- **Firewalls:** Fresh disjoint dev seeds `[9101..9104]` (synthetic `[9101..9108]`), truth seed `90001`, independent final-evaluation seeds `[9201..9208]`. Held biophysical seeds `[8301..8312]` and all closed lineage seeds (`2026`, `[7201..7212]`, `[7301..7312]`) untouched. `SPEC_ASPB_SCP_P1_CONFIRMATORY.md` preserved verbatim on HOLD.
- **Receipts:**
  - `results/agsdr/agsdr_f0_adex_gradient_audit_v1.json` (`scripts/run_agsdr_f0_adex_gradient_audit.py`, `67.45 s` GPU)
  - `results/agsdr/jacobian_fusion_qualification_v1.json` (`scripts/run_jacobian_fusion_qualification.py`, `75.42 s` GPU)

---

## 1. Block B (`F0`) — Real Recurrent E–I AdEx Gradient Audit

Architecture: authentic recurrent E–I AdEx PING circuit (`N_E=40, N_I=10, dt_ms=0.2, T_total=350 ms, T_burn=100 ms, bin_ms=5 ms`, `decay="exp"`), `d=6` dimensionless log-multipliers `(log_w_EI, log_w_IE, log_w_II, log_w_EE, log_I_E, log_I_I)`, `m=5` observables `(r_E_hz, r_I_hz, std_rE_bin, log_gamma_pow, mean_VE_mV)`.

- **Forward spike verification:** `max_spike_diff = 0.0` against `jaxfne.emitters_adex.simulate_adex` (nominal `r_E = 19.70 Hz`, `r_I = 20.00 Hz`; target `r_E = 23.33 Hz`, `r_I = 27.45 Hz`). Note: `max_v_diff_mV = 24.96` reflects the `V` vs `V_new` recording convention at spike reset steps (`simulate_adex` stores post-reset/pre-step differently from our scan's emitted `V`).
- **Trajectory outcome (`AdamW` on `S-STE(beta=0.5)`, `lr=0.04`, 60 steps):** **Diverged on all 4 seeds** (`init_eval_loss = 0.0724` → `final_eval_loss = 1.92..5.06`, `26.5×–70.0×` worse).
- **Surrogate vs independent CRN reference gradient (`sigma=0.02, M=16` CRN seeds):**
  - `mean_ste05_cos_all = -0.177` (late checkpoints: `-0.331`, anti-aligned)
  - `mean_ste05_rel_err_all = 1.314`, `mean_ste05_mag_ratio_all = 0.550`
  - `mean_ste20_cos_all = +0.134`, `mean_soft_cos_all = +0.187`
  - Split-half reference self-consistency: `mean_split_half_cos_all = +0.766`
- **Smoothing-bias `sigma` sweep (`cos` vs `sigma=0.02`):** `sigma=0.005: 0.569`, `0.02: 1.000`, `0.05: 0.652`, `0.10: 0.549` (finite-difference smoothing bias and spike-crossing variance are both non-negligible).
- **Conditioning:** `median κ(J_ref) = 235.9`, `median κ(J_ad) = 771.9`.
- **GPU throughput (RTX A4000):** `T_fwd_single = 34.3 ms`, `T_bwd_ste_single = 151.6 ms` (`4.42×`), `T_zo_2d_4seeds = 133.3 ms` (**`0.88×` of one `jax.grad` call** for 48 parallel antithetic simulations).
- **Stall probe (undamped):** Stepping without a trust-region acceptance gate at the diverged stall point overshot (`gain_gn_vs_stall = -3.37`, 95% CI `[-15.60, +8.87]`), motivating the LM trust-region acceptance gate in Block C.

**Gate decision:** All five multi-metric criteria (anti-aligned `cos`, high relative error, trajectory divergence, `κ(J_ref) = 236`, and `T_zo_48 < T_bwd_1`) triggered **Block C** downstream.

---

## 2. Block C — `JF-GN` Qualification (Synthetic & Equal-Cost AdEx)

| Control | Key Result | Verdict |
| --- | --- | --- |
| **F1** (exact `J_ad`, noise-free) | `max_K = 0.0`, `max_iterate_diff = 0.0`, `final_loss = 5.24e-32` | **PASS** |
| **F2** (planted bias + noise shrinkage, `noise_std=0.2`) | At `bias=0.2`: `JF=0.0243` beats both `AD=0.0406` and `ZO=0.0394` (`mean_K=0.391`). At `bias=1.0`: `JF=0.0411` (`24×` better than `AD=0.990`, `mean_K=0.940`). | **PASS** |
| **F3** (rotated `κ=10³` ill-conditioned, biased surrogate) | `JF-GN = 0.0`, `DF-GN = 0.0` vs `sep-CMA-ES = 1.14`, `L-BFGS = 9.57`, `Surrogate-GN = 20.57`, `AdamW = 203.0` | **PASS** |
| **F-AL** (boundary-active `x²+0.5y²<=1`, `lr=0.004, lam=10`) | `Rockafellar-AL`: `viol=0.0`, `chatter=0.00150`, `KKT=0.0134` vs `Legacy-ASPB-Hinge`: `viol=0.0`, `chatter=0.00671`, `KKT=1.673` (`125×` lower KKT). `Projected-AdamW`: `viol=0.5`. | **PASS** |

### Real AdEx Equal-Total-Wall-Clock Benchmark (`2.5 s`/seed, independent eval seeds `[9201..9208]`, `init = 0.1169`)

| Arm | Mean Eval Loss | SD | Mean Steps | Mean `K` | Notes |
| --- | --- | --- | --- | --- | --- |
| `AdamW-STE` (+ CRN best-iterate) | **`0.0349`** | `0.0169` | `14.0` | — | Captures lucky early descent before divergence |
| `L-BFGS-STE` (+ CRN best-iterate) | `0.0445` | `0.0094` | `13.0` | — | Best-iterate CRN selection prevents blow-up |
| `DF-GN` (`K ≡ 1`) | `0.0506` | **`0.0061`** | `15.5` | `1.000` | Lowest variance across seeds |
| `JF-GN` (adaptive) | `0.0580` | `0.0187` | `9.75` | `0.940` | Correctly shifts `K → 0.94` away from biased `S-STE`; beats `Surrogate-GN` |
| `Surrogate-GN` (`K ≡ 0`) | `0.0737` | `0.0478` | `12.25` | `0.000` | Highest variance among GN variants |
| `sep-CMA-ES` | `0.1169` | `0.0718` | `54.25` | — | No improvement within `2.5 s` budget |

---

## 3. Honest Scientific Disposition

1. **`JF-GN` works mathematically as derived:** It eliminates the `O(lr)` boundary chatter (`125×` lower KKT), achieves optimal bias–variance shrinkage (`F2`), solves rotated `κ=10³` systems (`F3`), and automatically rejects the biased AdEx surrogate (`mean_K = 0.940`, beating `Surrogate-GN` `0.0580` vs `0.0737`).
2. **Do NOT promote `JF-GN` upstream to `jaxfne` yet:** On the real recurrent AdEx task at a `2.5 s` wall-clock budget, paying for `jax.jacfwd` per step reduced `JF-GN` to `9.75` steps vs `DF-GN`'s `15.5` steps (`0.0506`, lowest variance). Furthermore, simply adding **CRN best-iterate checkpointing** to `AdamW-STE` (`0.0349`) or `L-BFGS-STE` (`0.0445`) prevented the Block B divergence and outperformed GN on this short budget.
3. **Practical engineering implication:** For recurrent E–I AdEx fitting, (a) always pair surrogate first-order optimizers with CRN best-iterate checkpointing (never trust final iterate), and (b) prefer `DF-GN` over `JF-GN` when `cos(S, ĝ_ref) ≈ 0` so no compute is wasted on `J_ad`.

---

## 4. Closure Checks & Practical Consolidation (`agsdr_f0_bounded_closure_checks_v1.json`)

- **Reference-gradient uncertainty convergence (`M ∈ {4, 8, 16, 32}` CRN seeds, `t ∈ {0, 15, 50}`, dev seeds `[9101, 9102]`):**

| `M` (CRN seeds) | Mean split-half `cos` | Mean rel. SE `‖SE‖ / ‖ĝ_ref‖` | Mean `soft_ste` `cos` | Mean `stop_reset` `cos` (all 6 / finite 5) |
| --- | --- | --- | --- | --- |
| `4` | `0.827` | `0.396` | `-0.053` | `NaN` (`5/6` finite) |
| `8` | `0.726` | `0.391` | `-0.010` | `NaN` (`5/6` finite) |
| `16` | `0.922` | `0.267` | `-0.050` | `NaN` (`5/6` finite) |
| `32` | **`0.955`** | **`0.198`** | **`-0.038`** | `NaN` (`+0.256` over finite `5/6`) |

  Relative SE drops monotonically (`0.396 → 0.198`, a `2.0×` reduction over an `8×` increase in `M`, compared to `√8 ≈ 2.83×` i.i.d. scaling), while split-half self-consistency rises to `0.955` at `M=32`, confirming that Monte Carlo reference noise does **not** explain the surrogate gradient failures. At `M=32`, **both** surrogate reset modes exhibit severe checkpoint-to-checkpoint sign instability rather than smooth near-orthogonality:
  - `soft_ste_cos` across the 6 checkpoints: `-0.970` (`9101/0`), `-0.703` (`9101/15`), `+0.408` (`9101/50`), `+0.964` (`9102/0`), `+0.838` (`9102/15`), `-0.767` (`9102/50`) (mean `-0.038`).
  - `stop_reset_cos` across the 6 checkpoints: `+0.980` (`9101/0`), `-0.762` (`9101/15`), `-0.846` (`9101/50`), `+0.988` (`9102/0`), **`NaN`** (`9102/15` only — poisoned the aggregate mean), `+0.921` (`9102/50`) (finite-5 mean `+0.256`).
  Both modes yield the same qualitative closure verdict: surrogate gradients flip sign violently across the AdEx trajectory and (for `stop_reset`) can emit `NaN`.
- **Forward spike correspondence:** Both `soft_ste` and `stop_reset` match `simulate_adex` with `max_spike_diff = 0.0` across all 87,500 neuron-steps; `max_v_diff_mV = 24.96` remains a reset-step voltage-trace comparison artifact and does not affect spike-driven observables.
- **Practical consolidation:** Reusable downstream tracker added at `jomission/crn_best_iterate.py` (`CRNBestIterateTracker`) with unit tests in `tests/test_crn_best_iterate.py` (`4/4` PASS). Defensive guards added to `jomission/jacobian_fusion_gn.py` (`lam <= 0` guard, variance floor `>= 0`).
- **Status:** **Optimizer investigation CLOSED.** Keep `JF-GN` strictly downstream; do **not** execute `SPEC_ASPB_SCP_P1_CONFIRMATORY.md` unchanged.
