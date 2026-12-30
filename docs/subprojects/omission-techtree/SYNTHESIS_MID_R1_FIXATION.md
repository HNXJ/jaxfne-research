# Synthesis: Tier 2 `Mid` — Rung 1 (`fixation task`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `QUALIFIED` (`6/6` noncompensatory gates `PASS`; post-exec critic `fb4b6b97`, `VERDICT: ACCEPT 97/100`)  
**Pre-exec freeze commit:** `origin/dev@6f2918f8` (critic `df4bf1a3`, `VERDICT: ACCEPT 98/100`)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r1_fixation_v1.json`  
**Seeds:** `MID_R1_DEV_SEEDS_10 = [15101..15110]` (disjoint from pilot `[15135, 15136]`; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges (`3910` within-column pairs).

## 1. Headline Result

The **exact frozen `LiteR1Params` control and background parameterization** transferred zero-shot to the 5-area laminar `Mid` `AdexEph TFNE` hierarchy (`V1 → V4 → TEO → FEF → PFC`, `N = 225`, `180 E + 45 PV`), passing **`6/6` noncompensatory gates** with **`10/10` completed trials**, mean active error **`0.4560` (95% `t₉` CI `[0.4153, 0.4967]`, `< 0.50` unrelaxed bar)**, physiological rates across all 5 areas, and bit-exact determinism (`max_rel_diff = 0.000000`).

## 2. Gate Results (`MR1-G1..MR1-G6`)

| Gate | Status | Key Measured Evidence |
|---|---|---|
| `MR1-G1_alpha0_bitwise_parity` | **PASS** | `seed=15101, n_steps=200, backend=cpu`: `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, `dv_alpha0_vs_ref = 0.0`, `dv_alpha0_jit_vs_native = 0.0`, `dv_alpha02_jit_vs_native = 0.0`, `dv_chunked_vs_unsegmented = 0.0`, `eph_cross_area_edges = 0` |
| `MR1-G2_physiological_admissibility` | **PASS** | `all_finite = True`, `max_cell_rate = 14.45 Hz (< 80)`; E means `5.44–7.32 Hz` (`[1, 25]`), PV means `7.49–9.92 Hz` (`[2, 50]`) across all 5 areas |
| `MR1-G3_autonomous_fixation` | **PASS** | `10/10` (`100%`) completed; mean active error `0.4560` (CI `[0.4153, 0.4967]`, `min=0.3599, max=0.5198`), final radius `0.1386`; beats `zero_action` (`3.5000`, `10/10`, `p=0.001953125`) and `shuffled_case2` (`11.7906`, `10/10`, `p=0.001953125`); `case2_pd_ref = 0.4173` (`10/10`) |
| `MR1-G4_ephaptic_diagnostic_recorded` | **PASS** | Paired CRN `alpha=0.02 − 0.0`: `Δerr = +0.0681` (CI `[+0.0045, +0.1317]`, `p=0.0449`), `Δr_E = +1.9742 Hz` (CI `[+1.7453, +2.2031]`, `p=0.001953125`), `Δv_corr = +0.0160` (CI `[-0.0086, +0.0405]`, `p=0.1680`) |
| `MR1-G5_dt_robustness_and_determinism` | **PASS** | `dt=0.05 ms` (`seed=15101`): `completed=True`, `all_finite=True`, `err=0.4655`, `final_r=0.1959`, `max_rate=13.73 Hz`; repeat-run `max_rel_diff = 0.0` (`<= 0.01`) |
| `MR1-G6_visualizations_generated` | **PASS** | `V0–V3` PNGs generated and visually inspected (`mid_r1_v{0..3}_*.png`) |

## 3. Laminar Firing Rates (`adexeph_alpha002`, `n = 10`)

| Area | `E` mean (Hz) | `E` 95% CI | `PV` mean (Hz) | `PV` 95% CI |
|---|---:|---|---:|---|
| `V1` | `5.44` | `[5.32, 5.56]` | `9.92` | `[9.77, 10.07]` |
| `V4` | `6.37` | `[6.19, 6.55]` | `7.94` | `[7.77, 8.11]` |
| `TEO` | `6.71` | `[6.53, 6.90]` | `7.66` | `[7.44, 7.89]` |
| `FEF` | `7.04` | `[6.84, 7.24]` | `7.51` | `[7.37, 7.64]` |
| `PFC` | `7.32` | `[7.11, 7.52]` | `7.49` | `[7.23, 7.75]` |

## 4. Notable Observations & Pre-Execution Diagnostic Note

- **Ephaptic coupling (`MR1-G4`):** As in `Lite`, `alpha = 0.02` raises excitatory rate substantially (`+1.97 Hz`, `p = 0.00195`) and slightly *increases* closed-loop active error relative to `alpha = 0.0` (`0.4560` vs `0.3879`, `Δ = +0.0681`, `p = 0.0449`), while keeping all `10/10` trials completed and mean active error inside `< 0.50` (95% `t₉` CI `[0.4153, 0.4967]`; `2/10` individual seeds slightly above `0.50`).
- **Parity diagnostic (`n_steps=100` vs `200`):** During pre-exec testing on `seed=15101, n_steps=100`, `dv_alpha0_vs_ref`, `dv_alpha0_jit_vs_native`, `dv_chunked_vs_unsegmented`, and `spike_diff_count` were all exact `0.0` / `0`, while `dv_alpha02_jit_vs_native` showed a single `float32` ULP (`3.814697265625e-06 mV`). At `n_steps=200` (used by `MR1-G1`) and on `15102` and `15135` at both `100` and `200`, all four sub-terms were exact `0.0`.
- **Boundary:** Within-model computational qualification only; zero empirical omission data accessed; no retuning against `Mid` seeds.
