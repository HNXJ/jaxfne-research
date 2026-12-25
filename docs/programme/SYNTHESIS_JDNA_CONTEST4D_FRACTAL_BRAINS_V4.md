# Synthesis: Contest 4D — 7-Gate Multi-Species Stationary Fractal JDNA + Evoked Multi-Region Propagation (v4)

**Date:** 2026-12-25  
**Author:** HN (Round 4 Lane 2 inside isolated worktree `wt_r4_c4d`, base `f61c5029`)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`)  
**Parent lineage:** `jdna_contest4c_fractal_brains_v3` (`results/integrated_city/jdna_contest4c_fractal_brains_v3.json`, left untouched)  
**Receipt:** `results/integrated_city/jdna_contest4d_fractal_brains_v4.json` (`empirical_omission_data_accessed: false`)  
**Ledger:** `results/integrated_city/contest4d_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4D_PUBLIC_SEEDS = [11201, 11202]` (all seeds `< 11200` raise `RuntimeError`). Seven SHA-256 hidden seeds derived from the frozen public ledger: `[11257, 11235, 11232, 11237, 11225, 11278, 11275]`.

## Protocol & 7 Frozen Unrelaxed Gates

- Stationary protocol: `sim_ms = 1000.0`, `warmup_ms = 300.0`, `bin_ms = 50.0` (14 stationary bins/seed = 98 bins across 7 hidden seeds).
- Gates 1–6: Exact 6 unrelaxed gates imported verbatim from `jomission/integrated/fractal_contest4.py` (`FROZEN_GATES`):
  1. `within_region_invariance`
  2. `zero_overflows_and_finite`
  3. `physiological_rates` (`2.0 <= E <= 25.0 Hz`, `PV >= 3.0 Hz`)
  4. `rate_invariance_across_depth` (`|ΔE| <= 2.0 Hz`)
  5. `decorrelated_fano_scaling` (`FF_d4 / FF_d3 <= 1.40`, `FF_d4 <= 15.0`)
  6. `8region_d5_compression` (`genome_bytes < 2048`, `bytes_per_synapse < 0.05`)
- Gate 7 (`evoked_multiregion_propagation`, frozen before evaluating any candidate):
  - Matched-seed spontaneous vs `+150 pA` on Region-0 `E` cells in the 4-region `macaque` `d=3` fractal brain (`region_levels = 2`, `warmup_ms = 300`, `stim_ms = 300`).
  - Requires `R0 dE >= +3.0 Hz`, downstream `R1..R3` mean `dE >= +0.25 Hz`, `zero_overflows == True`, and `all_finite == True`.

## Verdict

**`winner = None` (honest negative on Gate 7 across all 6 public candidates `H0..H5`).**

- No candidate passed all 7/7 frozen gates on the public seeds `[11201, 11202]`, so no finalist was promoted to the 7-seed hidden round (`hidden_results = []`, hidden seeds still deterministically derived and recorded from the frozen public ledger: `[11257, 11235, 11232, 11237, 11225, 11278, 11275]`).
- **`H1_InterEE_018_k2` (`1610 B`)** scored highest at **6/7**, passing all 6 original Contest 4 gates (including Gate 5 across all 3 species: mouse `×0.579`, macaque `×0.920`, human `×1.105`) and failing only Gate 7 (`meanDown = +0.000 Hz`).
- Raising inter-region `E->E` (`w_ee_inter_nS` from `0.01 → 0.55 nS`, `k0` from `2.0 → 4.0`) only nudged downstream `R1..R3` mean `dE` to **`+0.046 Hz`** (`H3`, `H5`) while simultaneously re-coupling depth scaling and pushing `FF_stat` ratio above `1.40` (`×1.411..×2.016`).

## Frozen Public Results (`[11201, 11202]`)

| Candidate | Bytes | Gates | Mouse `E` (d3→d4) | Mouse `FF_stat` (d3→d4, ×ratio) | Macaque `E` (d3→d4) | Macaque `FF_stat` (d3→d4, ×ratio) | Human `E` (d3→d4) | Human `FF_stat` (d3→d4, ×ratio) | 8-reg `d=5` B/syn (mou/mac/hum) |
|---|---:|---:|---|---|---|---|---|---|---|
| `H0_C4C_G4_Carryover` | 1609 | 5/7 | 2.085→2.093 | 1.204→2.042 (×1.697) | 2.063→2.062 | 1.056→1.691 (×1.601) | 2.002→2.029 | 1.119→1.527 (×1.366) | 0.0178 / 0.0199 / 0.0221 |
| `H1_InterEE_018_k2` | 1610 | **6/7** | 2.536→2.593 | 1.507→0.872 (×0.579) | 2.520→2.574 | 1.133→1.043 (×0.920) | 2.532→2.574 | 1.060→1.171 (×1.105) | 0.0211 / 0.0236 / 0.0263 |
| `H2_InterEE_025_k3` | 1610 | 5/7 | 2.886→2.924 | 1.438→1.393 (×0.968) | 2.877→2.909 | 1.569→1.461 (×0.931) | 2.844→2.884 | 0.980→1.397 (×1.425) | 0.0204 / 0.0229 / 0.0254 |
| `H3_InterEE_035_k3` | 1610 | 5/7 | 2.455→2.502 | 1.211→1.428 (×1.179) | 2.493→2.505 | 1.106→1.818 (×1.643) | 2.435→2.476 | 1.330→1.812 (×1.363) | 0.0195 / 0.0218 / 0.0242 |
| `H4_InterEE_045_k4` | 1610 | 5/7 | 2.792→2.823 | 2.181→3.402 (×1.560) | 2.760→2.785 | 1.313→1.635 (×1.245) | 2.706→2.745 | 1.278→1.802 (×1.411) | 0.0195 / 0.0218 / 0.0242 |
| `H5_InterEE_055_k4` | 1610 | 5/7 | 2.460→2.484 | 1.562→2.356 (×1.509) | 2.408→2.431 | 1.504→2.407 (×1.600) | 2.468→2.474 | 0.944→1.903 (×2.016) | 0.0195 / 0.0218 / 0.0242 |

PV rates (d3→d4 Hz): `H0` 5.41–5.70, `H1` 8.36–8.84, `H2` 8.36–8.84, `H3` 11.41–11.73, `H4` 11.43–11.80, `H5` 11.43–11.77. All 6 candidates passed Gates 1, 2, 3, 4, and 6.

## Gate 7: Evoked Multi-Region Propagation (`macaque`, 4-Region `d=3`, Seed `11201`)

| Candidate | `R0 dE` (Hz) | `R1 dE` (Hz) | `R2 dE` (Hz) | `R3 dE` (Hz) | Downstream Mean `dE` (Hz) | Overflows | Gate 7 |
|---|---:|---:|---:|---:|---:|---:|---|
| `H0_C4C_G4_Carryover` | +12.824 | +0.046 | +0.000 | +0.046 | +0.031 | 0 | **FAIL** |
| `H1_InterEE_018_k2` | +13.056 | +0.000 | +0.000 | +0.000 | +0.000 | 0 | **FAIL** |
| `H2_InterEE_025_k3` | +12.778 | +0.046 | +0.000 | +0.046 | +0.031 | 0 | **FAIL** |
| `H3_InterEE_035_k3` | +12.685 | +0.139 | +0.000 | +0.000 | +0.046 | 0 | **FAIL** |
| `H4_InterEE_045_k4` | +12.731 | +0.093 | +0.000 | +0.000 | +0.031 | 0 | **FAIL** |
| `H5_InterEE_055_k4` | +12.731 | +0.093 | -0.046 | +0.093 | +0.046 | 0 | **FAIL** |

## Mechanistic Diagnosis (Why `meanDown` Stalled at `+0.046 Hz`)

Direct inspection of compiled `enumerate_edges` on `macaque d=3` (`n_cells = 400`, `n_modules = 8`, `2 modules/region`, seed `11201`):

| Projection | `H0` edges | `H0` mean weight (units) | `H0` sum weight | `H5` edges | `H5` mean weight (units) | `H5` sum weight |
|---|---:|---:|---:|---:|---:|---:|
| `R0→R0` | 3896 | 13766.56 | 53.6M | 3680 | 16776.88 | 61.7M |
| `R0→R1` | 576 | 1152.55 | 0.66M | 504 | 6073.42 | 3.06M |
| `R0→R2` | 139 | 1145.29 | 0.16M | 107 | 1320.60 | 0.14M |
| `R0→R3` | 149 | 1139.37 | 0.17M | 109 | 1309.71 | 0.14M |

1. **Background Poisson conductance dominates:** `2100–2300 Hz × 0.6 nS × 3 ms ≈ 3.78–4.14 nS` of private excitatory conductance per E cell. Raising R0 E firing by `+12.7 Hz` across 72 cells adds only `~0.15 nS` per R1 E cell (via 504 `R0→R1` edges) and `~0.001 nS` per R2/R3 E cell.
2. **Ultrametric `rho=0.5` attenuation suppresses `R0→R2/R3`:** Even in `H5` (`w_ee_inter_nS = 0.55 nS`), `R0→R2` and `R0→R3` carry only `107` and `109` edges at mean weights barely above `H0` (`1320` vs `1145` units).
3. **FF–propagation trade-off:** Raising `w_ee_inter_nS` at `rho=0.5` strengthens `R0→R1` enough to nudge `R1` to `+0.09..+0.14 Hz` while re-correlating depth scaling (`FF_stat` ratio climbs to `1.51–2.02` in `H5`).

## Recommendation for Contest 4E

Do **not** relax Gate 7 or Gate 5. To pass both decorrelated stationary `FF_stat` and `meanDown >= +0.25 Hz`, `Contest 4E` should test architectures that:
1. Reduce the background private Poisson conductance ratio (or increase inter-region `E->E` with `rho_ee_inter = 1.0` so `R0→R2/R3` are not exponentially starved).
2. Add balanced feedforward `E->PV` damping alongside stronger long-range `E->E` so evoked propagation reaches `R1..R3` without pushing spontaneous `FF_d4 / FF_d3` past `1.40`.
