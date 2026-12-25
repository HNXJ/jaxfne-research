# Synthesis: Contest 4E — 7-Gate Multi-Species Stationary Fractal JDNA + Evoked Propagation (`rho_ee_inter = 1.0`, v5)

**Date:** 2026-12-25  
**Author:** HN (Round 5 Lane 1 inside isolated worktree `wt_r5_c4e`, base `895b9920`)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`)  
**Parent lineage:** `jdna_contest4d_fractal_brains_v4` (`results/integrated_city/jdna_contest4d_fractal_brains_v4.json`, left untouched)  
**Receipt:** `results/integrated_city/jdna_contest4e_fractal_brains_v5.json` (`empirical_omission_data_accessed: false`, summed `elapsed_s = 872.1 s`)  
**Ledger:** `results/integrated_city/contest4e_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4E_PUBLIC_SEEDS = [11301, 11302]` (all seeds `< 11300` raise `RuntimeError`). Seven SHA-256 hidden seeds derived from the frozen public ledger: `[11372, 11325, 11378, 11349, 11340, 11328, 11330]`.

## Protocol & 7 Frozen Unrelaxed Gates

- Stationary protocol: `sim_ms = 1000.0`, `warmup_ms = 300.0`, `bin_ms = 50.0` (14 stationary bins/seed = 98 bins across 7 hidden seeds).
- Exact same 7 unrelaxed noncompensatory gates frozen in `CONTEST4D_FROZEN_GATES` (`jomission/integrated/fractal_contest4d.py`):
  1. `within_region_invariance`
  2. `zero_overflows_and_finite`
  3. `physiological_rates` (`2.0 <= E <= 25.0 Hz`, `PV >= 3.0 Hz`)
  4. `rate_invariance_across_depth` (`|ΔE| <= 2.0 Hz`)
  5. `decorrelated_fano_scaling` (`FF_d4 / FF_d3 <= 1.40`, `FF_d4 <= 15.0`)
  6. `8region_d5_compression` (`genome_bytes < 2048`, `bytes_per_synapse < 0.05`)
  7. `evoked_multiregion_propagation` (`macaque`, 4-region `d=3`, `+150 pA` on `R0` `E` cells: `R0 dE >= +3.0 Hz`, downstream `R1..R3` mean `dE >= +0.25 Hz`, `zero_overflows == True`, `all_finite == True`)

## Verdict

**`winner = None` — but Gate 7 (`evoked_multiregion_propagation`) is PASSED for the first time (`J4` and `J5`).**

- Directly testing the Contest 4D `enumerate_edges` diagnosis (`rho_ee_inter = 1.0` + trimmed private Poisson conductance) broke the Gate 7 ceiling:
  - **`J4_Rho1_TrimPois_Inter075_k35` (`1650 B`)** passed **6/7** gates, including **Gate 7 PASS** (`R0 = +13.657 Hz`, `R1 = +0.463 Hz`, `R2 = +0.139 Hz`, `R3 = +0.185 Hz`, `meanDown = +0.262 Hz`, `0` overflows).
  - **`J5_Rho1_TrimPois_Inter085_k40` (`1645 B`)** passed **6/7** gates, including **Gate 7 PASS** (`R0 = +13.843 Hz`, `R1 = +0.556 Hz`, `R2 = +0.185 Hz`, `R3 = +0.185 Hz`, `meanDown = +0.309 Hz`, `0` overflows).
  - Negative control **`J0_C4D_H1_Carryover` (`1610 B`, `rho_ee_inter = 0.5`)** passed **6/7**, failing only Gate 7 (`meanDown = +0.015 Hz`) as expected.
- No candidate passed all 7/7 gates simultaneously on public seeds `[11301, 11302]`, so no finalist was promoted to the 7-seed hidden round (`hidden_results = []`, hidden seeds deterministically derived and recorded as `[11372, 11325, 11378, 11349, 11340, 11328, 11330]`).
- **`J1`–`J5` cleanly isolate the remaining bottleneck:** strengthening un-damped long-range `E->E` (`rho_ee_inter = 1.0`, `0.40→0.85 nS`) without paired long-range `E->PV` feedforward inhibition pushes spontaneous `FF_stat` ratio (`d4/d3`) from `1.00–1.34` (`J0`) up to `2.15–3.74` (`J4`) and `2.45–4.57` (`J5`).

## Frozen Public Results (`[11301, 11302]`)

| Candidate | Bytes | Gates | Mouse `E` (d3→d4) | Mouse `FF_stat` (d3→d4, ×ratio) | Macaque `E` (d3→d4) | Macaque `FF_stat` (d3→d4, ×ratio) | Human `E` (d3→d4) | Human `FF_stat` (d3→d4, ×ratio) | 8-reg `d=5` B/syn (mou/mac/hum) |
|---|---:|---:|---|---|---|---|---|---|---|
| `J0_C4D_H1_Carryover` | 1610 | **6/7** | 2.536→2.548 | 1.132→1.137 (×1.004) | 2.542→2.550 | 0.763→0.880 (×1.153) | 2.541→2.547 | 1.044→1.395 (×1.336) | 0.02109 / 0.02364 / 0.02630 |
| `J1_Rho1_TrimPois_Inter040_k25` | 1645 | 4/7 | 2.004→1.975 | 0.927→1.493 (×1.611) | 1.994→2.001 | 0.991→1.712 (×1.728) | 1.994→1.989 | 1.344→1.536 (×1.143) | 0.01872 / 0.02097 / 0.02326 |
| `J2_Rho1_TrimPois_Inter055_k30` | 1650 | 4/7 | 2.067→2.049 | 0.991→2.126 (×2.146) | 2.031→2.045 | 1.472→2.042 (×1.387) | 1.978→2.012 | 2.115→2.152 (×1.018) | 0.01750 / 0.01959 / 0.02171 |
| `J3_Rho1_TrimPois_Inter065_k35` | 1648 | 5/7 | 2.143→2.173 | 2.112→3.390 (×1.605) | 2.148→2.171 | 1.671→3.386 (×2.026) | 2.140→2.132 | 2.563→5.281 (×2.060) | 0.01637 / 0.01831 / 0.02028 |
| `J4_Rho1_TrimPois_Inter075_k35` | 1650 | **6/7** | 2.203→2.281 | 2.152→4.631 (×2.152) | 2.192→2.272 | 2.081→6.144 (×2.953) | 2.229→2.277 | 2.450→9.166 (×3.741) | 0.01639 / 0.01834 / 0.02030 |
| `J5_Rho1_TrimPois_Inter085_k40` | 1645 | **6/7** | 2.393→2.504 | 3.184→8.672 (×2.724) | 2.396→2.511 | 4.418→10.817 (×2.448) | 2.365→2.574 | 3.893→17.793 (×4.570) | 0.01634 / 0.01828 / 0.02024 |

PV rates (d3→d4 Hz): `J0` 8.32–8.91, `J1` 7.69–8.52, `J2` 7.31–8.01, `J3` 6.65–7.28, `J4` 7.35–8.02, `J5` 6.94–7.60. All 6 candidates passed Gates 1, 2, 4, and 6. `J1` and `J2` missed Gate 3 marginally (`E = 1.975–1.994 Hz < 2.0 Hz`); `J3`, `J4`, and `J5` passed Gate 3 cleanly (`2.132–2.574 Hz`).

## Gate 7: Evoked Multi-Region Propagation (`macaque`, 4-Region `d=3`, Seed `11301`)

| Candidate | `R0 dE` (Hz) | `R1 dE` (Hz) | `R2 dE` (Hz) | `R3 dE` (Hz) | Downstream Mean `dE` (Hz) | Overflows | Gate 7 |
|---|---:|---:|---:|---:|---:|---:|---|
| `J0_C4D_H1_Carryover` | +12.731 | +0.046 | +0.000 | +0.000 | +0.015 | 0 | FAIL |
| `J1_Rho1_TrimPois_Inter040_k25` | +13.519 | +0.046 | +0.093 | +0.093 | +0.077 | 0 | FAIL |
| `J2_Rho1_TrimPois_Inter055_k30` | +13.704 | +0.231 | +0.139 | +0.278 | +0.216 | 0 | FAIL |
| `J3_Rho1_TrimPois_Inter065_k35` | +13.935 | +0.278 | +0.000 | +0.046 | +0.108 | 0 | FAIL |
| `J4_Rho1_TrimPois_Inter075_k35` | +13.657 | +0.463 | +0.139 | +0.185 | **+0.262** | 0 | **PASS** |
| `J5_Rho1_TrimPois_Inter085_k40` | +13.843 | +0.556 | +0.185 | +0.185 | **+0.309** | 0 | **PASS** |

## Compiled `enumerate_edges` Inter-Region Projections (`macaque d=3`, Seed `11301`)

| Candidate | `R0→R0` (edges / mean w / sum w) | `R0→R1` (edges / mean w / sum w) | `R0→R2` (edges / mean w / sum w) | `R0→R3` (edges / mean w / sum w) |
|---|---|---|---|---|
| `J0_C4D_H1_Carryover` (`rho=0.5`) | 3392 / 14923.8 / 50.62M | 432 / 1349.0 / 0.58M | 114 / 1354.0 / 0.15M | 102 / 1278.2 / 0.13M |
| `J1_Rho1_TrimPois_Inter040_k25` (`rho=1.0`) | 3464 / 15438.0 / 53.48M | 576 / 7545.9 / 4.35M | 186 / 10806.0 / 2.01M | 174 / 11788.1 / 2.05M |
| `J2_Rho1_TrimPois_Inter055_k30` (`rho=1.0`) | 3536 / 16662.6 / 58.92M | 648 / 13225.5 / 8.57M | 225 / 18388.8 / 4.14M | 207 / 18974.8 / 3.93M |
| `J3_Rho1_TrimPois_Inter065_k35` (`rho=1.0`) | 3608 / 17924.1 / 64.67M | 720 / 17833.2 / 12.84M | 262 / 24727.7 / 6.48M | 242 / 25540.2 / 6.18M |
| `J4_Rho1_TrimPois_Inter075_k35` (`rho=1.0`) | 3608 / 19042.3 / 68.70M | 720 / 20377.2 / 14.67M | 262 / 27199.5 / 7.13M | 242 / 28959.7 / 7.01M |
| `J5_Rho1_TrimPois_Inter085_k40` (`rho=1.0`) | 3608 / 19969.8 / 72.05M | 720 / 23183.0 / 16.69M | 262 / 32592.5 / 8.54M | 242 / 32489.3 / 7.86M |

Switching `rho_ee_inter` from `0.5` to `1.0` and raising `w_ee_inter_nS` to `0.75–0.85 nS` raised total `R0→R2` and `R0→R3` synaptic weight by **46×–60×** (`0.13–0.15M` → `7.01–8.54M` units), turning every downstream region (`R1`, `R2`, `R3`) strictly positive under `+150 pA` `R0` stimulation (`J4`: `+0.463 / +0.139 / +0.185 Hz`; `J5`: `+0.556 / +0.185 / +0.185 Hz`).

## Recommendation for Contest 4F

Do **not** relax Gate 5 or Gate 7. With `J4`/`J5` proving Gate 7 is achievable, the exact next architectural test is adding **long-range feedforward `Conn("E", "PV", ..., first_level=1, rho=1.0)`** paired with `Conn("E", "E", ..., first_level=1, rho=1.0)` so that spontaneous fluctuations across depth are actively quenched (`FF_d4 / FF_d3 <= 1.40`) while transient `+150 pA` `R0` evoked pulses still drive `R1..R3` above `+0.25 Hz` mean `dE`.
