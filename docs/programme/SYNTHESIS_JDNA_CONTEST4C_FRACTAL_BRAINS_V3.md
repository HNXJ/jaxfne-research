# Synthesis: Contest 4C — Multi-Species Stationary Fractal JDNA Brains + Evoked Propagation (v3)

**Date:** 2026-12-25  
**Author:** HN (Round 3 Lane 1 inside isolated worktree `wt_r3_c4c`, base `284b28e4`)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`, `ADEX_CELL_TYPE_DEFAULTS` keys `E`, `PV`, `SOM`, `VIP`)  
**Parent lineage:** `jdna_contest4b_fractal_brains_v2` (`results/integrated_city/jdna_contest4b_fractal_brains_v2.json`, left untouched)  
**Receipt:** `results/integrated_city/jdna_contest4c_fractal_brains_v3.json` (`empirical_omission_data_accessed: false`)  
**Ledger:** `results/integrated_city/contest4c_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4C_PUBLIC_SEEDS = [10701, 10702]` (all seeds `< 10700` raise `RuntimeError`). Seven hidden seeds derived from SHA-256 of the frozen public ledger: `[10736, 10791, 10795, 10785, 10737, 10711, 10738]`.

## Protocol Delta (vs Contest 4B)

- `sim_ms`: `750.0 -> 1000.0` ms
- `warmup_ms`: `300.0` ms (`bin_ms = 50.0` ms → **14 stationary bins per seed**, **98 bins** across 7 hidden seeds vs C4B's 9 bins/seed / 63 total bins)
- Diagnostic early window `50..300 ms` (5 bins) logged alongside stationary `300..1000 ms` (14 bins) and full 20-bin profiles.
- Exact same **6 unrelaxed noncompensatory gates** imported verbatim from `jomission/integrated/fractal_contest4.py` (`FROZEN_GATES`).
- Post-contest **evoked multi-region propagation diagnostic** (matched-seed spontaneous vs `+150 pA` Region-0 E-drive-elevated comparison on the 4-region `macaque` `d=3` brain, `warmup_ms = 300`, `stim_ms = 300`).

## Verdict

**WINNER: `G4_Compact_HighPV_LowEE` (`1609 B`, 6/6 gates on public and 7-seed hidden rounds).**

1. **Public round (`[10701, 10702]`):** Three candidates passed all **6/6** gates — `G1_C4B_F2_Carryover` (`1643 B`), `G3_Compact_Dense_PV_SOM` (`1611 B`), and `G4_Compact_HighPV_LowEE` (`1609 B`). Under the frozen smallest-bytes tie-breaker, **`G4_Compact_HighPV_LowEE` (`1609 B`)** was promoted to the 7-seed hidden round.
   - `G0_v1_Baseline_NegCtrl` (`1533 B`) passed **4/6**, failing `decorrelated_fano_scaling` and `8region_d5_compression` as expected.
   - `G2_C4B_F5_Dense_PV_SOM` (`1650 B`) passed **5/6**, narrowly missing Gate 5 on mouse (`×1.406 > 1.40`).
   - `G5_Compact_AI_3Species` (`1607 B`) passed **5/6**, failing `physiological_rates` (`E = 1.75–1.76 < 2.0`, `PV = 0.84–0.97 < 3.0`) under zero DC drive.
2. **Hidden round (`G4_Compact_HighPV_LowEE`, 7 SHA-256 seeds `[10736, 10791, 10795, 10785, 10737, 10711, 10738]`, 98 stationary bins):** Passed all **6/6** gates across all 3 species with zero overflows and flat depth scaling (`×1.167..1.330 ≤ 1.40`, pooled `×1.162..1.320`).
3. **Evoked multi-region propagation diagnostic (honest negative):** On the 4-region `macaque` `d=3` brain (`72` Region-0 E cells stimulated with `+150 pA`), Region-0 E rate jumped `+12.963 Hz` (`2.037 → 15.000 Hz`) with zero overflows, while local `PV`/`SOM` and downstream regions `R1..R3` showed **`+0.000 Hz`** change (`pass = False`).

## Frozen Public Results (`[10701, 10702]`, `sim_ms=1000`, `warmup_ms=300`)

| Candidate | Bytes | Gates | Mouse `E` (d3→d4 Hz) | Mouse `FF_stat` (d3→d4, ×ratio) | Mouse `FF_early` | Macaque `FF_stat` (d3→d4, ×ratio) | Macaque `FF_early` | Human `FF_stat` (d3→d4, ×ratio) | Human `FF_early` | 8-reg `d=5` B/syn (mou/mac/hum) |
|---|---:|---:|---|---|---|---|---|---|---|---|
| `G0_v1_Baseline_NegCtrl` | 1533 | 4/6 | 5.44→5.48 | 1.52→1.42 (×0.935) | 63.8→128.0 | 2.54→4.69 (×1.845) | 31.3→60.6 | 3.30→4.93 (×1.495) | 26.1→52.1 | 0.2395 / 0.3327 / 0.4839 |
| `G1_C4B_F2_Carryover` | 1643 | **6/6** | 2.13→2.14 | 0.53→0.57 (×1.064) | 33.5→67.4 | 0.94→0.84 (×0.900) | 29.5→64.2 | 1.06→1.05 (×0.995) | 27.2→55.3 | **0.0254 / 0.0275 / 0.0364** |
| `G2_C4B_F5_Dense_PV_SOM` | 1650 | 5/6 | 3.28→3.30 | 0.65→0.92 (×1.406) | 58.9→121.1 | 1.18→1.18 (×0.998) | 51.0→102.2 | 1.27→0.79 (×0.618) | 44.2→92.8 | **0.0194 / 0.0214 / 0.0238** |
| `G3_Compact_Dense_PV_SOM` | 1611 | **6/6** | 2.99→3.01 | 1.08→1.25 (×1.151) | 57.1→116.2 | 0.99→1.00 (×1.004) | 49.3→97.8 | 0.71→0.64 (×0.890) | 42.6→88.0 | **0.0189 / 0.0209 / 0.0232** |
| `G4_Compact_HighPV_LowEE` | **1609** | **6/6** | 2.14→2.09 | 1.22→1.15 (×0.939) | 42.1→84.7 | 1.20→1.61 (×1.345) | 36.2→77.3 | 1.22→1.17 (×0.960) | 30.8→71.1 | **0.0178 / 0.0199 / 0.0221** |
| `G5_Compact_AI_3Species` | 1607 | 5/6 | 1.76→1.76 | 2.25→1.86 (×0.826) | 36.0→72.1 | 2.05→2.07 (×1.006) | 34.5→65.6 | 1.82→2.15 (×1.177) | 30.8→59.3 | **0.0158 / 0.0179 / 0.0198** |

PV rates (public d3→d4 Hz): `G0` 22.16–22.43, `G1` 6.42–6.80, `G2` 10.93–11.14, `G3` 9.21–9.42, `G4` 5.63–5.92, `G5` 0.84–0.97 (fails `≥ 3.0 Hz`).

## Hidden Round Results (`G4_Compact_HighPV_LowEE`, 7 SHA-256 Seeds, 98 Stationary Bins/Depth)

| Species | `E` rate (d3→d4 Hz) | `PV` rate (d3→d4 Hz) | `FF_stat` (d3→d4) | `FF_stat` ratio | Pooled `FF_stat` (d3→d4, ×ratio) | `FF_early` (d3→d4) | Gate 5 |
|---|---|---|---|---:|---|---|---|
| Mouse | 2.078→2.081 | 5.694→5.617 | 1.835→2.204 | **1.201** | 1.884→2.228 (×1.183) | 38.561→79.056 | **PASS** |
| Macaque | 2.068→2.059 | 5.528→5.598 | 1.654→1.930 | **1.167** | 1.684→1.957 (×1.162) | 35.550→74.760 | **PASS** |
| Human | 2.045→2.049 | 5.523→5.614 | 1.270→1.689 | **1.330** | 1.286→1.698 (×1.320) | 30.369→67.353 | **PASS** |

All 6 gates passed: `within_region_invariance`, `zero_overflows_and_finite`, `physiological_rates`, `rate_invariance_across_depth`, `decorrelated_fano_scaling`, and `8region_d5_compression` (`1609 B`, `0.0178 / 0.0199 / 0.0221 B/syn`).

## Evoked Multi-Region Propagation Diagnostic (`G4_Compact_HighPV_LowEE`, Macaque 4-Region `d=3`, Seed `10701`)

| Region | Spont `E` (Hz) | Evoked `E` (Hz) | `ΔE` (Hz) | Spont `PV` (Hz) | Evoked `PV` (Hz) | `ΔPV` (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| `R0` (stimulated, 72 E cells, `+150 pA`) | 2.037 | 15.000 | **+12.963** | 5.476 | 5.476 | 0.000 |
| `R1` | 2.222 | 2.222 | 0.000 | 5.714 | 5.714 | 0.000 |
| `R2` | 2.361 | 2.361 | 0.000 | 5.714 | 5.714 | 0.000 |
| `R3` | 2.037 | 2.037 | 0.000 | 5.952 | 5.952 | 0.000 |

- Overflows: `0` (`zero_overflows: true`, `all_finite: true`).
- Diagnostic verdict: **`pass = false`** (`r0_elevated = true`, `downstream_responded = false`).

## Interpretation & Contest 4D Recommendation

- The 14-bin stationary protocol (`98` hidden bins per species/depth) produced a clean **6/6 hidden-round winner** (`G4_Compact_HighPV_LowEE`, `1609 B`, `0.0178..0.0221 B/syn`, `FF_stat = 1.270..2.204`, depth ratios `1.167..1.330`).
- Separating early (`50..300 ms`) from stationary (`300..1000 ms`) reduces `FF` by **21.0–40.0×** on `G4` hidden seeds.
- The honest negative evoked diagnostic shows that `G4`'s ultra-weak `E->E` inter-region (`w_ee_inter_nS = 0.01 nS`) and local `E->PV` (`0.07 nS`) / `E->SOM` (`0.06 nS`) synapses do not recruit local inhibitory feedback or downstream `R1..R3` rate changes under a `+150 pA` Region-0 E-drive pulse. Contest 4D should add an evoked inter-region propagation gate alongside the 6 frozen gates to jointly optimize decorrelated stationary `FF` and functional multi-region signal transmission.
