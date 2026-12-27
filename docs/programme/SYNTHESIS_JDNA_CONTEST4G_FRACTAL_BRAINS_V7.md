# Synthesis: Contest 4G — `gcd`-Aligned Counts vs. Fine Inter-Region `E→PV` Weight (v7)

**Date:** 2026-12-27  
**Author:** HN  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`, GPU)  
**Pre-execution spec:** [`SPEC_JDNA_CONTEST4G_FRACTAL_BRAINS_V7.md`](SPEC_JDNA_CONTEST4G_FRACTAL_BRAINS_V7.md) (independent review `a2b3fa89`: `VERDICT: ACCEPT`)  
**Parent lineage:** `jdna_contest4f_fractal_brains_v6` (`works/integrated/data/jdna_contest4f_fractal_brains_v6.json`, untouched; `winner = None`)  
**Receipt:** `works/integrated/data/jdna_contest4g_fractal_brains_v7.json` (`empirical_omission_data_accessed: false`)  
**Ledger:** `works/integrated/data/contest4g_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4G_PUBLIC_SEEDS = [11501, 11502, 11503, 11504]` (`n = 4`), allowed range `[11500..11999]`. Seven deterministic SHA-256 hidden seeds derived from the frozen public ledger: `[11578, 11532, 11547, 11528, 11559, 11565, 11564]`.

## Verdict

**`winner = None` (`n_hidden_finalists = 0`).** All six candidates (`L0..L5`) passed Gates 1, 2, 3, 4, and 6 on public seeds `[11501..11504]`. None cleared Gate 5 (`FF_d4 / FF_d3 <= 1.40` across all three species simultaneously) together with Gate 7 (`downstream_mean_delta_e_hz >= +0.25 Hz`). Following the frozen stop rule, no candidate was promoted to the hidden round and no retuning was performed on `[11500..11999]`.

## Key Mechanistic Findings (`n = 4` Public Seeds)

1. **`n = 2 → n = 4` exposes large `d=4` Fano variance:** On the exact `C4E J5` / `C4F K0` baseline (`L0`), `max_ff_ratio` jumped from `1.933` (`n = 2` in 4F) to **`4.656`** (`n = 4` in 4G), with large seed-to-seed SDs at `d=4` (`mouse 10.05 ± 9.68`, `macaque 10.98 ± 8.05`, `human 10.20 ± 10.85`).
2. **Factor 2 (fine `w_epv_inter = 0.06 / 0.08 nS`, original counts):** Strongly suppresses `d=4` Fano variance across all three species — cutting `max_ff_ratio` by `1.84×` on `L1` (`4.656 → 2.529`) and `2.15×` on `L2` (`4.656 → 2.168`) and achieving **`human FF_ratio = 1.160`** on `L2` (clearing `1.40` in human!) — at the cost of a slight Gate 7 shortfall (`+0.231 Hz` vs. `+0.250 Hz` threshold, `5/7` gates).
3. **Factor 1 (`gcd`-aligned counts, lighter `E→PV` `k = 12/16`):** Preserves Gate 7 cleanly when combined with inter-region `E→PV` (`L4` and `L5` both **`+0.340 Hz`**, `6/7` gates) and cuts `max_ff_ratio` relative to `L3` local-only (`5.903 → 3.530 → 3.088`), while still exceeding `1.40`. As disclosed in the pre-execution spec, Factor 1 also shifts coupled `PV→E` (`mac 7→6`, `hum 8→6`), `SOM→E` (`hum 0→2`), and `VIP→SOM` (`mac 3→2`, `hum 0→3`); `E→SOM` remains dropped (`0`) in all three species.
4. **Conclusion:** Neither Factor 1 nor Factor 2 resolves the `FF_d4 / FF_d3 <= 1.40` vs. downstream propagation trade-off under the unrelaxed `CONTEST4D_FROZEN_GATES`.

## Frozen Public Results (`[11501..11504]`, `n = 4`)

| Candidate | Bytes | Gates | Mouse `E` (`d3→d4`) | Mouse `FF` (`d3→d4`, ×) | Macaque `E` (`d3→d4`) | Macaque `FF` (`d3→d4`, ×) | Human `E` (`d3→d4`) | Human `FF` (`d3→d4`, ×) | G5 | G7 |
|---|---:|---:|---|---|---|---|---|---|:-:|:-:|
| `L0_OrigCounts_J5_Baseline` | 1645 | **6/7** | 2.29→2.46 | 2.16±1.97 → 10.05±9.68 (×4.656) | 2.35→2.43 | 2.52±1.54 → 10.98±8.05 (×4.352) | 2.31→2.41 | 4.76±3.32 → 10.20±10.85 (×2.143) | FAIL | PASS |
| `L1_OrigCounts_FineInter_w008_006` | 1753 | 5/7 | 2.25→2.35 | 2.30±1.25 → 5.39±3.05 (×2.346) | 2.22→2.30 | 1.63±0.42 → 4.12±1.19 (×2.529) | 2.19→2.26 | 2.93±1.80 → 4.59±3.31 (×1.567) | FAIL | FAIL |
| `L2_OrigCounts_FineInter_w008_008` | 1753 | 5/7 | 2.22→2.35 | 2.15±1.03 → 4.28±2.88 (×1.990) | 2.22→2.27 | 1.93±0.80 → 4.19±1.45 (×2.168) | 2.18→2.23 | 2.76±1.41 → 3.20±2.19 (**×1.160**) | FAIL | FAIL |
| `L3_GCDCounts_LocalOnly_k12_w012` | 1645 | 5/7 | 2.29→2.43 | 1.74±1.65 → 10.29±9.64 (×5.903) | 2.34→2.45 | 2.67±1.16 → 9.47±7.54 (×3.552) | 2.33→2.46 | 2.74±1.66 → 8.33±7.06 (×3.043) | FAIL | FAIL |
| `L4_GCDCounts_Both_k12_w012_006` | 1753 | **6/7** | 2.28→2.39 | 2.81±2.19 → 6.30±5.91 (×2.242) | 2.33→2.42 | 2.63±1.02 → 9.28±8.96 (×3.530) | 2.33→2.43 | 3.91±1.64 → 8.07±7.16 (×2.064) | FAIL | PASS |
| `L5_GCDCounts_Both_k16_w012_010` | 1752 | **6/7** | 2.24→2.38 | 2.71±1.85 → 5.79±4.33 (×2.140) | 2.32→2.37 | 1.83±0.82 → 5.65±2.90 (×3.088) | 2.27→2.37 | 3.15±1.34 → 5.59±4.59 (×1.772) | FAIL | PASS |

## Gate 7: Evoked Multi-Region Propagation (`macaque`, 4-Region `d=3`, Seed `11501`)

| Candidate | `R0 dE` (Hz) | `R1 dE` (Hz) | `R2 dE` (Hz) | `R3 dE` (Hz) | Downstream Mean `dE` (Hz) | Gate 7 |
|---|---:|---:|---:|---:|---:|---|
| `L0_OrigCounts_J5_Baseline` | +13.565 | +0.324 | +0.231 | +0.278 | **+0.278** | PASS |
| `L1_OrigCounts_FineInter_w008_006` | +13.796 | +0.370 | +0.185 | +0.139 | +0.231 | FAIL |
| `L2_OrigCounts_FineInter_w008_008` | +13.704 | +0.231 | +0.231 | +0.231 | +0.231 | FAIL |
| `L3_GCDCounts_LocalOnly_k12_w012` | +13.796 | +0.370 | +0.046 | +0.185 | +0.201 | FAIL |
| `L4_GCDCounts_Both_k12_w012_006` | +13.796 | +0.463 | +0.093 | +0.463 | **+0.340** | PASS |
| `L5_GCDCounts_Both_k16_w012_010` | +13.704 | +0.417 | +0.231 | +0.370 | **+0.340** | PASS |

## Compiled `E→PV` Diagnostics (`d=3`, Seed `11501`)

- `L0`: `mouse [(0, 8, 320)]`, `macaque []` (21 dropped), `human []` (23 dropped).
- `L1`/`L2`: `mouse qi=32` (4 rules), `macaque qi=36` (4 rules), `human qi=33` (4 rules).
- `L3`: `mouse [(0, 16, 640)]`, `macaque [(0, 12, 576)]`, `human [(0, 12, 768)]` (20 dropped each).
- `L4`: `mouse qi=16` (4 rules), `macaque qi=12` (4 rules), `human qi=12` (4 rules).
- `L5`: `mouse qi=16` (4 rules), `macaque qi=18` (4 rules), `human qi=16` (4 rules).

All six candidates passed `exact_within_region_invariance = True` (`d=3 → d=4`), `zero_overflows_and_finite = True`, `physiological_rates = True`, `rate_invariance_across_depth = True`, and `8region_d5_compression = True`.
