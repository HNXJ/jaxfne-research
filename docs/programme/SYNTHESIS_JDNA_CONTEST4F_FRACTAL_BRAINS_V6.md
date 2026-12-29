# Synthesis: Contest 4F — `gcd`-Aligned Local × Inter-Region `E→PV` Feedforward Inhibition (v6)

**Date:** 2026-12-26  
**Author:** HN  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`)  
**Parent lineage:** `jdna_contest4e_fractal_brains_v5` (`results/integrated_city/jdna_contest4e_fractal_brains_v5.json`, untouched)  
**Receipt:** `works/integrated/data/jdna_contest4f_fractal_brains_v6.json` (`empirical_omission_data_accessed: false`, `elapsed_s = 800.6 s`)  
**Ledger:** `works/integrated/data/contest4f_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4F_PUBLIC_SEEDS = [11401, 11402]`, allowed range `[11400..11999]`. Seven deterministic SHA-256 hidden seeds derived from the frozen public ledger: `[11411, 11463, 11419, 11432, 11488, 11476, 11427]`.

## Key Compiler Discovery (`gcd`-Quantized Rule Dropping)

In `jaxfne.experimental_hpc.fractal_jdna.compile_genome`, every connection rule enforces integer out-degree via `unit = n_A // gcd(n_A, n_B)` and drops any rule where `round(k_target / grp / unit) < 1` as `"rounds to no synapse"`:

- `mouse` (`E=40, PV=5, SOM=3, VIP=2`): `E→PV unit = 8` (`gcd = 5`), `E→SOM unit = 40` (`gcd = 1`).
- `macaque` (`E=36, PV=7, SOM=4, VIP=3`): `E→PV unit = 36` (`gcd = 1`), `E→SOM unit = 9` (`gcd = 4`).
- `human` (`E=33, PV=8, SOM=4, VIP=5`): `E→PV unit = 33` (`gcd = 1`), `E→SOM unit = 33` (`gcd = 1`).

Consequently, historic local `E→PV` (`k0 = 10.0`) and `E→SOM` (`k0 = 4.0`) rules compiled to **zero synapses** in macaque and human across Contests 4C–4E (logged explicitly in `K0`'s `in_degrees_dropped`: 21 dropped rules, `epv_rules_kept = 0`). Contest 4F resolves this with `k = 36.0`, yielding strictly positive compiled `E→PV` synapses in all three species (`mouse qi=32`, `macaque qi=36`, `human qi=33`).

## Verdict

**`winner = None` (`n_hidden_finalists = 0`), with clear mechanistic separation of local vs. long-range `E→PV`.**

- All six candidates (`K0..K5`) passed Gates 1, 2, 3, 4, and 6 on public seeds `[11401, 11402]`. None cleared Gate 5 (`FF_d4 / FF_d3 <= 1.40` across all three species) simultaneously with Gate 7 (`downstream_mean_delta_e_hz >= +0.25 Hz`).
- **`K1_J5_LocalEPV36_w008` (`1645 B`, local `E→PV` only)** dominated `K0` at **identical genome size**: lower `max_ff_ratio` (`1.933 → 1.816`) and higher downstream propagation (`+0.262 → +0.355 Hz`).
- **`K3_J5_InterEPV36_w010` (`1752 B`, strong inter-region `E→PV`)** achieved the lowest `max_ff_ratio` (`1.671`, `-13.6%` vs. `K0`) and missed Gate 7 by `0.003 Hz` (`+0.247 Hz`).
- **`K4_J5_BothEPV36_w008_004` (`1753 B`, local + gentle inter-region `E→PV`)** nearly doubled downstream propagation (`+0.262 → +0.494 Hz`; `R1 = +0.926`, `R2 = +0.463`, `R3 = +0.093 Hz`) and dropped macaque `FF_ratio` below `1.0` (`0.88`), failing Gate 5 on `mouse` (`1.44`) and `human` (`2.17`).
- **`K5_J5_BothEPV36_w012_010` (`1752 B`, strong local + strong inter-region `E→PV`)** reduced raw `d=4` `FF_stat` more than `2×` vs. `K0` (`4.31/4.59/6.42 → 2.37/2.56/2.66`), while raising `PV` rates to `8.63–10.16 Hz`.
- The seven unrelaxed gates from `CONTEST4D_FROZEN_GATES` were preserved unchanged; no finalist was promoted to the hidden round.

## Frozen Public Results (`[11401, 11402]`)

| Candidate | Bytes | Gates | Mouse `E` (`d3→d4`) | Mouse `FF_stat` (`d3→d4`, ×) | Macaque `E` (`d3→d4`) | Macaque `FF_stat` (`d3→d4`, ×) | Human `E` (`d3→d4`) | Human `FF_stat` (`d3→d4`, ×) | G5 | G7 |
|---|---:|---:|---|---|---|---|---|---|:-:|:-:|
| `K0_C4E_J5_NoEPV_Baseline` | 1645 | **6/7** | 2.33→2.48 | 3.55→4.31 (×1.21) | 2.29→2.37 | 2.59→4.59 (×1.77) | 2.22→2.34 | 3.32→6.42 (×1.93) | FAIL | PASS |
| `K1_J5_LocalEPV36_w008` | 1645 | **6/7** | 2.31→2.45 | 4.84→5.21 (×1.08) | 2.27→2.34 | 2.82→5.12 (×1.82) | 2.18→2.31 | 3.25→4.53 (×1.40) | FAIL | PASS |
| `K2_J5_InterEPV36_w004` | 1753 | 5/7 | 2.29→2.39 | 2.67→3.90 (×1.46) | 2.30→2.36 | 2.34→5.70 (×2.44) | 2.23→2.30 | 2.72→4.54 (×1.67) | FAIL | FAIL |
| `K3_J5_InterEPV36_w010` | 1752 | 5/7 | 2.26→2.32 | 2.99→3.02 (×1.01) | 2.24→2.28 | 3.12→3.91 (×1.25) | 2.22→2.26 | 2.24→3.75 (×1.67) | FAIL | FAIL |
| `K4_J5_BothEPV36_w008_004` | 1753 | **6/7** | 2.29→2.37 | 2.64→3.79 (×1.44) | 2.29→2.32 | 2.67→2.33 (×0.88) | 2.26→2.28 | 2.35→5.10 (×2.17) | FAIL | PASS |
| `K5_J5_BothEPV36_w012_010` | 1752 | 5/7 | 2.59→2.70 | 1.21→2.37 (×1.97) | 2.55→2.64 | 1.25→2.56 (×2.05) | 2.53→2.59 | 1.96→2.66 (×1.35) | FAIL | FAIL |

## Gate 7: Evoked Multi-Region Propagation (`macaque`, 4-Region `d=3`, Seed `11401`)

| Candidate | `R0 dE` (Hz) | `R1 dE` (Hz) | `R2 dE` (Hz) | `R3 dE` (Hz) | Downstream Mean `dE` (Hz) | Gate 7 |
|---|---:|---:|---:|---:|---:|---|
| `K0_C4E_J5_NoEPV_Baseline` | +13.750 | +0.602 | +0.046 | +0.139 | +0.262 | **PASS** |
| `K1_J5_LocalEPV36_w008` | +13.750 | +0.648 | +0.231 | +0.185 | +0.355 | **PASS** |
| `K2_J5_InterEPV36_w004` | +13.657 | +0.370 | +0.139 | +0.046 | +0.185 | FAIL |
| `K3_J5_InterEPV36_w010` | +13.750 | +0.509 | +0.139 | +0.093 | +0.247 | FAIL |
| `K4_J5_BothEPV36_w008_004` | +13.750 | +0.926 | +0.463 | +0.093 | **+0.494** | **PASS** |
| `K5_J5_BothEPV36_w012_010` | +13.519 | +0.278 | +0.139 | +0.185 | +0.201 | FAIL |

## Compiled `enumerate_edges` (`macaque`, `d=3`, Seed `11401`)

| Candidate | `E→E` (`R0→R0/R1/R2/R3`) | `E→PV` (`R0→R0/R1/R2/R3`) | `E→PV` Rules Kept | Dropped Rules |
|---|---|---|---:|---:|
| `K0_C4E_J5_NoEPV_Baseline` | 2880 / 720 / 257 / 247 | 0 / 0 / 0 / 0 | 0 | 21 |
| `K1_J5_LocalEPV36_w008` | 2880 / 720 / 257 / 247 | 504 / 0 / 0 / 0 | 1 | 20 |
| `K2_J5_InterEPV36_w004` | 2880 / 720 / 254 / 250 | 504 / 504 / 259 / 245 | 3 | 22 |
| `K3_J5_InterEPV36_w010` | 2880 / 720 / 254 / 250 | 504 / 504 / 259 / 245 | 3 | 22 |
| `K4_J5_BothEPV36_w008_004` | 2880 / 720 / 254 / 250 | 1008 / 504 / 259 / 245 | 4 | 21 |
| `K5_J5_BothEPV36_w012_010` | 2880 / 720 / 254 / 250 | 1008 / 504 / 259 / 245 | 4 | 21 |

## Next Step (Contest 4G)

With `K1` and `K4` showing that restoring real `E→PV` feedback improves propagation while `K5` halves raw `d=4` `FF_stat`, the remaining blocker is the `human`/`mouse` `d4/d3` ratio (`>1.40`) under `n=2` public seeds. Contest 4G should either (a) use species counts with larger `gcd(n_E, n_PV)` so `E→PV` and `E→SOM` operate in moderate physiological degree regimes without `unit = 33–36` quantization, or (b) run a finer local+inter `E→PV` sweep around `K3`/`K4` (`w_inter ∈ [0.06, 0.08]`, `w_local ∈ [0.08, 0.12]`) with `n >= 4` public seeds to reduce finite-sample `FF_stat` ratio noise.
