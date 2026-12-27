# Specification: Contest 4G — `gcd`-Aligned Counts vs. Fine Inter-Region `E→PV` Weight (v7)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `PRE_EXECUTION_SPEC` (no simulations run yet; pending independent non-writer review before execution)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`)  
**Parent lineage:** `jdna_contest4f_fractal_brains_v6` (`works/integrated/data/jdna_contest4f_fractal_brains_v6.json`, untouched; `winner = None`)  
**Output receipt:** `works/integrated/data/jdna_contest4g_fractal_brains_v7.json`  
**Output ledger:** `works/integrated/data/contest4g_fractal_ledger.jsonl`  
**Firewalls:** `empirical_omission_data_accessed = false` · fresh disjoint seeds `[11500..11999]` (zero overlap with 4C–4F).

## 1. Scientific Question & Competing Hypotheses

In Contest 4F (`works/integrated/data/jdna_contest4f_fractal_brains_v6.json`), `compile_genome`'s integer out-degree quantization `unit = n_A // gcd(n_A, n_B)` forced `k = 36.0` on original `FRACTAL_SPECIES_COUNTS` (`mouse (40,5) -> u=8`, `macaque (36,7) -> u=36`, `human (33,8) -> u=33`). No candidate cleared both Gate 5 (`FF_d4 / FF_d3 <= 1.40` across all 3 species) and Gate 7 (`downstream_mean_delta_e >= +0.25 Hz`) simultaneously (`winner = None`, `n_hidden_finalists = 0`):
- `K1` (local `E→PV` only, `w = 0.08 nS`): `6/7`, `max_ff_ratio = 1.816`, Gate 7 `+0.355 Hz` (PASS).
- `K3` (inter `E→PV` only, `w = 0.10 nS`): `5/7`, `max_ff_ratio = 1.671` (lowest), Gate 7 `+0.247 Hz` (missed by `0.003 Hz`).
- `K4` (both `w = 0.08 / 0.04 nS`): `6/7`, `max_ff_ratio = 2.168` (macaque `0.88`!), Gate 7 `+0.494 Hz` (PASS).

**Contest 4G tests two competing mechanistic explanations for the 4F `6/7` ceiling:**
- **Factor 1 (`gcd`-quantized over-connection):** Does replacing `(36, 7, 4, 3)` and `(33, 8, 4, 5)` with `gcd`-aligned species counts preserving `n_mod = 50` — `mouse (40, 5, 3, 2) [u=8]`, `macaque (36, 6, 4, 4) [u=6]`, `human (32, 8, 4, 6) [u=4]` — permit ~`2–3×` lighter compiled `E→PV` projections (`k = 12` or `k = 16`, strictly nonzero in all 3 species) that stabilize `FF_d4 / FF_d3 <= 1.40` while preserving Gate 7?
- **Factor 2 (fine inter-region `w_epv_inter` bracketing):** On the original counts (`k = 36`), does interpolating `w_epv_inter` between `K4` (`0.04 nS`) and `K3` (`0.10 nS`) at `0.06` and `0.08 nS` clear both Gate 5 and Gate 7?
- **Null / negative hypothesis:** Neither factor clears `7/7` across all 3 species at `n = 4` public seeds, supporting an intrinsic `d=3 → d=4` Fano-ratio vs. downstream-propagation trade-off within the `C4E J5` fractal motif.

## 2. Candidate Set (`L0..L5`, Parent = `C4E J5_Rho1_TrimPois_Inter085_k40`)

| Candidate | Species Counts | Local `E→PV` (`k, w`) | Inter `E→PV` (`k, w, ρ`) | Expected `E→PV` `unit` (`M/Mac/H`) | Role |
|---|---|---|---|---|---|
| `L0_OrigCounts_J5_Baseline` | Original `(40,5)/(36,7)/(33,8)` | `10.0, —` (dropped in Mac/H) | `0.0, 0.0, 0.0` | `8 / 36 / 33` | Negative control (exact 4F `K0`) |
| `L1_OrigCounts_FineInter_w008_006` | Original `(40,5)/(36,7)/(33,8)` | `36.0, 0.08 nS` | `36.0, 0.06 nS, 1.0` | `8 / 36 / 33` | Factor 2a (fine `w_inter = 0.06`) |
| `L2_OrigCounts_FineInter_w008_008` | Original `(40,5)/(36,7)/(33,8)` | `36.0, 0.08 nS` | `36.0, 0.08 nS, 1.0` | `8 / 36 / 33` | Factor 2b (fine `w_inter = 0.08`) |
| `L3_GCDCounts_LocalOnly_k12_w012` | `gcd`-aligned `(40,5)/(36,6)/(32,8)` | `12.0, 0.12 nS` | `0.0, 0.0, 0.0` | `8 / 6 / 4` | Factor 1a (light local `E→PV` only) |
| `L4_GCDCounts_Both_k12_w012_006` | `gcd`-aligned `(40,5)/(36,6)/(32,8)` | `12.0, 0.12 nS` | `12.0, 0.06 nS, 1.0` | `8 / 6 / 4` | Factor 1b (light local + inter) |
| `L5_GCDCounts_Both_k16_w012_010` | `gcd`-aligned `(40,5)/(36,6)/(32,8)` | `16.0, 0.12 nS` | `16.0, 0.10 nS, 1.0` | `8 / 6 / 4` | Factor 1c (medium local + strong inter) |

Note on `compile_genome` integer quantization (`round(k_target / grp / unit)` for `grp = 1`):
- `mouse` (`u = 8`): `k = 12` → `round(1.5) = 2` (Python banker's rounding) → `qi = 16`; `k = 16` → `qi = 16`. Exact `enumerate_edges` output is verified in pre-execution unit tests (`tests/test_contest4g.py`).
- `macaque` (`u = 6`): `k = 12` → `qi = 12`; `k = 16` → `round(2.67) = 3` → `qi = 18`.
- `human` (`u = 4`): `k = 12` → `qi = 12`; `k = 16` → `qi = 16`.
- All `L3..L5` preserve total module size `n_mod = 50` across all 3 species (`40+5+3+2=50`, `36+6+4+4=50`, `32+8+4+6=50`). Note the coupled circuit shifts induced by `gcd` alignment (so Factor 1 is **not** a pure `E→PV` manipulation, and `L3..L5` also raise `w_epv_local` from `0.08` to `0.12 nS`, keeping net `k·w` lower at `1.44–1.92` vs. `2.56–2.88` in `K1`/`K4`):
  - Composition shifts: `macaque` `PV: 7→6, VIP: 3→4`; `human` `E: 33→32, VIP: 5→6` (`PV = 8` unchanged).
  - `PV→E` (`k0 = 6.0, w = 1.30 nS`): `macaque` `qi: 7→6` (`-14.3%`); `human` `qi: 8→6` (`-25.0%`).
  - `SOM→E` (`k0 = 2.0, w = 0.50 nS`): `macaque` `qi = 2` (unchanged); `human` `qi: 0→2` (un-dropped / turned ON).
  - `VIP→SOM` (`k0 = 2.0, w = 0.40 nS`): `macaque` `qi: 3→2` (`-33.3%`); `human` `qi: 0→3` (un-dropped / turned ON).
  - `E→SOM` (`k0 = 4.0`): remains **dropped** (`qi = 0`) in all 3 species under both original and `gcd`-aligned counts (`mouse u=40`, `macaque u=9`, `human u=33 → u=8`).
  - Every candidate's receipt logs `in_degrees_dropped`, `epv_rules_kept`, and compiled `qi` counts across **all** cell-type pairs per species for accurate attribution.

## 3. Seed Firewall, Protocol & Power Upgrade

- **Fresh disjoint seed namespace:** `[11500..11999]` (enforced fail-closed by `validate_contest4g_seeds`; zero overlap with 3E `[11000..11099]`, 4C `[10700..10799]`, 4D `[11200..11299]`, 4E `[11300..11399]`, 4F `[11400..11499]`, or any locked/retired seed).
- **Public screening seeds (`n = 4`):** `CONTEST4G_PUBLIC_SEEDS = [11501, 11502, 11503, 11504]` (doubled from 4F's `n = 2` to reduce `FF_ratio` sampling variance).
- **Hidden confirmation seeds (`n = 7`):** Deterministically derived via SHA-256 of the frozen public ledger in `[11510..11599]`.
- **Stationary protocol:** `sim_ms = 1000.0`, `warmup_ms = 300.0`, `bin_ms = 50.0` (14 stationary bins × 4 seeds = 56 bins per species per depth).
- **Gate 7 evoked protocol:** `macaque`, `d = 3`, `region_levels = 2`, `warmup_ms = 300.0`, `stim_ms = 300.0`, `+150 pA` on Region-0 `E` cells, matched spontaneous vs. evoked seeds.

## 4. Frozen Gates & Unconditional Stop Rule

- **Exact 7 unrelaxed noncompensatory gates (`CONTEST4G_FROZEN_GATES == CONTEST4D_FROZEN_GATES`):** Never relax, average away, or compensate across gates.
  - Gates 1–6: Exact `FROZEN_GATES` from `jomission.integrated.fractal_contest4` (all 3 species, `d=3` and `d=4`, rate bounds, `FF_d4 / FF_d3 <= 1.40`, compression `< 0.05 B/syn`, zero overflows, finite).
  - Gate 7: `R0 dE >= +3.0 Hz`, downstream `R1..R3` mean `dE >= +0.25 Hz`, `zero_overflows == True`, `all_finite == True`.
- **Promotion rule:** Promote a candidate to the hidden confirmation round **only** if it clears `7/7` on the public round (`n = 4`).
- **Stop rule:** If `0/6` candidates clear `7/7` on the public round, terminate immediately with **`winner = None` (`n_hidden_finalists = 0`)** as a full scientific result. Do **not** retune parameters or add a `4G-bis` on `[11500..11999]`.
- **Invariants logged per candidate & species:** `exact_within_region_invariance` (`d=3→d=4`), `in_degrees_dropped`, `epv_rules_kept`, `compact_genome_bytes`, and `enumerate_edges` `R0→R0..R3` counts.
