# Integrated Multiscale Cortical City & Autonomous Contests

- **Series:** `S8`
- **Canonical version:** ONE version only (`works/integrated/paper/`)
- **Status:** ACTIVE (Rounds 1–5 sealed, no standalone manuscript yet)
- **Latest Score:** **97/100** (`df781b9d` `ACCEPT`, `0.5.19` 10-seed CPU qual); **89/100** Contest 4F (`1a4303be` `ACCEPT`, `gcd`-aligned `E→PV` factorial, `winner=None`); **97/100** Contest 4G (`f3184502` `ACCEPT`, `gcd` counts vs fine `w_inter` at `n=4`, `winner=None`; no standalone manuscript yet)
- **Latest Milestones:**
  - `receptors_v3.py`: **14 receptor constructors** (exact zero-dose `== 0.0`, bell-shaped `NE v3`, decoupled non-double-suppressing `CB1 v3`, `Benzodiazepine`, `mGluR2/3`, `M1`).
  - `dendritic_pharmacology_v4.py`: **`10/10` checks PASS** (conductance-based shunting `GABA_A`, physiological `E_base=16.91` / `PV_base=16.25 Hz`, non-collinear 9-contact full-CSD `std(M)=0.226–0.332`, `Propofol` dipole `-15.8%`).
  - **Contest 3B:** `winner = P5_Compact_HighEE` (`110 B`, `8/8` hidden). **Contest 3E/3F:** `E4`/`E5` `10/10` on 2-seed public, `F2`/`F3` `10/10` on 4-seed public (`F2` `8/10` hidden, `ket_rate_gap = +1.82 Hz`; honest `winner = None`).
  - **Contest 4C:** official `6/6` hidden-seed **`winner = G4_Compact_HighPV_LowEE`** (`1609 B`, 98 stationary bins/depth, `0.0178–0.0221 B/syn`). **Contest 4E:** Gate 7 (`evoked_multiregion_propagation`) **passed for the first time** (`J4 +0.262 Hz`, `J5 +0.309 Hz`; `rho_ee_inter=1.0`, `46–60×` `R0→R2/R3` weight boost; honest `winner = None` on Gate 5 tradeoff). **Contest 4F (`gcd`-aligned `k=36` local × inter-region `E→PV`):** exposed that historic Contests 4C–4E compiled `0` `E→PV`/`E→SOM` synapses in macaque (`unit=36`) and human (`unit=33`); restoring real `E→PV` yields `K1` local `6/7` (`+0.355 Hz`, `1.816` vs `K0` `+0.262 Hz`, `1.933` at `1645 B`), `K4` both `6/7` (`+0.494 Hz`, macaque `FF_ratio=0.88`), `K3` inter `5/7` (`max_ff_ratio=1.671`, `+0.247 Hz`), `K5` raw `d=4` `FF_stat` halved (`2.37/2.56/2.66`); honest `winner = None`. **Contest 4G (`gcd`-aligned counts vs fine `w_inter`, `n=4` public seeds `[11501..11504]`):** `L0` baseline `max_ff_ratio` jumped `1.933 → 4.656` at `n=4` (large `d=4` SDs); Factor 2 (`L1`/`L2`) cut `max_ff_ratio` by `1.84×`/`2.15×` (`2.529`/`2.168`, `L2` **human `1.160`**) at slight Gate 7 shortfall (`+0.231 Hz`); Factor 1 (`L4`/`L5`) kept Gate 7 (`+0.340 Hz`, `6/7` gates) with `max_ff_ratio` `3.530`/`3.088`; honest `winner = None` (`n_hidden_finalists = 0`, spec review `a2b3fa89` `ACCEPT`).
- **Engine Authority:** `jaxfne==0.5.19` (`results/jaxfne_0519_release_audit_v2.json`: `overall_pass=True`, `exposed=0`, `total_spikes=26`; 10-seed CPU reproducibility verified on `dendritic_pharmacology_v4` in [`data/integrated_0519_10seed_reproducibility.json`](data/integrated_0519_10seed_reproducibility.json): disjoint seeds `[1001..1010]`, `10/10` checks PASS, `E_base = 16.56 Hz`, `PV_base = 15.30 Hz`, `5-HT2A` `dipole_ratio = 5.5156` (`10/10 > 1`), `5-HT1A` `dipole_ratio = 0.9776` (`4/10 < 1`, CI spans `1.0`), `Propofol` `dipole_ratio = 0.9004` (`9/10 < 1`), Kirchhoff `0.0 nA`, radial MEG null `0.0`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Holds / Blockers:** Manuscript scoping pending; Contest 4F/4G `winner = None` establishes an intrinsic `FF_d4 / FF_d3 <= 1.40` vs. downstream propagation trade-off within `C4E J5`.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_jaxfne_integrated_city.py tests/test_integrated_city_v2_and_contest.py tests/test_integrated_inverse_meg_spiking.py tests/test_contests_2b_3_and_fractal_brain.py tests/test_receptors_v2_contest3b_and_fractal_c4.py tests/test_contest3c_contest4b_and_dendritic_pharm_v2.py tests/test_contest3d_contest4c_and_dendritic_pharm_v3.py tests/test_contest3e_contest4d_and_dendritic_pharm_v4.py tests/test_contest3f_contest4e.py tests/test_harness_guards.py
```
