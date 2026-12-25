# Synthesis: Contest 4 — Decorrelated Multi-Region Fractal JDNA Brains (v1)

**Date:** 2026-12-24  
**Author:** HN (Lane B execution inside isolated worktree `wt_lane_b`, base `45536ecc`)  
**Engine:** `jaxfne==0.5.19` (`jaxfne.experimental_hpc.fractal_jdna`, `ADEX_CELL_TYPE_DEFAULTS` keys `E`, `PV`, `SOM`, `VIP`)  
**Receipt:** `results/integrated_city/jdna_contest4_fractal_brains_v1.json` (`empirical_omission_data_accessed: false`)  
**Ledger:** `results/integrated_city/contest4_fractal_ledger.jsonl`  
**Seed firewall:** `CONTEST4_PUBLIC_SEEDS = [10301, 10302]` (all seeds `< 10000` raise `RuntimeError`). SHA-256 derived hidden seeds from frozen public ledger: `[10370, 10357, 10336, 10396, 10328, 10390, 10385]`.

## Verdict

**HONEST NEGATIVE (`winner = None`).** All 6 frozen noncompensatory gates were evaluated without relaxation under the pre-registered `sim_ms=350.0, warmup_ms=50.0` (`50 ms` bins) protocol.

- `F0_v1_Baseline_NegCtrl`: **4/6** gates passed (failed Gate 5 FF scaling and Gate 6 8-region compression).
- `F1..F5`: **5/6** gates passed (passed within-region invariance, zero overflows/finite, physiological rates, depth-invariant E rate, and 8-region `d=5` compression `< 0.05 B/syn`; all failed Gate 5 `decorrelated_fano_scaling` with `FF_ratio = 1.90..2.28` and `FF_d4 = 48.7..131.0`).
- No finalist qualified for hidden-seed execution, so hidden seeds were derived and frozen with `hidden_results = []` and `winner = None`.

## Frozen Public Results (`[10301, 10302]`, `sim_ms=350`, `warmup_ms=50`)

| Candidate | Bytes | Gates | Mouse `E` (d3→d4 Hz) | Mouse `FF` (d3→d4, ratio) | Macaque `FF` (d3→d4, ratio) | Human `FF` (d3→d4, ratio) | 8-reg `d=5` B/syn (mou/mac/hum) |
|---|---:|---:|---|---|---|---|---|
| `F0_v1_Baseline_NegCtrl` | 1533 | 4/6 | 11.5→11.5 | 65.6→129.2 (×1.97) | 40.6→84.3 (×2.08) | 36.0→73.8 (×2.05) | 0.2395 / 0.3327 / 0.4839 |
| `F1_HighPoisson_LowDC_Het` | 1648 | 5/6 | 5.6→5.6 | 43.2→96.4 (×2.23) | 36.0→82.1 (×2.28) | 49.4→99.5 (×2.02) | **0.0255 / 0.0276 / 0.0365** |
| `F2_Balanced_AI_FastPV` | 1643 | 5/6 | 5.0→4.9 | 36.1→72.1 (×2.00) | 31.3→62.1 (×1.98) | 29.2→55.6 (×1.90) | **0.0254 / 0.0275 / 0.0364** |
| `F3_StrongDecorrel_PV_Jitter28` | 1651 | 5/6 | 5.2→5.1 | 34.0→67.9 (×2.00) | 29.5→62.6 (×2.13) | 23.5→48.7 (×2.07) | **0.0255 / 0.0276 / 0.0366** |
| `F4_UltraAI_SparseWeakEE` | 1648 | 5/6 | 9.0→9.0 | 56.7→113.8 (×2.01) | 49.7→101.1 (×2.04) | 47.9→97.4 (×2.03) | **0.0255 / 0.0276 / 0.0365** |
| `F5_Balanced_Dense_LocalPV_SOM` | 1650 | 5/6 | 7.5→7.6 | 66.5→131.0 (×1.97) | 60.8→120.8 (×1.99) | 54.2→107.6 (×1.98) | **0.0194 / 0.0214 / 0.0238** |

## Root-Cause Diagnosis: Why `FF(d4)/FF(d3) ≈ 2.0` Persists Under 50 ms Warmup

In `FractalSim.init()`, the AdEx adaptation current starts at `w = 0` for all neurons (`fractal_jdna.py`). Because excitatory AdEx adaptation decays over ~150–300 ms, a `50 ms` warmup captures the **monotonic relaxation ramp** from unadapted (`w=0`) to adapted (`w=w_ss`) firing rates:

- `F1` mouse `d=3` mean 50 ms bins (`0..350 ms`): `[317.5, 214.0, 121.0, 78.0, 51.0, 42.5, 34.5]`
- `F2` mouse `d=3` mean 50 ms bins (`0..350 ms`): `[293.5, 154.5, 155.5, 45.0, 43.5, 34.5, 45.5]`
- `F4` mouse `d=3` mean 50 ms bins (`0..350 ms`): `[326.0, 314.5, 211.0, 109.0, 73.5, 86.0, 69.5]`

For any non-stationary rate ramp of amplitude proportional to `N`, `Var(ramp)` scales as `N²` while `Mean(ramp)` scales as `N`, so raw `FF(50..350 ms) = Var/Mean` **must scale linearly as `O(N)` (~2× from `d=3` to `d=4`)** even when neurons are decorrelated.

Diagnostic-only stationary-tail (`200..350 ms`, last 3 bins) Fano factors confirm this mechanism:

| Candidate | Mouse `d=3` late FF | Mouse `d=4` late FF | Ratio |
|---|---:|---:|---:|
| `F0_v1_Baseline_NegCtrl` | 2.92 | 3.52 | 1.21 |
| `F1_HighPoisson_LowDC_Het` | 1.20 | 0.79 | 0.66 |
| `F2_Balanced_AI_FastPV` | 0.70 | 0.45 | 0.64 |
| `F3_StrongDecorrel_PV_Jitter28` | 0.75 | 1.07 | 1.43 |
| `F4_UltraAI_SparseWeakEE` | 1.73 | 0.54 | 0.31 |
| `F5_Balanced_Dense_LocalPV_SOM` | 4.01 | 4.46 | 1.11 |

## Recommendation for Contest 4b

Do not relax Gate 5. Run Contest 4b with a longer adaptation warmup (`warmup_ms >= 250–350 ms`, `sim_ms >= 650–800 ms`) or steady-state `w` initialization so `FF(N)` measures stationary fluctuations rather than the `w=0` relaxation ramp.
