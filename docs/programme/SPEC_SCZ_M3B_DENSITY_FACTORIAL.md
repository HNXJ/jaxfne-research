# SPEC_SCZ_M3B_DENSITY_FACTORIAL — Complete 2×2 Density × Efficacy Factorial Separating Mean Conductance, Shot Variance, and Structural PV Cell Loss

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-17`)  
**Programme:** `SCZ` / `LANSA-SCZ` (Follow-up to `SCZ-M1–M4` `origin/dev @ da4c5c6`; unblocked by `media-2.xlsx`)  
**Execution Authority:** `jaxfne==0.5.17` (`/home/hamm/.venvs/jomission0517gpu`, `envbind` digest `c0a211045f9587e5f55e6c69542c14a976d650482286310f01ddde72547e508f`), 5,000-neuron LANSA column, finite LSA `O1_LSA_excl0.030`, `JAX_DEFAULT_MATMUL_PRECISION=highest`.  
**Memory Safety Contract:** Subprocess-per-seed isolation (`--seed <S>` checkpoints to `~/.cache/claude-tmp/jomission_scz_m3b/seed_<S>.json` and exits; abort if `MemAvailable < 25 GiB`; per-arm cache clear).  
**Scope & Firewall:** Zero gamma-band input power; zero fitting to empirical SCZ outcomes; never touch `manifests/sealed_artifacts.json`, `paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`, `seed 2026`, or `origin/main`.

---

## 1. Scientific Question & OCMA Analytical Derivation (`(+1,-1)` + `(+1,+1)` EMS)

`SCZ-M1–M4` (`origin/dev @ da4c5c6`) falsified the naive assumption that 50% structural PV cell loss (`M3_PV_Density_Loss`: $N/2, 2g$) is equivalent to 50% PV synaptic efficacy loss (`M1_PV_Output_Loss`: $N, g/2$), showing `C3 (M3 - M1): r_gm40 = +0.5000 [+0.3372, +0.6628]` ($d_z = +7.63$) and `comp_PV = +4.57e7 [+9.09e6, +8.24e7]`.

To complete the exact **2×2 biophysical factorial (`PV Density × Synaptic Efficacy`)**, we add the missing cell — **uncompensated 50% PV cell loss** (`M3u`: $N/2, 1g$, where mean total conductance $N g$ matches `M1` exactly while single-cell shot variance $N g^2$ is $2\times$ higher than `M1`):

| Arm | `S_PV` Density ($N$) | `S_PV -> {S_E, S_PV}` Efficacy ($g$) | Mean Conductance ($N g$) | Coherent Power Scaling ($(Ng)^2$) | Shot-Noise Self-Power ($N g^2$) |
|---|---:|---:|---:|---:|---:|
| `D1_G1_Healthy` (`M0`) | `1.0 N` | `1.0 g` | `1.00` | `1.00` | `1.00` |
| `D1_G05_EfficacyLoss` (`M1`) | `1.0 N` | `0.5 g` | `0.50` | `0.25` | `0.25` |
| `D05_G1_UncompLoss` (`M3u`) | `0.5 N` | `1.0 g` | `0.50` | `0.25` | **`0.50` (`2×` M1)** |
| `D05_G2_CompLoss` (`M3c`) | `0.5 N` | `2.0 g` | `1.00` | `1.00` | **`2.00` (`2×` M0)** |

**Falsifiable Predictions (at homeostatically matched firing rates on `StimDC` & `Spont`):**
1. **Mean-Conductance Dominance (`M3u ≈ M1` on `r_gm40` and `comp_PV`, both `<< M0` and `<< M3c`):** Because coherent cross-cell power accounts for `~94%` of superficial gamma LFP (`sup_f_cross_gamma ≈ 0.94`), halving mean conductance $N g$ — whether via cell loss (`M3u`) or synaptic efficacy loss (`M1`) — should collapse `comp_PV` (`~0.25–0.35×` of `M0`) and degrade `r_gm40` relative to `M0` and `M3c`.
2. **Shot-Variance & Spatial-Sampling Separation (`M3u` vs `M1`, and `M3c` vs `M0`):** At identical mean conductance $N g$, `0.5 N` arms (`M3u`, `M3c`) have `2×` per-synapse shot variance $N g^2$ and half the spatial cell density, predicting lower `S_epv_gamma_coh` and flatter aperiodic slope (`chi_12_140`) relative to their mean-conductance-matched `1.0 N` counterparts (`M1`, `M0`).

---

## 2. Frozen Experimental Protocol & Decision Rules

- **Seeds:** `n = 5` paired development seeds `[1001, 1002, 1003, 1004, 1005]` (`df = 4`, $t_{0.975,4} = 2.77645$).
- **Exact Parity Check:** `D1_G1_Healthy`, `D1_G05_EfficacyLoss`, and `D05_G2_CompLoss` on seeds `[1001, 1002, 1003]` must match `results/lansa_scz/scz_m1_m4_discrimination_v1.json` `M0`, `M1`, `M3` (`max_abs_err < 1e-4`).
- **Pre-Specified Paired Contrasts (`StimDC`, `n = 5, df = 4`, 95% $t$-CI, Cohen's $d_z$):**
  - `C1_MeanCond_Effect`: `0.5*((M0 + M3c) - (M1 + M3u))` — main effect of mean inhibitory conductance $N g$ (`1.0` vs `0.5`).
  - `C2_Density_At_MatchedCond`: `0.5*((M3c - M0) + (M3u - M1))` — pure structural density / shot-variance effect at matched $N g$.
  - `C3_Uncomp_vs_Healthy` (`M3u - M0`): Direct pathology impact of uncompensated 50% PV cell loss.
  - `C4_Comp_Rescue` (`M3c - M3u`): Direct causal rescue achieved by `2×` homeostatic synaptic upscaling in remaining PV cells.
  - `C5_Uncomp_vs_Efficacy` (`M3u - M1`): Direct test of uncompensated cell loss vs. synaptic efficacy loss at matched `0.5 Ng`.
- **Frozen Verdict Rule:**
  - `MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`: `C1` (`r_gm40` and `comp_PV` CIs strictly > 0) AND `C4` (`r_gm40` CI > 0) AND `C2` (`S_epv_gamma_coh` or `chi_12_140` CI excludes 0).
  - `MEAN_CONDUCTANCE_ONLY`: `C1` and `C4` (`r_gm40` CIs > 0), while `C2` spans 0 on all coherence/slope observables.
  - `DENSITY_LOSS_IRREVERSIBLE`: `C3` (`r_gm40` CI < 0) AND `C4` (`r_gm40` CI spans 0 or < 0).
  - `NULL_OR_INCONCLUSIVE`: Otherwise.

---

## 3. Outputs & Verification
- Script: `scripts/run_scz_m3b_density_factorial.py`
- Tests: `tests/test_scz_m3b_density_factorial.py`
- Receipt: `results/lansa_scz/scz_m3b_density_factorial_v1.json`
- Figure: `results/lansa_scz/fig_scz_m3b_density_factorial.png`

---

## 4. Observed `n = 5` Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_scz/scz_m3b_density_factorial_v1.json` after GPU execution and independent referee audit.)*
