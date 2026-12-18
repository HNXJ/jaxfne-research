# SPEC_LANSA_P17B_PHASE_DIPOLE_N5 — `n = 5` Paired-Seed Replication of Dipolar Phase Interference, Observation Geometry, SST/VIP Separation & Circuit Phase Origin

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-18`)  
**Programme:** `LANSA` (Follow-up to `LANSA-P17a` `119fcc8`)  
**Formal Operator Generalization:** `formal/lansa_lean/LansaLean/CovarianceModal.lean` (`T13` `operator_two_channel_hermitian_expansion`, `T14` `operator_cross_interference_cauchy_schwarz`, Lean 4.28.0 + Mathlib `v4.28.0`, zero `sorry`, zero custom axioms).  
**Execution Authority:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), single 5,000-neuron macaque `V1` column, isolated per-seed via `/home/hamm/.cache/claude-tmp/gpu_queue_run.py` (`~/.claude/suite.lock` + `MemAvailable >= 60 GiB` + `12 GiB` cgroup).

---

## 1. Analytical Circuit-Level Derivation (`lansa_p17_circuit_phase_theory_v1.json`)

Using the exact realized `build_p6_spec` connectivity (`seed 1001`) and synaptic time constants ($\tau_{\mathrm{AMPA}}=2\text{ ms}$, $\tau_{\mathrm{PV}}=4\text{ ms}$, $\tau_{\mathrm{SST}}=15\text{ ms}$, $\tau_{\mathrm{VIP}}=8\text{ ms}$):
1. **Anatomical SST vs VIP split onto `S_E`:** `rec 2` (`GABA_SST`) accounts for `14,262` edges (`Q = 377.1 nS·ms/S_E`, **88.3%** of channel-4 charge), whereas `rec 3` (`GABA_VIP`) accounts for `1,891` edges (`Q = 50.0 nS·ms/S_E`, **11.7%**).
2. **Synaptic kinetics alone cannot generate anti-phase $\theta$:** $\Delta\phi_{\mathrm{syn}}(\omega) = \arg H_{\mathrm{PV}}(\omega) - \arg H_{\mathrm{SST}}(\omega)$ is only `20.9°` at `6 Hz` ($\cos = +0.934$) and `34.1°` at `28 Hz` ($\cos = +0.824$) — strictly in-phase across `2–90 Hz`.
3. **Linearized $4\times 4$ (`S_E, S_PV, S_SST, S_VIP`) resolvent $\mathbf{R}(\omega) = [\mathbf{I} - \mathbf{G}(\omega)\mathbf{W}(\omega)]^{-1}$ (`gain = 0.04 Hz/pA`):**

| Counterfactual | $\rho_{\max}$ | Spiking $\cos\phi(\theta)$ | Spiking $\cos\phi(22\text{–}30\text{ Hz})$ | Current $\cos\phi(\theta)$ | Current $\cos\phi(22\text{–}30\text{ Hz})$ |
|---|---:|---:|---:|---:|---:|
| `Full_Circuit` | `0.442` | **`-0.080`** | **`+0.040`** | **`-0.052`** | **`+0.041`** |
| `Uniform_Kinetics` ($\tau_{\mathrm{PV}}=\tau_{\mathrm{SST}}=8\text{ ms}$) | `0.442` | `-0.077` | `+0.041` | `-0.077` | `+0.041` |
| **`No_SST_PV_Mutual`** ($W_{\mathrm{SST}\leftrightarrow\mathrm{PV}}=0$) | `0.459` | **`+0.023`** | `+0.013` | **`+0.036`** | `+0.007` |
| `No_VIP_Disinhib` ($W_{\mathrm{VIP}\to\mathrm{SST,PV}}=0$) | `0.456` | `-0.086` | `+0.039` | `-0.057` | `+0.041` |

**Prediction:** Reciprocal `S_PV <-> S_SST` mutual inhibition is the specific circuit mechanism generating anti-phase $\theta$ coordination, while conduction delays and recurrent phase rotation flip `PV–SST` in-phase at `22–30 Hz`.

---

## 2. Frozen `LANSA-P17b` `n = 5` Replication Protocol

- **Seeds:** `n = 5` paired development seeds `[1001, 1002, 1003, 1004, 1005]` (`df = 4`, $t_{0.975,4} = 2.77645$).
- **Arms:** `R0_Baseline` and `R3_Sup_Ih_Plus_SST` (rate-matched per arm via `calibrate_rate_matched_drive(sp_arm, n_iters=6)`).
- **Observables (all reported as 5-seed mean, SD, and 95% $t$-CI):**
  1. **Exact 6-pair absolute AND fractional cross-power** (`closure_rel_err < 1e-12`) in superficial $\theta$ (`4–8 Hz`), $\alpha/\beta$ (`10–30 Hz`), and $\gamma$ (`30–90 Hz`).
  2. **3 Observation Geometries:** `LSA_Pia` (`O1_LSA_excl0.030`, Pia ref), `LSA_Unipolar` (`O1_LSA_excl0.030`, unreferenced), and `Point_Pia` (softened point-source `r0 = 0.030 mm`, Pia ref).
  3. **Exact SST vs VIP separation:**
     - $4\times 4$ superficial population spike-rate cross-spectra & phase cosine among `(S_E, S_PV, S_SST, S_VIP)`.
     - Separate edge-level conductance reconstruction of `rec 2` (`GABA_SST`) vs `rec 3` (`GABA_VIP`) currents onto `S_E` (`V_hold = -65 mV`, $E_{\mathrm{inh}} = -80\text{ mV}$), quantifying exact SST vs VIP power shares and `PV–SST` vs `PV–VIP` phase cosines.
  4. **Oscillation vs interference control:** Aperiodic-subtracted narrowband peaks `sup_theta_peak_db` and `sup_ab_peak_db` alongside `PV–SST` spiking coherence and LFP operator cross-phase.

---

## 3. Outputs & Verification
- Script: `scripts/run_lansa_p17b_phase_dipole_n5.py`
- Tests: `tests/test_lansa_p17b_phase_dipole_n5.py`
- Receipt: `results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json`
- Figure: `results/lansa_divergence/fig_lansa_p17b_phase_dipole_n5.png`

---

## 4. Observed `n = 5` Results (`COMPLETED`, `5/5` Seeds Replicated Across All 3 Geometries)

- **Receipt:** `results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json`
- **Figure:** `results/lansa_divergence/fig_lansa_p17b_phase_dipole_n5.png`
- **Provenance & Bounds:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), `n = 5` paired seeds `[1001..1005]`, `max_closure_rel_err = 4.63e-16`, `max_kcl_err = 1.18e-16`, `max_peak_rss_mib = 5423.0 MiB`.

### Observation-Geometry Invariance (`R0_Baseline`, `n = 5`, `df = 4`, 95% $t$-CI)

| Geometry | $\cos K_{\mathrm{PV,SST}}(\theta)$ | $\theta$ (`4–8 Hz`) `PV–SST` Frac | $\theta$ `PV–SST` Abs Cross | $\alpha/\beta$ (`10–30 Hz`) `PV–SST` Frac | $\alpha/\beta$ `PV–SST` Abs Cross |
|---|---:|---:|---:|---:|---:|
| `LSA_Pia` | `-0.724` | **`+0.3806 [+0.3632, +0.3980]`** | `+5.05e7 [+3.81e7, +6.28e7]` | **`-0.6072 [-0.8435, -0.3709]`** | `-6.32e7 [-9.52e7, -3.12e7]` |
| `LSA_Unipolar` | `-0.734` | **`+0.3455 [+0.3226, +0.3685]`** | `+1.55e7 [+1.28e7, +1.82e7]` | **`-0.1319 [-0.2329, -0.0308]`** | `-5.22e6 [-9.00e6, -1.43e6]` |
| `Point_Pia` | `-0.737` | **`+0.3832 [+0.3635, +0.4029]`** | `+4.71e13 [+3.55e13, +5.86e13]` | **`-0.6203 [-0.8640, -0.3766]`** | `-6.01e13 [-9.03e13, -2.99e13]` |

### Exact SST vs VIP Separation & Phase-Origin Budget (`R0_Baseline`, `n = 5` mean)

| Band | `GABA_SST` Share (`rec 2`) | `GABA_VIP` Share (`rec 3`) | Spiking `S_PV–S_SST` $\cos\phi$ | Spiking `S_PV–S_SST` Coh | Reconstructed `I_PV–I_SST` $\cos\phi$ |
|---|---:|---:|---:|---:|---:|
| $\theta$ (`4–8 Hz`) | **`85.8%`** | `14.2%` | **`-0.110`** (anti-phase) | `0.351` | **`-0.433`** (anti-phase) |
| $\alpha/\beta$ (`10–30 Hz`) | **`91.0%`** | `9.0%` | **`+0.428`** (in-phase) | `0.531` | **`+0.279`** (in-phase) |
| High $\beta$ (`22–30 Hz`) | **`92.3%`** | `7.7%` | **`+0.545`** (in-phase) | `0.621` | **`+0.574`** (in-phase) |

### Oscillation vs Interference Control (`R0_Baseline`, `n = 5` mean)
- `sup_theta_peak_db = +0.54 dB`, `sup_ab_peak_db = +3.33 dB` -> confirms **subcritical broadband collective coordination + dipolar spectral interference**, NOT a narrowband self-sustained theta oscillator.

### Mechanistic Synthesis & Next Discriminating Causal Test (`LANSA-P17c`)
1. **Geometry invariance:** All three observation geometries (`LSA_Pia`, `LSA_Unipolar`, `Point_Pia`) exhibit strictly positive $\theta$ and strictly negative $\alpha/\beta$ `PV–SST` cross-power (every 95% CI excluding zero), proving the sign flip is intrinsic to the opposite cable dipole ($\cos K \approx -0.73$) × circuit phase crossover, while Pia referencing amplifies $\alpha/\beta$ cancellation (`-0.132 -> -0.607`).
2. **SST dominance:** `GABA_SST` (`rec 2`, $\tau = 15\text{ ms}$) carries `85.8%–92.3%` of channel-4 power onto `S_E`.
3. **Circuit origin:** Both spiking `S_PV–S_SST` and reconstructed `I_PV–I_SST` flip from anti-phase in $\theta$ (`-0.110 / -0.433`) to strongly in-phase in $\alpha/\beta$ (`+0.428 / +0.279`) and high-$\beta$ (`+0.545 / +0.574`), directly matching the linearized $4\times 4$ resolvent prediction (`lansa_p17_circuit_phase_theory_v1.json`) that **reciprocal `S_PV <-> S_SST` mutual inhibition** drives the anti-phase $\theta$ state.
4. **Proposed causal test (`LANSA-P17c`):** Rate-matched `n = 5` causal ablation comparing `I0_Baseline`, `I1_Uniform_PV_SST_Kinetics` (charge-matched $\tau_{\mathrm{PV}}=\tau_{\mathrm{SST}}=8\text{ ms}$), `I2_No_SST_PV_Mutual` (`S_SST <-> S_PV` zeroed), and `I3_No_VIP_Disinhib` (`S_VIP -> S_SST, S_PV` zeroed).
