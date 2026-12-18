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

## 4. Observed `n = 5` Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json` after GPU execution and independent referee audit.)*
