# NOTE — AdEx Biophysical Parameter Identifiability & Hybrid Optimization Limits

**Date:** 2026-12-20  
**Receipt:** `results/biophysics/adex_biophys_identifiability_v1.json`  
**Script:** `scripts/run_adex_biophys_identifiability.py`  
**JaxFNE provenance:** `c9d1c144e0b57539167d85e09bbaae2ac9e8a372` (`integrator="exp"`, `substep_events=True`, `return_crossing_dt=True`, `jaxfne.analysis.fisher_design`)  
**JaxFNE-Research baseline:** `044fd3db42e4f569d9c7b56506626c39c04568a4`  
**Precision:** `JAX_ENABLE_X64=1` on CPU; dev seeds `9201, 9202, 9203` (zero held seeds touched).

---

## 1. Scientific Setup & AD Verification

We quantify local identifiability and mechanistic distinguishability of the 6 core AdEx parameters $\theta = (g_L, C, a, b, \tau_w, \Delta_T)$ in log-coordinates $\eta = \log\theta$ at a canonical cortical excitatory operating point (`gL=10 nS`, `C=200 pF`, `a=2 nS`, `b=60 pA`, `tauw=150 ms`, `Delta_T=2.0 mV`; fixed `EL=-65 mV`, `VT=-50 mV`, `Vreset=-58 mV`, `Vpeak=0 mV`, `Tref=2.0 ms`; `dt=0.2 ms`, `T=200 ms`; additive observation noise $\sigma_V=0.5\text{ mV}$, $\sigma_t=0.2\text{ ms}$, $\sigma_r=0.5\text{ Hz}$).

Forward-mode / reverse-mode AD matches central finite differences ($\varepsilon = 10^{-6}$) across all 6 log-parameters:
- `P4` scalar objective gradient max relative error: **`8.838e-07`** (range `2.90e-09` to `8.84e-07`).
- `P3` interpolated spike-time Jacobian max relative error: **`4.082e-05`**.

---

## 2. Noise-Whitened Fisher Spectra (`I = J^T J`)

| Protocol | Observables ($m$) | Rank | Condition $\kappa(J)$ | Null Dim | Max CRLB Rel. Err. |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1_rate_only` (2 DC levels, mean ISI rate) | 2 | 2/6 | $\infty$ | 4 | unidentifiable |
| `P2_subthreshold_step` (sub-rheobase $V(t)$) | 200 | 5/6 | $\infty$ | 1 | unidentifiable ($b_{\mathrm{pA}}$) |
| `P3_suprathreshold_step` (interspike $V(t)$ + $t_k$) | 198 | 6/6 | `4,589.64` | 0 | `142.52%` ($a_{\mathrm{nS}}$) |
| `P4_multi_protocol` (`P2` + `P3` + ramp/chirp) | 597 | 6/6 | **`157.83`** | 0 | **`4.50%`** ($a_{\mathrm{nS}}$) |

- **`P2` exact null vector:** `[0.0, -6.00e-18, -5.22e-16, 1.0, -9.03e-16, 1.57e-16]` — pure `b_pA` (spike-triggered adaptation is completely invisible below threshold, smallest singular value `1.16e-19`).
- **Protocol gain (`P3 -> P4`):** `sv_min_gain = 31.56x`, condition number drops `29.1x` (`4589.64 -> 157.83`).
- **`P4` Cramér–Rao lower bounds (relative std %):** `gL_nS 0.48%`, `C_pF 0.46%`, `a_nS 4.50%`, `b_pA 0.58%`, `tauw_ms 1.68%`, `Delta_mV 1.64%`.

---

## 3. Multi-Seed Recovery & Competing-Mechanism Falsification (Dev Seeds `9201–9203`)

Held-out protocol: sinusoidal + step current (`270 + 60 sin(2πt/55) pA`, 3 true spikes), evaluated with **actual** threshold-crossing extraction (`np.flatnonzero(spk_tr)`) rather than ground-truth step indexing.

| Fitted Model | Init | Converged (L-BFGS-B) | Holdout $V$ RMSE (mV) | Holdout $t_{\mathrm{spk}}$ RMSE (ms) | Holdout Spike Count (pred vs 3 true) |
| --- | --- | --- | ---: | ---: | --- |
| `P2` (subthreshold only) | global `+35%/-25%` | `3/3` (`nit=44–82`, `loss=0.45–0.48`) | `6.174` | `14.946` | `5, 4, 5` (wrong) |
| `P4` (multi-protocol AdEx) | local `±8%` | `0/3` (`nit=4–9`, `loss=3.43–16.50`) | **`1.571`** | **`0.907`** | **`3, 3, 3` (exact)** |
| `EIF` ($a=0, b=0$ ablated) | local `±8%` | `0/3` (`nit=4–6`, `loss=41.47–52.17`) | `5.313` | `52.447` | `3, 3, 3` (grossly mistimed) |

### Key Findings & Methodological Limitations

1. **Exact null-space prediction confirmed:** `P2` converges cleanly on all 3 seeds yet leaves `b_pA` pinned at exactly `45.0 pA` (`25.00%` error, identical to its initial value), while weakly constrained `(a_nS, tauw_ms, Delta_mV)` drift to `94.7% / 148.5% / 61.8%` mean error.
2. **Adaptation falsification:** The adaptation-ablated 4-parameter EIF model yields **`57.8×` worse** held-out spike-timing RMSE (`52.447 ms` vs `0.907 ms`) and `3.38×` worse voltage RMSE (`5.313 mV` vs `1.571 mV`) than `P4`.
3. **Hybrid optimization boundary discovered:** Even from a `±8%` local start, fixed-step-index spike-time AD (`delta_ms[s_idx]`) stalls `L-BFGS-B` at `nit=4–9` (`converged=false`) whenever a trial step shifts a spike across a discrete `dt=0.2 ms` grid boundary, leaving `P4` mean parameter errors at `6.2%–10.4%` instead of the `0.46%–4.50%` Fisher CRLB floor. Reaching the CRLB in practice requires matched/sorted spike-time residuals, smooth event losses, or coarse-to-fine derivative-free continuation before local AD polish.
4. **Scope boundary:** Single-compartment deterministic dynamics with additive Gaussian observation noise; does not establish identifiability under unmeasured stochastic synaptic bombardment, multi-compartment morphology, or extracellular field observation alone.
