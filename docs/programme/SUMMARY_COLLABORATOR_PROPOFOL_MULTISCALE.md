# Collaborator Progress Summary — Multiscale Propofol Modeling (`SCI-PROPOFOL-MULTISCALE`)

**For:** Jason Sherfey & André Bastos
**From:** HN (`HNXJ/jaxfne-research`)
**Scope:** Progress update on the literature-constrained multiscale propofol pipeline (`PK -> PD -> Soplata 2017 TC–RE -> 4-Region Macaque Cortical NMM`). No unpublished primary data have been accessed, and all dosing simulations are strictly exploratory macaque-model predictions (no clinical recommendations).

## What We Found & Fixed
1. **Two Prototype Bugs Caught & Repaired:**
   - The legacy exploratory PK matrix omitted volume-ratio factors ($V_i/V_j$) in concentration coordinates, violating drug mass conservation. The reconciled `jomission/propofol_multiscale.py` builder satisfies exact mass conservation (`< 1e-14`) across both `exp` and `rk4` integrators.
   - The prototype TC–RE equations diverged from canonical `soplata2017_api.py` on `o1_h` (`k3_p`) and RE T-current voltage shifts; both are now reconciled to `L1_clean`.
2. **Liang (2015) Permutation-Entropy Discrepancy Dissected Honestly:**
   - Under the literal adiabatic 1st-order white-noise SDE (`S1 Eqs. 11–22`), permutation entropy remains flat across awake/LOC/recovery (`0.967 / 0.971 / 0.967` in Stage 1 constant-lambda epochs; `~0.93` in legacy 9-subject sliding window). We tested bandpass filtering, embedding `(m, tau)` / sampling / `dt`, noise amplitude, and restoring **non-adiabatic 2nd-order alpha-function synaptic PSP dynamics** — see `results/propofol/propofol_stage1_component_qual_v1.json` and `fig1_component_qual_and_pe_dissection.png`.
3. **Staged Calibration (`NHP1`) & Strict Held-Out Evaluation (`NHP2`):**
   - Calibrated on `NHP1` literature targets (`awake ~7 Hz`, `LOC ~1 Hz`, `VAR(1)` slowing `~2.0x`), profiled parameter identifiability, and evaluated **without refitting** on `NHP2` (`fig2_calibration_and_nhp2_heldout.png`).
4. **7-Mechanism Discrimination & 6 IV Protocol Predictions:**
   - Dissected necessity/sufficiency across thalamic $\mathrm{GABA_A}$, $I_H$, cortical $\mathrm{GABA_A}$, tonic drive, dynamic TC feedback vs matched-DC, regional heterogeneity, and PK delays (`fig3_mechanistic_discrimination_7mech.png`).
   - Simulated 6 IV administration protocols with propagated PK/PD uncertainty (`fig4_dosing_predictions_uncertainty.png`), highlighting matched-total-dose fast-vs-slow lag as a clean experimental differentiator.

## Next Step Requiring Collaborator Input
Please see **`docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`** for the prioritized 7-item primary-data request (infusion logs, LOC/ROC timestamps, animal metadata, multi-area LFP/MUA, laminar geometry, and plasma assays if available).
