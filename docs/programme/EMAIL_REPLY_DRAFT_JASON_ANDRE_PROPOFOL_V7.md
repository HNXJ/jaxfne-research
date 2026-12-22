# DRAFT EMAIL REPLY — DO NOT SEND EXTERNALLY

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**  
**To:** Jason Sherfey, André Bastos (CC: Earl Miller Lab)  
**From:** HN (`HNXJ/jaxfne-research`)  
**Subject:** Multiscale propofol qualification (v7): leakage-free stats, slow-wave mechanisms, and 4 residual data items

---

Hi Jason and André,

Quick update on the multiscale propofol modeling pipeline in `jaxfne-research` (non-clinical macaque modeling only, built on the public Bastos et al. 2021 *eLife* dataset — 21 SUA + 21 coherence sessions, `sessionInfo` stepped schedules). We just completed a sealed v7 qualification pass (`propofol_v7_automata_qual_v1.json` + exact numerical checks) and updated the manuscript (`paper/jomission_propofol_multiscale/main.pdf`, Figure 16).

### Key verified results
1. **Engine & numerical exactness:** Updated to `jaxfne==0.5.17` with an exact augmented matrix-exponential PK integrator (`(K+3)×(K+3)` mass balance `1.41e-14` at `dt=1 s`, `1.56e-15` at `dt=30 s`, `expm` vs `rk4` `2.42e-10` at `dt=1 s`), `GH-15` vs `GH-31` convergence (`3.30e-5 Hz`), paired-Brownian `M3` SDE convergence (mean `6.09e-5`, max `1.2e-3`), and exact zero-drive null (`0.00e+00`).
2. **Leakage-free observation model & nonstationarity:** Splitting train (`n=15`) and held-out (`n=6`) *before* estimating dispersion gives train-only `F_raw=3.363`, `F_detrend=2.469`, and local first-difference `F_local=2.068` (`96%` of train and `93%` of held-out LOC unit-epochs show `|Spearman rho| > 0.30`). Pairing Fano variance with matched Negative-Binomial silence (`fano_local_train__nb`) reaches the lowest held-out loss (`3.144`, boot 95% CI `[1.638, 4.545]`), beating the mismatched `fano_raw_train__exp` (`3.579`, `p_sf=0.03125`, `6/6` sessions) and directionally improving over `det__sigmoid` (`3.741`, `Δ=-0.597`, boot CI `[-1.097, -0.148]`, `t`-CI `[-1.248, +0.055]`, `p_sf=0.0625`).
3. **3-mechanism slow-wave ladder (`n=24` unseen seeds, `2 Hz` smoothed):** Closed-loop TC–RE feedback without any exogenous resonant oscillator (`M3_tc_feedback_loop`: RMSE `0.0477`, `r_sw=+0.734`) slightly edges exogenous resonant input (`M1c_res_input`: `0.0499`, `p_sf=0.03125`). Shared broadband OU + cortical slow adaptation (`M2`: `0.0299`, `ΔSW=+0.0930`, `r_sw=+0.746`) achieves the lowest RMSE.
4. **Dosing identifiability & `P7` OED (`B=30` bootstrap):** All 7 macaque protocols sit inside the training peak-`C_e` envelope (`p95=7.54 µg/mL`). Constant infusion `P3` (`logdet F=17.30`) and loading/maintenance `P5` (`17.01`) slightly edge our bolus-pause-ramp `P7` (`16.84`, `cond=2.6e3`), while single bolus `P1` is uninformative (`-6.36`).

### Honest negative & nuanced findings (preserved verbatim)
- `M2` is monotonically low-pass (peaks at `0.2 Hz`, `+0.163`, not the empirical `1.8 Hz` peak), and an ablation removing its shared OU drive collapses slow-wave coherence (`ΔSW=-0.0105`), so local cortical adaptation alone does not generate the surge.
- Zero-shot cross-animal transfer remains asymmetric (`Mary→MrJones: 2.260`, `MrJones→Mary: 9.600`), and `k_e0` stays pinned at `0.050 min⁻¹` (previously shown to be an LOC-alignment artifact when using `sessionInfo` stepped schedules).
- All three `m=3` Holm slow-wave contrasts hit the discrete `n=6` floor (`p_Holm=0.09375 = 6/64 = 3/32`).

### Minimal residual data request (4 items, unchanged from v2)
To separate closed-loop thalamocortical feedback from shared cortical drive and replace stepped metadata schedules:
1. **R1:** Simultaneous thalamic LFP/MUA paired with cortical arrays (breaks `M2`/`M3` degeneracy).
2. **R2:** Raw continuous IV pump-flow logs + exact per-session animal weights (replaces `sessionInfo` stepped schedules).
3. **R3:** Raw continuous unbinned cortical LFP (with laminar depth coords if U-probe) for 2–3 representative sessions per animal.
4. **R4 (optional):** Sparse blood/plasma propofol assays to break PK volume/clearance vs `EC50` degeneracy.

Happy to walk through the notebook (`notebooks/propofol_multiscale_workflow.ipynb`), traceability matrix (`docs/programme/TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`), or Figure 16 whenever convenient.

Best,  
HN
