# DRAFT EMAIL REPLY — DO NOT SEND EXTERNALLY

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**  
**Package:** Document 1 of 3 — Executive Update & Cover Email Draft  
**Companion Documents:** [Doc 2 of 3 — Technical Package (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md`)](COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md) · [Doc 3 of 3 — Residual Data Request (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`)](RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md) · [Traceability Matrix (`TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`)](TRACEABILITY_JASON_PROPOFOL_REQUESTS.md)  
**To:** Jason Sherfey, André Bastos (CC: Earl Miller Lab)  
**From:** HN (`HNXJ/jaxfne-research`)  
**Subject:** Multiscale propofol v8 update: endogenous 1.6–1.8 Hz bandpass, cross-animal scaling, and robust D-optimal protocol

---

Hi Jason and André,

Here is a concise update following our v8 qualification pass on the multiscale propofol model (`OCMA-Research v0.1.0` methodology → `JaxFNE v0.5.17` pinned modeling substrate → `JaxFNE-Research` v8 at `519fa1cf`; Figures 16–17 in `paper/jomission_propofol_multiscale/main.pdf`). All empirical comparisons use the public Bastos et al. (2021) *eLife* dataset with stepped `sessionInfo` dosing schedules (`n = 2` macaques; non-clinical modeling only, no human clinical claims).

### Three verified advances in v8
1. **Endogenous slow-wave bandpass mechanism (white noise only, zero exogenous resonant oscillator):** Eigenvalue analysis showed our earlier v7 TC–RE loop sat below the resonant peak threshold (`Q = 0.573 < 1/√2`). Adding propofol-dependent T-current rebound self-excitation (`α_T = 1.25`, `f_d = 1.62 Hz`, `Q_LOC = 1.21`) produces a true bandpass peak matching held-out data (`f_pk = 1.80 Hz`, `R_bp = 1.199`): open-loop `M5a` (`RMSE = 0.0122`, `R_bp = 1.159`, `r_sw = +0.752`) and closed-loop `M5b` (`0.0158`, `1.141`, `+0.753`), whereas purely cortical E–adaptation (`M4`, no shared thalamic drive) fails (`0.1101`, `ΔSW = -0.0118`). `M5b` passes exact matched-PRNG zero-drive null (`0.00e+00`) and paired-Brownian SDE convergence (mean `6.27e-4`, max `1.02e-3`).
2. **Cross-animal transfer (`Mary ↔ MrJones`):** Causal per-session pre-drug awake anchoring plus allometric scaling (`b = 0.50`) monotonically lowers both transfer directions (`M→J: 3.111 → 1.531`, `J→M: 11.723 → 7.091`) and aligns per-animal sensitivity (`EC50: 3.82 vs 3.30 µg/mL`, `1.16×`). A single target `EC50` scalar drops transfer errors further to `M→J = 1.347` / `J→M = 5.514`.
3. **Robust D-optimal protocol (`P7b_dopt_6seg`):** Optimizing a 6×10 min schedule (`[0.373, 0.008, 0.213, 0.087, 0.330, 0.330] mg/kg/min`, `B=30` suppression CI `[-15.19, -13.54] dB`) achieves the highest normalized 4-parameter FIM `log det(F)` across **both** `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, mean `16.74`) while staying strictly inside `INTERPOLATION` on both (`P3` also interpolates on both ridges at lower mean `15.69`).

### Honest limits & why four primary-data items (`R1–R4`) are now the bottleneck
- **Open- vs closed-loop TC–RE degeneracy:** On cortical-only coherence, `M5b` (closed-loop) and `M5a` (open-loop) are statistically indistinguishable (`Δ = +0.0035`, `t`-CI `[-0.00005, +0.0043]`, `p_sf = 0.09375`). Simultaneous thalamic recordings are required to break this degeneracy.
- **Preserved negative & scope limits:** Liang (2015) permutation entropy remains flat across all five controls; `0/21` public sessions include recovery/drug-offset observations; `sessionInfo` schedules are stepped metadata rather than continuous pump logs.
- **Compact 4-item residual request (`R1–R4`, detailed in Doc 3):** (R1) simultaneous thalamic LFP/MUA paired with cortical arrays; (R2) raw continuous IV pump-flow logs + exact session weights; (R3) raw continuous unbinned cortical LFP (with laminar coords if U-probe) for 2–3 sessions/animal; (R4, optional) sparse blood/plasma propofol assays.

I have attached the consolidated technical summary (Doc 2) and the 4-item residual data brief (Doc 3). Happy to walk through Figures 16–17 or the interactive Multiscale Propofol page whenever convenient.

Best,  
HN
