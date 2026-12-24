# DRAFT EMAIL REPLY — DO NOT SEND EXTERNALLY

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**  
**Package:** Document 1 of 3 — Executive Update & Cover Email Draft  
**Companion Documents:** [Doc 2 of 3 — Technical Package (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md`)](COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md) · [Doc 3 of 3 — Residual Data Request (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`)](RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md) · [Traceability Matrix (`TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`)](TRACEABILITY_JASON_PROPOFOL_REQUESTS.md)  
**To:** Jason Sherfey, André Bastos (CC: Earl Miller Lab)  
**From:** HN  
**Subject:** Multiscale propofol modeling update: manuscripts, interactive dashboard, and minimal data request

---

Hi Jason and André,

I am sharing the latest two manuscripts and interactive dashboard for our multiscale macaque propofol modeling study (non-clinical modeling calibrated on the public Bastos et al. 2021 *eLife* dataset with stepped session-metadata dosing schedules; no human clinical claims).

### Attached PDFs (author initials only: HN)
1. **JaxFNE toolbox preprint (`paper/source_to_field/main.pdf`, 22 pp.):** Differentiable multiscale modeling and feedforward extracellular field framework (plus 15 pp. supplement).
2. **Multiscale propofol manuscript (`paper/jomission_propofol_multiscale/main.pdf`, 23 pp.):** End-to-end `PK → PD → TC–RE & 4-area cortical NMM → observation operators → empirical comparison → identifiability & OED`, including Figures 1–17 and preserved negative results (plus 3 pp. supplement).

### Direct Dashboard, Documentation & Methodology Links
- **Dedicated Propofol Dashboard (complete model, Figures 1, 6, 9, 12, 16–17, limitations & R1–R4):** https://hnxj.github.io/jaxfne-research/propofol.html
- **Interactive Tabbed Dashboard:** https://hnxj.github.io/jaxfne-research/dashboard/#propofol
- **JaxFNE Documentation:** https://jaxfne.readthedocs.io/en/latest/
- **JaxFNE-Research Repository:** https://github.com/HNXJ/jaxfne-research
- **OCMA-Research Methodology:** https://github.com/HNXJ/ocma

### Key Findings & Honest Limits
1. **Endogenous slow-wave bandpass mechanism (white noise only, zero exogenous resonant oscillator):** Propofol-dependent T-current rebound self-excitation (`α_T = 1.25`, `f_d = 1.62 Hz`, `Q_LOC = 1.21`) reproduces the held-out `1.6–1.8 Hz` bandpass peak (open-loop `M5a`: `RMSE = 0.0122`, `R_bp = 1.159`, `r_sw = +0.752`; closed-loop `M5b`: `0.0158`, `1.141`, `+0.753` vs. empirical `1.80 Hz`, `1.199`), while purely cortical excitation–adaptation (`M4`, no shared thalamic drive) fails (`0.1101`, `ΔSW = -0.0118`). Exact numerical checks confirm augmented PK mass balance (`1.56e-15` at `30 s`), paired-Brownian SDE convergence (mean `6.27e-4`), and exact zero-drive nulls (`0.00e+00`).
2. **Cross-animal transfer (`Mary ↔ MrJones`):** Under causal pre-drug awake anchoring, body-weight allometric scaling (`b = 0.00 → 0.50`) monotonically reduces both transfer directions (`M→J: 3.111 → 1.531`, `J→M: 11.723 → 7.091`, vs. global `h_base` `2.247 / 9.597`) and aligns sensitivity (`EC50: 3.82 vs. 3.30 µg/mL`, `1.16×`). A single target `EC50` scalar drops transfer errors further to `1.347 / 5.514`.
3. **Robust D-optimal protocol (`P7b_dopt_6seg`):** A constrained 6×10 min schedule (`[0.373, 0.008, 0.213, 0.087, 0.330, 0.330] mg/kg/min`, `B = 30` suppression CI `[-15.19, -13.54] dB`) achieves the highest normalized four-parameter Fisher information across **both** `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, mean `16.74`) while staying strictly inside the training interpolation envelope on both.
4. **Why four primary-data items (`R1–R4`) are now the bottleneck:** On cortical-only coherence, closed-loop `M5b` and open-loop `M5a` are statistically indistinguishable (`Δ = +0.0035`, `t`-CI `[-0.00005, +0.0043]`, `p_sf = 0.09375`). Preserved negatives include flat Liang (2015) permutation entropy across five controls, non-replication of the single-seed `1.73×` PAC advantage across five seeds, and `0/21` public recovery sessions. The minimal residual request is: **(R1)** simultaneous thalamic LFP/MUA paired with cortical arrays; **(R2)** raw continuous IV pump-flow logs + exact session weights; **(R3)** raw continuous unbinned cortical LFP (+ laminar coordinates if U-probe) for 2–3 sessions/animal; **(R4, optional)** sparse plasma propofol assays.

Happy to walk through either manuscript or the interactive Propofol page whenever convenient.

Best,  
HN
