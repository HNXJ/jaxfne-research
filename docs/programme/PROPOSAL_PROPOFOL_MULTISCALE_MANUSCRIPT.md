# Standalone Application Manuscript Proposal — Multiscale Propofol (`PROPOSAL_PROPOFOL_MULTISCALE_MANUSCRIPT`)

**Status:** **PROPOSAL / NOT READY FOR SUBMISSION** (pending primary macaque data from André Bastos / Earl Miller lab)

## Proposed Contribution
A fully reproducible, mass-conserving, unit-checked multiscale modeling framework linking pharmacokinetics (`Schnider 3-comp + effect-site`), pharmacodynamics (`Hill`), biophysical thalamocortical circuits (`Soplata 2017 TC–RE`), and regional macaque cortical neural mass dynamics (`PFC, FEF, PPC, STG`) in JAX (`JaxFNE`).

## What Is Ready Now (Literature-Constrained)
- Exact mass-conservation audit and prototype-bug reconciliation (`PK` volume ratios, `TC` `I_H`/`I_T`).
- 5-control mechanistic dissection of the Liang (2015) permutation-entropy failure (honest preservation of negative result).
- Staged `NHP1` calibration, profile-loss identifiability diagnostics, and strict held-out `NHP2` benchmark.
- 7-mechanism linearized + coupled ablation matrix and matched-DC control.
- 6 IV dosing protocol predictions with propagated PK/PD uncertainty.

## What Must Happen Before Submission
1. Replace literature-range constraints with session-level primary data (`DATA_REQUEST_ANDRE_PROPOFOL_V1.md`: infusion logs, LOC/ROC timestamps, multi-area laminar LFP/MUA, and blood propofol assays if available).
2. Couple the full 50+50 spiking `Soplata` TC–RE network (rather than reduced oscillator surrogate) on GPU across the final calibrated parameter ensemble.
3. Obtain independent peer review of the final empirical calibration and hold out entire sessions/animals for strict out-of-sample evaluation.
