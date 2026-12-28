# Laminar & OED Companion Roadmap

Compact index of the five strictly public, firewall-clean companion specifications extending `fixation-glo` (frozen `2f8b1ac9`) and `fixation-oglo` (`Automata R1–R6`). All five are `PROPOSED`: zero simulations have been executed and no reserved seeds have been consumed.

| Subproject | Spec | Primary Question | Reserved Seeds (owner-gated) | Depends On |
|---|---|---|---|---|
| `glo-joint-amp-2d` | [SPEC_v0.1.md](glo-joint-amp-2d/SPEC_v0.1.md) | Replace failing 1D `Joint` amplification curves with a minimal 2D state-space predictor | `12127..12134` | `fixation-glo` (`2f8b1ac9`) |
| `laminar-v1-disinhib` | [SPEC_v0.1.md](laminar-v1-disinhib/SPEC_v0.1.md) | Test canonical `L4–L6`, long-range `E->PV`, and `VIP->SST` disinhibition for `P3` (`V1 S-M`) | `12227..12234` | `fixation-glo` (`2f8b1ac9`) |
| `laminar-longterm-habituation` | [SPEC_v0.1.md](laminar-longterm-habituation/SPEC_v0.1.md) · [PILOT_RESULT_v0.1.md](laminar-longterm-habituation/PILOT_RESULT_v0.1.md) · [CONFIRMATORY_RESULT_v1.md](laminar-longterm-habituation/CONFIRMATORY_RESULT_v1.md) | Continuous non-reset `200–900 s` multi-area laminar adaptation, habituation, and drift stability (**CONFIRMATORY v1 DONE**: `H1/H2/H4` confirmed, `H3` honest null `p_sf,Holm=0.805`, `H5` opposite sign `+0.015`, `stationarity PASS` 32/32, bit-exact `0.0`) | `12327..12334` (**RETIRED**) | `fixation-oglo` (`R1–R6`) |
| `oglo-spiking-bridge` | [SPEC_v0.1.md](oglo-spiking-bridge/SPEC_v0.1.md) | Lift reduced-rate 7-area `fixation-oglo` parity to conductance-based spiking LIF with graded `DMS` | `12427..12434` | `fixation-oglo` (`R1–R6`) |
| `biophys-oed-multitask` | [SPEC_v0.1.md](biophys-oed-multitask/SPEC_v0.1.md) | Break remaining `4/6` sloppy parameters via multi-task `float64` OED and test competence vs. 1-DOF tracker | `12527..12534` | `fixation-glo`, `fixation-oglo` |

## Shared Invariants

- **Retired/locked seeds (never reuse, `SPEC_FIXATION_AUTOMATA_V2.md:5`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Omission firewall:** zero unpublished empirical outcomes, private draft names, or external host paths.
- **No oracle privileges:** `use_is_stim_flag = False` across all executed lineages.
- **Visualization contract (`manifests/visualization_contract.json`):** `V0` schematic -> `V1` initial 1 s raster -> scientific run -> `V2` final raster -> `V3` atlas.
- **Null/negative preservation:** every spec declares negative controls and falsifiers prior to execution; unconfirmed or failed results remain recorded verbatim.

## Companion Qualification & Analysis Backlog (`PROPOSED`)

| ID | Scope | Scientific / Numerical Deliverable | Gate |
|---|---|---|---|
| `BM-M0M1-SYNTH` | `fixation-glo` / `fixation-oglo` | Matched-budget executable history-only (`M0`) vs. predictive-state (`M1`) synthetic comparator benchmark with explicit `a(t)` and `z_pred(t)` dynamics and pre-registered synthetic evaluation gates (`G1–G5` estimator/margin template) | Owner-gated before any blind evaluation |
| `OED-PROSPECTIVE-9901` | `biophys-oed` | Prospective confirmation runner for locked seeds `9901..9930` plus log–log Wishart plug-in vs. 3-pool CRN bias plot generator | Owner-gated (`9901..9930` locked) |
| `PROPOFOL-SESSION-CI` | `SCI-PROPOFOL-MULTISCALE` | **DONE** (`works/propofol/info/run_propofol_session_ci_and_pac_mde.py` -> `works/propofol/data/propofol_session_ci_and_pac_mde_v1.json`): Bartlett `N_eff = 367.7` (vs `4,260`), `n_eff=15` `EC_50` CI `[2.585, 8.000]`, `B=2,000` session-cluster calibrated `[4.253, 5.836]`, LOSO jackknife `[3.960, 6.351]`; `n=5` PAC `MDE_80 = 0.00610–0.00925` MI; `n=15` expansion (`exact_replay = 0.0`) confirms null (`0/5` Holm `< 0.05`, `MDE_80 = 0.00212–0.00341` MI) | Non-writer review |
| `LANSA-QUANT-FIGS` | `LANSA` / `LANSA-SCZ` | Export quantitative diagnostic plots (archive-spread $r_{\alpha\beta}/r_{\gamma40}$ vs. $\rho$, Phase 7 raw vs. rate-matched Poisson/jitter null, Kirchhoff cancellation breakdown), define `r_ab`/`r_gm40` bands and reference template explicitly, and harmonize `SCZ-M2b` `jaxfne==0.5.19` version/power notes | Non-writer review |
