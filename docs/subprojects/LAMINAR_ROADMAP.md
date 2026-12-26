# Laminar & OED Companion Roadmap

Compact index of the five strictly public, firewall-clean companion specifications extending `fixation-glo` (frozen `2f8b1ac9`) and `fixation-oglo` (`Automata R1–R6`). All five are `PROPOSED`: zero simulations have been executed and no reserved seeds have been consumed.

| Subproject | Spec | Primary Question | Reserved Seeds (owner-gated) | Depends On |
|---|---|---|---|---|
| `glo-joint-amp-2d` | [SPEC_v0.1.md](glo-joint-amp-2d/SPEC_v0.1.md) | Replace failing 1D `Joint` amplification curves with a minimal 2D state-space predictor | `12127..12134` | `fixation-glo` (`2f8b1ac9`) |
| `laminar-v1-disinhib` | [SPEC_v0.1.md](laminar-v1-disinhib/SPEC_v0.1.md) | Test canonical `L4–L6`, long-range `E->PV`, and `VIP->SST` disinhibition for `P3` (`V1 S-M`) | `12227..12234` | `fixation-glo` (`2f8b1ac9`) |
| `laminar-longterm-habituation` | [SPEC_v0.1.md](laminar-longterm-habituation/SPEC_v0.1.md) | Continuous non-reset `200–900 s` multi-area laminar adaptation, habituation, and drift stability | `12327..12334` | `fixation-oglo` (`R1–R6`) |
| `oglo-spiking-bridge` | [SPEC_v0.1.md](oglo-spiking-bridge/SPEC_v0.1.md) | Lift reduced-rate 7-area `fixation-oglo` parity to conductance-based spiking LIF with graded `DMS` | `12427..12434` | `fixation-oglo` (`R1–R6`) |
| `biophys-oed-multitask` | [SPEC_v0.1.md](biophys-oed-multitask/SPEC_v0.1.md) | Break remaining `4/6` sloppy parameters via multi-task `float64` OED and test competence vs. 1-DOF tracker | `12527..12534` | `fixation-glo`, `fixation-oglo` |

## Shared Invariants

- **Retired/locked seeds (never reuse, `SPEC_FIXATION_AUTOMATA_V2.md:5`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Omission firewall:** zero unpublished empirical outcomes, private draft names, or external host paths.
- **No oracle privileges:** `use_is_stim_flag = False` across all executed lineages.
- **Visualization contract (`manifests/visualization_contract.json`):** `V0` schematic -> `V1` initial 1 s raster -> scientific run -> `V2` final raster -> `V3` atlas.
- **Null/negative preservation:** every spec declares negative controls and falsifiers prior to execution; unconfirmed or failed results remain recorded verbatim.
