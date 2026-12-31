# SCZ M4: density and efficacy of superficial PV cells in the corrected column

Status: draft 2, not yet declared. No scored run may start before this line says "declared" with a date. Seeds 2301 to 2310, not used before; no others are scored.

## Why again

The 2 x 2 study (M3b) and the four-way study (M1 to M4) have weaknesses that this series removes:

1. The interaction of density and efficacy was claimed but never tested.
2. The arms scaled different connections: lower efficacy changed the output of superficial PV cells to superficial E and PV cells only; compensated cell loss changed all their output.
3. Efficacy took the values 1/2 and 1 at full density but 1 and 2 at half density.
4. Coherence was computed from the summed spikes of all recorded PV cells. It falls when fewer cells are summed, even if no cell changes. Magnitude-squared coherence from 12 tapered windows also has an expected value of about 1/12 = 0.083 without any relation, against reported values of 0.15 to 0.25.
5. The external input was calibrated without stimulus, but the runs with stimulus were compared; rates of PV cells differed by up to 12%.
6. The column was 1.0 mm thick, with dendrites that passed the pia, and the runs came from several software versions and 3 to 5 seeds.

## Circuit and arms

The base circuit of LANSA P22 (1.75 mm, dendrites that end at the pia), time step 0.2 ms, one software version for all arms (jaxfne 0.5.17 on the CPU, as P22 to P32). `S_PV` are the superficial PV cells. Density $N$ and efficacy $g$ are relative to the base circuit.

| arm | N | g | N g |
|---|---:|---:|---:|
| `N1_g05` (efficacy loss) | 1 | 1/2 | 1/2 |
| `N1_g1` (base) | 1 | 1 | 1 |
| `N1_g2` | 1 | 2 | 2 |
| `N05_g05` | 1/2 | 1/2 | 1/4 |
| `N05_g1` (cell loss) | 1/2 | 1 | 1/2 |
| `N05_g2` (compensated cell loss) | 1/2 | 2 | 1 |
| `drive_half` | 1 | 1 | all connections from E cells of any layer to `S_PV` x 1/2 |
| `sst_half` | 1 | 1 | all output of `S_SST` x 1/2 |
| `pan_N05_g2` | 1/2 | 2 | as `N05_g2`, for the PV cells of all three layers |

- $g$ multiplies the weight of every outgoing connection of the surviving cells, in every arm alike.
- $N = 1/2$ removes half of the cells (32 of 63 in `S_PV`), drawn at random once per seed and the same in all arms: all their connections get weight 0, they get no external input, and they enter no rate, spectrum or calibration.

`pan_N05_g2` is there because postmortem data do not show that PV cells are lost in superficial layers only.

## State, rates and calibration

- State `stim`, the constant current of M3b (65 pA to `M_E`, 35.75 pA to `S_E`, 22.75 pA to `M_PV`) throughout. 9 s per run, the first discarded: 8 windows of 1 s with 3 tapers, K = 24.
- Base: external input calibrated without stimulus as in P25 (8 iterations), then run with stimulus. Its rates there are the goal of the other arms of the same seed.
- Other arms: starting from the base input, 10 iterations with the stimulus on, 3 s scored per iteration, the input of every population multiplied by ((goal + 1) / (rate + 1))^0.35 (an input of zero whose population is too slow is set to 60 Hz); the iteration with the smallest largest relative error over E and PV cells of the three layers is used.
- The base is also run without stimulus, only to repeat the comparison of rest and stimulus of the paper's first section.
- Matched rates: two arms are matched if the means over seeds of the rates of `S_E`, `S_PV`, `M_E`, `M_PV`, `D_E` and `D_PV` (survivors) differ by at most 5%. A rule below that uses arms that are not matched gives "not at matched rates" instead of a verdict. Rates and external input of every arm are reported.

## Observables

Spikes in 1 ms bins, 30 to 90 Hz, superficial layer. With $E_k$ and $P_k$ the tapered transforms of the mean spike train of the E and of the PV cells, k = 1 to K:

| name | definition |
|---|---|
| `coh` (scored) | magnitude-squared coherence of the summed spikes of all `S_E` cells and of 31 `S_PV` cells in every arm: the survivors at N = 1/2, the mean over 32 random draws of 31 cells at N = 1. The squared cross-spectrum is estimated without a floor (below), divided at each frequency by the two power spectra and averaged over the band |
| `pair` (scored) | squared cross-spectrum of the mean E and the mean PV cell (without a floor), divided by the product of the mean power spectra of single cells; numerator and denominator averaged over the band. It is the squared mean coherency of E-PV pairs (pairs of opposite phase cancel), and its expected value does not depend on the number of cells |
| `coh_all`, `coh_raw` | the measure of M3b, from all PV cells; the same with 31 cells. Both with their floor. For comparison |
| `coh_thin`, `pair_thin` | `coh` and `pair` after random thinning of the spikes of each population to its lowest rate among the arms of the seed |
| `null` | `coh` and `pair` with the E windows paired with the PV windows of the next second |
| `pair_EE`, `pair_PP` | mean coherency of two different cells of one population, own terms left out, on 31 cells for PV |
| `slope_gm`, `slope_ab`, `slope` | depth slopes in log10 units per thickness of gamma power (40 to 100 Hz), of alpha/beta power (10 to 30 Hz) and of their difference (alpha/beta minus gamma), as in LANSA P30; depth runs downward, so a negative `slope_gm` means superficial gamma; "flatter" in M4-4 is meant for a base slope below zero, which is reported. Media uniform and csf, references none, pia and shank (six views), line and point source; for the network and for the summed power of single cells |
| `gamma_pv` | log10 of the mean 30 to 90 Hz power in the superficial layer of the potential made by the PV currents alone, csf/none, line source |

Without a floor: with $c_w$ the mean over the three tapers of $E P^*$ in window w = 1 to 8, the squared cross-spectrum is $\big(\lvert\sum_w c_w\rvert^2 - \sum_w \lvert c_w\rvert^2\big)/(8 \cdot 7)$. It uses products of different windows only. Tapers of one window are not
treated as independent, because for a spectrum that is not flat they are not.

## Contrasts

Per seed, with $y(N, g)$ the observable:

| name | contrast | zero if |
|---|---|---|
| R, compensated loss | y(1/2, 2) - y(1, 1) | |
| W, efficacy loss | y(1, 1/2) - y(1, 1) | |
| U, cell loss | y(1/2, 1) - y(1, 1) | |
| D, half the cells with twice the efficacy | mean of y(1/2, 2) - y(1, 1) and y(1/2, 1) - y(1, 1/2) | y depends on N g only |
| D at fixed g | mean over the three g of y(1/2, g) - y(1, g) | y depends on g only |
| G at fixed N | mean over N of [y(N, 2) - y(N, 1/2)] / 2, per doubling of g | y depends on N only |
| I_g | {[y(1, 2) - y(1, 1/2)] - [y(1/2, 2) - y(1/2, 1/2)]} / 2 | y is a sum of a function of N and one of g |
| I_c | [y(1, 1) - y(1, 1/2)] - [y(1/2, 2) - y(1/2, 1)] | y is a sum of a function of N and one of N g |

I_g alone is not evidence: a curved function of N g gives it too, and I_c alone comes from a curved function of g. Only both together exclude both simple forms.

Mean of 10 seeds with 95% and 90% t intervals (9 degrees of freedom). The unit is the seed: one wiring with one set of noise. The intervals say how much the model varies between seeds, not between people.

## Rules

Where a rule needs several results together, its p is the largest of theirs. M4-1, M4-2 and M4-5 form one Holm family of three. A test whose signs do not fit its rule, or whose arms are not at matched rates, counts in its family with p = 1.

| id | question | rule |
|---|---|---|
| M4-1 | Do half the cells with twice the efficacy change coherence? | D of `coh` and of `pair` both on the same side of zero (95%), Holm p < 0.05: "lower" or "higher"; else "not shown" |
| M4-2 | Do density and efficacy interact in coherence? | I_g and I_c, each for `coh` and `pair`: all four 95% intervals exclude zero, with the same sign for the two observables, Holm p < 0.05: "interaction"; else "not shown" |
| M4-3 | Is the gamma profile kept after compensated loss? | by view, only where M4-4 holds, else "not answered". "Kept": the change is smaller than a third of the effect of efficacy loss, that is, one of R - W/3 and R + W/3 lies above and the other below zero (90%), with both electrode models. "Changed": the 95% interval of R excludes zero with both. Both may hold; neither is "not settled" |
| M4-4 | Does PV efficacy change the gamma profile at all? | by view, W of `slope_gm`: 95% interval on the same side of zero with both electrode models, Holm over the six views (p the larger of the two models): "flatter" or "steeper"; else "not shown" |
| M4-5 | Does compensated loss lower coherence? | R of `coh` and of `pair` both below zero (95%), Holm p < 0.05: "lower"; else "not shown" |
| M4-6 | Can the four deficits be told apart? | for the six pairs of `N1_g05`, `N05_g2`, `drive_half` and `sst_half`: the paired difference in `coh`, `slope_gm` (csf/none, both electrode models with one sign, p the larger) and `gamma_pv`, Holm over 18 tests. A pair is "told apart by" the observables with p < 0.05, else "not told apart" |

A verdict of M4-1, M4-2 or M4-5 must also hold, with the same signs and 95% intervals, for `coh_thin` and `pair_thin`; if not, it is given as "depends on rates".

What the paper will say:

- "Dissociated", in a view: M4-3 is "kept" or "kept and changed" (then the size of the change is given), M4-4 is not "not shown" and M4-5 is "lower". The title and main claim stay only if this holds in csf/none and in uniform/pia, and they then speak of compensated loss of superficial PV cells, not of PV deficits in general. The views in which it holds are named. Otherwise the title changes to what was found.
- An interaction is written only if M4-2 says so. If `coh` and `pair` differ in sign or only one interval excludes zero, the paper says that the result depends on the measure.
- `coh_all`, `coh_raw` and `coh` are shown side by side to say how much of the old effect came from counting fewer cells and from the floor.
- M4-4 "not shown" in a view: the paper says that the profile does not depend detectably on PV efficacy there. M4-6: only pairs "told apart" are called separable, with the observables named.
- "Not shown" is not read as absence; the interval is given.
- `pan_N05_g2` is reported with the contrasts R of all observables and without a rule. If its R differs in sign from that of `N05_g2`, the text says that the result is tied to superficial loss.
- Self and network power of the field, `pair_EE`, `pair_PP` and the external input are reported to show what a change of `coh` comes with. Results of the 1.0 mm column move to the supplement as earlier runs, with the effects that did not hold. The theorem on the coherent fraction (T13) describes the effect of counting fewer cells and is presented as that.

No seed is repeated, dropped or added after its scores are seen. Smoke runs use seed 2399; they may change the calibration (number of iterations, exponent, length) and the run time, and any such change is written here before the first scored run. Their scores are not used to choose observables, contrasts or rules.

## Checks before the first scored run

- `coh` and `pair` on synthetic spikes: independent cells, and populations that are correlated within but not between them, with flat and with sloped spectra, give 0 within error for 31 and 63 cells; a common rate modulation gives the same `pair` for 31 and 63 cells and the same `coh` with 31 of 63 drawn cells; `coh_all` differs between 31 and 63 cells in the same data.
- The contrasts I_g and I_c are zero for the forms in the table above, and each is not zero for the other's form.
- With $N = 1$, $g = 1$ the circuit is bit for bit the base circuit of P22. Silenced cells have no connection with weight and no counted spike. The number of changed connections per arm is stored.
- The rules give each of their outcomes on made-up tables.

## Limits

The column has macaque cell numbers of V1 and mouse connection probabilities; it is not prefrontal cortex. There is no narrow gamma peak at 30 to 90 Hz, so coherence here is broadband. The deficits are set to one half by hand and are not taken from patients. Slow NMDA currents are not in this series; the AMPA and NMDA study (M2b) used the old column and stays in the supplement until it is repeated. A time step of 0.2 ms is used, as in most LANSA runs; five effects of PV cells and other factors were stable at 0.05 ms there (P25), coherence was not tested. The external input differs between arms because it is what matches the rates.
