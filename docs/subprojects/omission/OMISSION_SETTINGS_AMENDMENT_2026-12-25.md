# Omission (Paper III): settings amendment and run plan, 2026-12-25

Amends section 5 of [`OMISSION_MATHEMATICAL_SPEC_2026-12-09.md`](OMISSION_MATHEMATICAL_SPEC_2026-12-09.md) (OPEN-86). The theorems and the sealed results of 2026-12-09 and 2026-12-10 are unchanged; their files still list `D-OM-1..3` as reserved, which was true when they were sealed. No empirical omission data were used, and no spiking model has been run.

Code: `jomission/paradigm/omission_protocol.py`. Smoke case: `scripts/verify_omission_settings.py`, written to `results/omission_theory/omission_settings_smoke_2026-12-25.json`. Tests: `tests/test_omission_protocol.py`.

## 1. Ruled by HN, 2026-12-24

| Item | Ruling |
|---|---|
| `D-OM-1` | 15% omitted trials |
| `D-OM-2` | a sensory cue together with the mechanical force. The recommended option was the cue without force (`k_v = 0.0`), so results are not directly comparable with Fixation-GLO and Fixation-OGLO |
| `D-OM-3` | 531 ms on, 500 ms off |
| Contexts | `AAAA` and `AAAB` in equal shares, learned in separate blocks |

## 2. Proposed, not ruled

| Item | Proposed | Reason |
|---|---|---|
| Block length | **40 trials**: 34 intact, 6 omitted | 15% is a whole number only in multiples of 20. With no omission in the first 8 trials, a 20-trial block would leave 12 trials for its 3 omissions; 40 leaves 32 for 6. Longer blocks give fewer context switches per trial |
| Lead-in | no omission in the first 8 trials of a block; omissions never adjacent | the 12 s context memory of the 2026-12-10 circuit changes sign after 2 trials of a new context and is within 2.5% of its steady state after 8 |
| Block order | alternating; the first context is counterbalanced over seeds | equal shares at every even block count |
| Omitted slot | slot 4 | the contexts share only the prefix `AAA`, so only slot 4 tests context |
| What is omitted | **both the cue and the force** | keeps Theorem 1 as a control (conflict 1) |
| Cue timing | same onset and duration as the force | reading of "together"; a cue that comes earlier would be a different design |
| Force impulse | `a_0 = 2.5` (the verification scripts used 3.0) | conflict 4 |
| Inter-trial interval | 2 s | value of `FixationBoatConfig` |

## 3. Conflicts between the rulings and the specification

**The main one: with the cue and the force together, no omission response is the best behaviour.** The cue is on exactly when the force is, so a circuit that uses it knows during slot 4 whether a force is present. It can cancel every delivered force and do nothing when both are omitted. HN's design can still show whether a circuit predicts in spite of the cue, but a null there would not mean that it cannot predict.

Numbers are from the smoke case: a linear readout on the rate-level circuit, one training and one test schedule (the control range in conflict 8 uses eight control blocks). They show direction, not a result about a spiking network. Impulses are relative to feedback alone. On that scale the best predictor without a cue gives 0.85, and the best user of the cue gives 0.

1. **Theorem 1 assumes no external cue.** If the cue stayed on when the force is omitted, a circuit with no context memory would respond in the expected direction (`M_AA = 0.80`, `M_BB = 0.95`), and the memoryless null would no longer separate prediction from cue reading. With cue and force both omitted, the two contexts are identical for such a circuit and the null holds (context separation 0).
2. **The cue replaces memory, and more so the better it is used.** Adding the cue to the same memory circuit lowers `M_AA` from 0.55 to 0.30, `M_BB` from 0.39 to 0.07, and context separation from 0.53 to 0.15. When the cue can also gate the memory, both fall to about 0 (`M_AA = −0.06`, `M_BB = −0.01`). The 0.30 is what an additive readout leaves over; a circuit with neither cue nor context state gives 0.37, so a positive `M_AA` alone does not show expectation. Only the difference between contexts does. A force-only arm is needed to measure prediction itself.
3. **Cancellation on intact trials is no longer evidence of prediction** (Theorem 2, part 1). A cue-driven controller cancels most of the force with no memory. Only omitted trials test prediction.
4. **The old impulse exceeds the motor bound.** Section 1 limits each command component to 6. At 531 ms, exact cancellation of `a_0 = 3.0` needs 6.28; `a_0 = 2.5` needs 5.23. The earlier scripts did not apply the limit.
5. **The time grid is longer than the verified one**: 1.031 s between onsets, against 0.60 s. Theorem 3 asks for a memory time constant of at least about one interval; the fastest bank (0.80 s) no longer meets this, nor do the LANSA slow terms of section 4.5 (0.35 s and 0.60 s). Scaling the bank by 1031/600 raises `M_AA` from 0.55 to 0.77, but `M_BA` rises too (0.18 to 0.35), so context separation gains little (0.53 to 0.59). The matrices sealed in December do not carry over and must be measured again on this grid.
6. **Omitting 15% during learning lowers the expectation when there is no cue.** The best prediction without a cue of the fourth force is 0.85 of its size, so exact cancellation in Theorem 2 becomes a residual of 15%.
7. **Separate blocks invite parameter memory** (Theorem 1, part 3). If weights keep changing inside each block, the contexts end with different weights. Both contexts must be tested with one set of weights, frozen after the last training block, with context carried by the activity.
8. **The random control `R_3 O` is not matched in context state.** `omission_math_spec_verification.json` assumed that it predicts nothing. Here the weights are frozen before the control block, and the response follows the context state left by the last few random A or B events. Over eight control blocks the mean response along A ranges from 0.28 to 0.45, against 0.55 for `AAAA`, so `ΔE_A` depends on the schedule drawn. It is therefore secondary below. The comparison of `AAAA` with `AAAB` on the same `AAAO` trial has matched physical input by design.

## 4. Run plan, waiting for HN

Nothing below has started. It needs HN's approval of the plan and of section 2.

| Stage | Content | Where |
|---|---|---|
| 0. Build | Spiking circuit with a cue input, a force on the boat, slow memory spanning 1.031 s and one plastic readout. No existing module joins these; `fixation_boat` has the plant and learning, and the LANSA and Fixation code has the spiking populations. V0 schematic and V1 1 s raster before any tuning | this Mac, one job at a time, under 32 GB |
| 1. Seal | Arms, contrasts, exclusion rules, stop states and substrate written, reviewed and pushed before any run | no run |
| 2. Pilot | One seed (8018), all arms, to measure memory, run time and stability; no claim | vlix |
| 3. Development | Seeds 8018–8025, all arms | vlix |

Per seed and arm: 8 training blocks with plasticity on, then 4 test blocks and one random control block with weights frozen. That is 520 trials, or 3,444 s of simulated time. Run time is unknown until the pilot.

Arms: cue and force (HN's design); force only; cue only; cue and force with the slow memory removed.

Primary contrasts, on the same `AAAO` trial with frozen weights: `M_AA − M_BA` (impulse along A, context `AAAA` minus `AAAB`) and `M_BB − M_AB` (impulse along B, the reverse), each in the cue-and-force arm and in the force-only arm. That is four, Holm-corrected, with an exact two-sided sign-flip test over 8 seeds; the smallest corrected p is 4 × 2/256 = 0.031. In the cue-and-force arm a null is the expected outcome of good learning, so the plan reports the effect and its interval there and draws no conclusion about memory from it.

Secondary: force only minus cue and force; `ΔE_A` against the random control, with the context state reported for each control omission.

Not included: the internal-omission, substitution and jitter probes of spec section 2.2. HN's ruling covers omitted trials only; they can follow once slot 4 is settled.

An alternative for HN to consider: a cue that reaches the circuit late, or that marks the context before the trial and not each force, would leave prediction useful. Either changes `D-OM-2`.

Stop: any seed outside `OMISSION_DEV_SEEDS_8`; runaway or silent populations; motor command at its bound for more than the sealed share of slot 4; context separation in the arm without memory, which would mean a leak.

Confirmation seeds are not chosen here. No locked or retired seed is used; the code refuses them.
