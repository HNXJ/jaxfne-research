# Omission (Paper III): settings amendment and run plan, 2026-12-25

Amends section 5 of [`OMISSION_MATHEMATICAL_SPEC_2026-12-09.md`](OMISSION_MATHEMATICAL_SPEC_2026-12-09.md) (OPEN-86). The theorems and the sealed results of 2026-12-09 and 2026-12-10 are unchanged; their files still list `D-OM-1..3` as reserved, which was true when they were sealed. No empirical omission data were used, and no trained spiking model had been run on an omitted trial when this was written.

Code: `jomission/paradigm/omission_protocol.py`. Smoke case: `scripts/verify_omission_settings.py`, written to `results/omission_theory/omission_settings_smoke_2026-12-25.json`. Tests: `tests/test_omission_protocol.py`.

## 1. Ruled by HN

| Item | Ruling | Date |
|---|---|---|
| `D-OM-1` | 15% omitted trials | 2026-12-24 |
| `D-OM-2` | a sensory cue together with the mechanical force. The recommended option was the cue without force (`k_v = 0.0`), so results are not directly comparable with Fixation-GLO and Fixation-OGLO | 2026-12-24 |
| `D-OM-3` | 531 ms on, 500 ms off | 2026-12-24 |
| Contexts | `AAAA` and `AAAB` in equal shares, learned in separate blocks | 2026-12-24 |
| What is omitted | both the cue and the push | 2026-12-25 |
| Cue timing | same onset and duration as the push; HN was told that a push-only comparison runs beside it | 2026-12-25 |
| Block | 40 trials: 34 intact, 6 omitted, none in the first 8 | 2026-12-25 |
| Run plan | through the pilot: build, seal, one pilot seed on vlix after an outside review, then back to HN. The plan chose seed 8018. The eight development seeds are not approved | 2026-12-25 |

The rulings of 2026-12-25 were given by option button in the coordinating session and passed on to this one.

## 2. Chosen by the agent, not put to HN

| Item | Value | Reason |
|---|---|---|
| Push impulse | `a_0 = 2.5` (the verification scripts used 3.0) | conflict 4 |
| Interval between trials | 2 s | value of `FixationBoatConfig` |
| Block order | alternating; the first context is counterbalanced over seeds | equal shares at every even block count |
| Omitted slot | slot 4 | the contexts share only the prefix `AAA`, so only slot 4 tests context |
| Spacing | omissions never adjacent | each omission follows an intact trial |

Why 40 trials was proposed: 15% is a whole number only in multiples of 20, and a 20-trial block would leave 12 trials for its 3 omissions after the lead-in. The lead-in is 8 trials because the 12 s context memory is within 2.5% of its steady state by then.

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

## 4. Run plan

Approved by HN on 2026-12-25 through stage 2. The sealed version, with stop rules and verdict sentences, is [`SEAL_OM_SPK_1.md`](SEAL_OM_SPK_1.md); where it differs from this section, the seal holds.

| Stage | Content | State |
|---|---|---|
| 0. Build | Spiking circuit `jomission/omission/spiking_v1.py`; schematic and first raster before the operating point was set | done |
| 1. Seal | Arms, comparisons, stop rules and verdict sentences, reviewed and pushed before any run | second version sealed at `8928c7a6`; accepted by an outside reviewer |
| 2. Pilot | Seed 8018, all arms: memory, run time and stability; no claim | done 2026-12-25, no stop rule met: [result](OM_SPK_1_PILOT_RESULT_2026-12-25.md) |
| 3. Development | Seeds 8018–8025, all arms | **not approved**. HN asked for a new plan instead (2026-12-25): [`PLAN_OM_SPK_2.md`](PLAN_OM_SPK_2.md), seeds 8019–8026, not approved to run |

Per seed and arm: 16 training blocks (8 in the first plan; with 8 fast-learning blocks the circuit forgot one context, see the seal, section 2) with plasticity on, then 4 test blocks and one random control block with weights frozen. That is 840 trials, or 5,564 s of simulated time.

Arms: cue and force (HN's design); force only; cue only; cue and force with the slow memory removed.

Primary contrasts, on the same `AAAO` trial with frozen weights: `M_AA − M_BA` (impulse along A, context `AAAA` minus `AAAB`) and `M_BB − M_AB` (impulse along B, the reverse), each in the cue-and-force arm and in the force-only arm. That is four, Holm-corrected, with an exact two-sided sign-flip test over 8 seeds; the smallest corrected p is 4 × 2/256 = 0.031. In the cue-and-force arm a null is the expected outcome of good learning, so the plan reports the effect and its interval there and draws no conclusion about memory from it.

Secondary: force only minus cue and force; `ΔE_A` against the random control, with the context state reported for each control omission.

Not included: the internal-omission, substitution and jitter probes of spec section 2.2. HN's ruling covers omitted trials only; they can follow once slot 4 is settled.

An alternative for HN to consider: a cue that reaches the circuit late, or that marks the context before the trial and not each force, would leave prediction useful. Either changes `D-OM-2`.

Stop rules: seal, section 6.

Confirmation seeds are not chosen here. No locked or retired seed is used; the code refuses them.
