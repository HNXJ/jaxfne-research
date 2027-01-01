# Self-supervised prediction in JDNA-grown circuits

Can a spiking circuit grown from a JDNA genome learn to predict its next input from an unlabelled stream, with a local plasticity rule and no outside teaching signal?

**Status (2027-01-01): open. The rules have been compared on forced spikes; runs in a recurrent circuit are exploratory so far.**

**Correction after an independent review (2027-01-01).** The source-gated rule stores the forward probability only if all targets fire equally. In general it stores that probability times the target's spikes per cue, because nothing in the rule divides by them. With D's rate halved or doubled alone, R was 1.03 and 5.89 in the review (seeds 21 to 23) and 1.06 and 5.99 here (seeds 31 to 33), instead of 3. The target-gated rule keeps its value (0.31 to 0.35). The table and the text below hold for equal rates only.

## So far

The stream has six equally frequent transitions: A, B, C → D and E → F, G, H. R is the mean weight of the links into D over the mean weight of the links out of E.

| Rule | What it stores | R expected | R, seeds 11 to 20: mean (range) |
|---|---|---|---|
| pair (kernel default) | co-occurrence; every link ends at the bound | 1 | 1.00 (1.00 to 1.00) |
| target-gated (`instar_rate` in jaxfne) | P(source came before, given target): backward | 1/3 | 0.33 (0.32 to 0.36) |
| source-gated (new here) | P(target comes next, given source): forward | 3 | 2.97 (2.71 to 3.44) |

- **The target-gated rule, which keeps weights at rest in jaxfne, stores the wrong probability for prediction.** The source-gated rule stores the right one. Averaged over seeds, all 16 links of both rules lie within 0.07 of their own probability, also when the order of the stream is permuted, and at least 0.35 from the other at the worst link.
- **The first test counts as not confirmed.** Stage 0 (seeds 1 to 10) met every limit on R, but its control failed, in part because it was wrongly designed. Stage 0b replaced the control after those results were seen, and ran on new seeds.
- **Limits.** Spikes were forced, without recurrence or inhibition. This checks algebra, not a circuit. Whether the source-gated rule keeps a recurrent network quiet is unknown.

## Neighbouring studies (2026-12-29)

- [jdna-learning-scale](../jdna-learning-scale/README.md) (called "jaxfne lane `learning_scale`" in SPEC.md, moved here since) uses the target-gated rule on cued pairs, up to a billion plastic synapses. It does not test sequences or forward against backward probability. Its test 11 has a second version of the rule that protects a stored pair; that version is not compared here.
- [jdna-learn](../jdna-learn/README.md) attaches an adaptive module to an existing model. Its branch on local eligibility rules is closed. Its closure asks any new rule to beat simple baselines; stage 1 here will therefore include one, a table of counted transitions.

## Next

Stage 1: the same stream in a grown circuit of about 5,000 cells, where the network acts on its own spikes. Then anticipatory activity, then two regions with E, PV, SST and VIP cells. Plan: [SPEC.md](SPEC.md).

## Files

Rules: [SPEC.md](SPEC.md), [SPEC_0B.md](SPEC_0B.md). Code: `code/`. Numbers: `results/`. Run `python code/rule_check.py OUT.json` or `python code/control_check.py OUT.json` (NumPy only, about 3 min each).
