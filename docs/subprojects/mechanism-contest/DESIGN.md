# Mechanism contest: what changed in this circuit?

Status: draft 2, 2026-12-23, after three independent critiques of draft 1 (section 9). No contest has been run. The first pilot of gate G3 found the tasks too easy ([G3_RESULT.md](G3_RESULT.md)). Harder tasks failed their check with solvers at first ([G3B_RESULT.md](G3B_RESULT.md)) and passed it at the second attempt ([G3C_RESULT.md](G3C_RESULT.md)). None opens before the gates in section 7 pass and the owner opens it. To pick the work up: [HANDOVER.md](HANDOVER.md).

## 1. Two questions, two tracks

1. **Method (track A).** Which AI workflow finds a hidden mechanism more often at the same cost? Closed, isolated runs on simulated circuits with a known answer.
2. **Science (track B).** Which circuit mechanisms predict how recorded cells respond to a perturbation that the model was not shown? Open ledger, public recordings.

No statement about workflows is drawn from track B. In JDNA contest 1 everything was public, entries copied each other, and the order said little about the contestants.

## 2. From replication to discovery

    replicated model -> hidden circuits with known truth -> track A -> track B on recordings -> test by a third party

A replicated paper model supplies a circuit whose behaviour was checked against print. Changing one mechanism in it gives a task whose answer is known. A workflow enters track B only after it did better than the best constant answer in track A.

| Class of replication | Requirement |
|---|---|
| Full | Every panel of the paper's inventory passes through the jaxfne library, criteria fixed before the runs, at least five seeds where the model is random, no departure from the paper |
| Conditional | The named claims pass under listed conditions. Each condition states what the paper leaves open or what was changed, the value used and why, and has a sensitivity run over the plausible range that says which claims depend on it |
| Not reproduced | A faithful run disagrees; the disagreement and its size stay in the record |
| Open | Not run, run without criteria fixed beforehand, or a condition without a sensitivity run |

## 3. The task (stage S)

The contestant gets recordings of **one circuit in two states**, before and after one hidden change: spikes of 100 excitatory and 25 inhibitory cells of 400, at rest and while a current is stepped into the excitatory or the
inhibitory cells. The question is what changed. The pairing matters: circuits differ from each other by more than the hidden change, as animals do, and the unchanged state shows how.

**Candidates**: excitation onto excitatory cells, excitation onto inhibitory cells, inhibition onto excitatory cells, inhibition onto inhibitory cells, spike-frequency adaptation, inhibitory time constant, and no
change. The conduction delay was a seventh candidate until the first run of gate G2 showed that its change is hard to tell from no change. Each goes up or down by a size drawn from a continuous range. All other parameters are jittered from circuit to circuit and are not told. Candidates that gate G2 cannot separate are merged before the contest opens. "Not
identifiable" is no answer option: probabilities already say it, and the option can be farmed.

**Answer**, per task: a probability for each candidate; an interval for the size of the change *for each candidate* (the one of the true candidate is scored); a prediction of the response to an intervention of a kind that the
contestant could not run (both classes at once), revealed after its budget is spent.

| Score | Rule | Floor | Ceiling |
|---|---|---|---|
| Mechanism (primary) | Brier score | best constant answer, given the published class frequencies | 0; the solver of G2 is a reference that can be beaten |
| Size | interval score at 80 %, divided by that of the prior interval; not scored for "no change" | 1 | 0; reference as above |
| Prediction | squared error of a frozen list of statistics, each divided by its variance between repeats, with a minimum variance | the response of the unchanged state | the mean of many repeats of the true circuit |

Missing, late or invalid answers get the worst Brier score, 2, and for size and prediction twice the floor. Their number is reported for each arm.

**Leaks.** Wiring and noise get independent 128-bit secrets, and every call new noise, so that no candidate can be replayed until it matches. Tasks are drawn independently, files are canonical, replies take a fixed time, and the
referee runs under another user behind an interface. Names are neutral.

## 4. Track A: comparing workflows

- **Arms**: (a) one writer; (b) writer and critic; (c) writer, critic, rebuttal and fresh check; (d) the reference solver of G2, which contains no language model. (d) shows whether agents add anything.
- **Same budget for all**: model, tools, tokens, simulator seconds, interventions and wall time, each with a hard cap. One spending limit covers the whole contest, including retries and calls of unknown cost.
- **Unit**: the task. Repeats of one task are averaged; each arm sees every task.
- **Primary contrast**: (b) against (a), Brier score, paired and two-sided. The others are exploratory and corrected.
- **Size of the contest**: the smallest difference worth detecting and the margin for "no relevant difference" are written down first. The pilot runs arms (a) *and* (b), because the number of tasks depends on the spread of their difference:
  about 15 tasks for 0.8 of that spread, 34 for 0.5 (80 % power, two-sided 5 %). In terms of right answers, if the arms differ on about 30 % of the tasks, 34 tasks show a gain of 25 percentage points; a gain of 10 points needs about 230.
- **What to expect**: nothing is assumed. More agents cost more, and (d) and the equal budgets are there to show whether that pays.
- **Isolation**: no network, no shared folder, no memory between runs. Full logs. No run is scored by its own claim.
- **Difficulty**: pilot tasks are discarded. The family is accepted if arm (a) ranks the right candidate first in 30 to 70 % of them.
- **Reach**: one model and one family of circuits. The result says nothing about AI workflows in general.

## 5. Track B: a perturbation that the model never saw

**Data.** Global/local oddball recordings in mouse visual cortex (DANDI 000253, marked CC-BY-4.0 there; the terms of the source are checked before opening), one session per mouse, 13 usable mice. The mice carry a light-gated channel in one class of inhibitory cells, SST in some and PV in others, and each session ends
with trials in which light activates that class. These trials were recorded to identify cells. They are also a causal test: a circuit that explains the visual responses should predict what the *other* cells do when one inhibitory class is driven.

**Rule.** Fit a circuit to each mouse without its light trials. Predict the change in rate of the untagged putative excitatory and inhibitory cells during the light, by class and by time. The strength of the light is one free number per mouse, fitted on
the tagged cells only.

**What was already looked at.** All 13 mice were analysed before in `jnwb` (context effects of the paradigm; none survived correction). The light trials do not appear in that analysis (keyword search of its scripts, 2026-12-23). Before opening, a table states for each mouse and
target what has been computed. The files are public, so entrants can read the light trials; the claim is "not used", backed by logs in the sandbox, and it is weaker than "blind".

**An entry counts** when, over the test mice, with corrected confidence intervals of paired differences, it predicts the light response better than

1. no change, and the mean response of the development mice;
2. a frozen regression without mechanism that sees the same epochs of the same mouse;
3. the same circuit without the claimed mechanism, *refitted with the same budget*;
4. at least one rival mechanism, refitted likewise.

**Test once.** Four mice (two of each line) are for development and checks of light artefacts. The ledger shows development scores only. Entries are frozen, each contestant names at most one, and the nine test mice are scored once for all, with
correction over the entries. With nine mice, an exact sign-flip test cannot give a two-sided p below 0.004, so more than twelve entries could never succeed under Bonferroni correction. At most **six** entries are scored; then all nine mice must agree in sign and nearly in rank, and only large and consistent effects can be found. Parents are declared, and near copies are found by comparison with earlier entries.

**Third step.** An entry that counts writes a numerical prediction, with the values that would refute it and a rival that predicts otherwise. Somebody who neither entered nor organized tests it on data that nobody in the contest used. The macaque
recordings of the same paradigm (DANDI 001838, two animals) contain multi-unit activity from other areas during a task: they can show that a result generalizes, and a failure there refutes nothing. The best third step is a perturbation experiment.

A **finding** is a mechanism that survives all three steps and that passed a recovery test made for it: simulated circuits with the cell counts, epochs and light protocol of each mouse, the mechanism planted, and the same fit. G2 does not show this; its circuits are recorded far better than any mouse. A negative result with a clear table of what can and cannot be told apart is a result as well.

## 6. Data rules

- Only public recordings are used, in both tracks.
- Recordings that shaped an earlier model in this repository count as used.

## 7. Gates before opening

| Gate | Question | Passes when |
|---|---|---|
| G0 | Does the referee work? | Oracle answers reach the ceilings of section 3, the best constant answer reaches the floors |
| G1 | Can the score be won without the task? | Constant, class-frequency, replay, near-copy-intervention, silent, clock-locked and metadata-only entries stay at the floor; for track B also the development mean and an entry tuned on the test mice of a simulated data set |
| G2 | Can the mechanism be found at all? | Section 8 |
| G3 | Is the difficulty right? | Section 4 |
| G4 | Do the light trials carry a signal? | On the four development mice: tagged cells respond, untagged cells change reliably between halves of the trials, and the change is no artefact of the light |
| G5 | What does it cost? | Measured tokens, simulator hours and memory per run; the owner opens the contest with these numbers |

Also fixed: the criteria of a gate are published before its data exist; leaks are searched for directly, by training a classifier on the nominal labels of sham pairs and on the state before the change; cue times are random and trials without a cue are scored; no value is clipped before scoring; every criterion is tested on all final seeds; the final adds another circuit size; the hash of the referee is published before opening,
and the final seeds mix it with a public random number of a date named in advance.

## 8. Gate G2

A solver without a language model learns from simulated pairs and is tested on new ones: [G2_SPEC.md](G2_SPEC.md), written before the test. If it cannot tell the candidates apart, the task has no answer, and
the design changes before any agent is asked. In an exploratory analysis of a small rate circuit, stimulating and recording both cell classes helped, and two adaptation parameters were only identifiable as a product
([note](../../programme/NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED2_SYNTHESIS.md)). Adaptation is therefore one candidate here.

The [first run](G2_RESULT.md) failed: the change was named well, but unchanged circuits were too often called changed, nearly always as a change of the delay. The [second run](G2B_SPEC.md), without the delay, [passed](G2B_RESULT.md): 94 % right at size 1.4, 83 % at 1.2, and 1 false alarm in 120.

## 9. What draft 1 got wrong

- A model without information about the test mouse cannot do much better than the mean of the other mice (at most 12.5 % less squared error with seven development mice, if all mice vary equally). Now each mouse is fitted, and a held-out perturbation is predicted.
- An open board with test scores turns the test mice into development mice: with 100 independent empty entries, one passes a one-sided 2.5 % test by chance with 92 % probability.
- Removing a part from a fitted circuit almost always makes it worse. The reduced circuit is now refitted.
- "Not identifiable" could be farmed, simulator time was unlimited, and removing a connection was a special case of weakening it.
- A shuffled-label control cannot reveal a leak. G2 adds unchanged pairs and sham pairs, which have the layout and the labels of the test but no change.
