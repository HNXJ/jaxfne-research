# Mechanism contest: handover of 2026-12-27

For the next agent. The state is in the row `MECHANISM-CONTEST-G3` of `manifests/todo.json`; this page only says how to pick it up.

## Where it stands

| Step | Result |
|---|---|
| G2, can the mechanism be found? | passed at the second run ([G2B_RESULT.md](G2B_RESULT.md)) |
| G3, first pilot with 12 agents | too easy, 11 of 12 right ([G3_RESULT.md](G3_RESULT.md)) |
| Harder tasks, first attempt | failed on false alarms ([G3B_RESULT.md](G3B_RESULT.md)) |
| Harder tasks, second attempt | passed all four criteria ([G3C_RESULT.md](G3C_RESULT.md)) |
| G3, second pilot | draft plan, reviewed, **not approved** ([G3D_SPEC.md](G3D_SPEC.md)) |
| G0, G1, G4, G5 | not started ([DESIGN.md](DESIGN.md), section 7) |

Nothing is running. All work is on `dev`.

## What waits for HN

Whether to run the second pilot: 12 agents, at most about 2.25 million tokens. HN was asked on 2026-12-27 and answered by asking for this handover; that is **not** a yes. No contest agent runs, and the range of 4 to 8 right does not change, without HN's word.

## If HN says yes

1. Freeze G3D_SPEC.md with HN's words and the date, close the row `MECHANISM-CONTEST-G3` and open one for the pilot.
2. Change the tools, failing tests first: `code/g3_tasks.py` (make the pairs with `adjust` of `code/g3b_match.py`, new text for the agents, no value of either input in the package), `code/g3_server.py` (`ext_i_hz` in `simulate`), `code/g3_score.py` (arm d: five networks fitted as in `code/g3c_solve.py`, with `results/g3c_rule.json`).
3. Review by someone other than the writer, then the steps of G3D_SPEC.md in order.

From the first pilot ([G3_RUN.md](G3_RUN.md)): `--cap` is not stored and has to be given at every restart, and the hash of the key is pushed first. Advice from the runs since: work from a copy of the committed tools, so that edits in the clone cannot reach a running job.

If HN says no, close the row with that decision; its acceptance (a reviewed plan with the solver check passed) is already met. Tasks of this kind and their solver stay usable.

## Without HN

G0 (oracle and constant answers reach the ceilings and floors) and G1 (attempts to win without the task) need no agents and no new data. They need criteria first and a row of their own. The light epochs of the open track stay unopened.

## Data and environment

- The simulated pairs are not in git. They are on the host vlix, analysis drive, `analysis/mechanism_contest`: `g2` (checksums in `results/g2_data_sha256.txt`) and `g3b_stage2` (`results/g3b_data_sha256.txt`; `train`, `test` and `test2` together, 1,720 + 600 pairs). Lost files can be simulated again from the seeds with `code/g3b_run.py`, about 20 GPU hours for `g3b_stage2` by the run logs, on a shared GPU; identical bytes are not guaranteed.
- All of these pairs, `test2` included, have been scored. None can serve as a test set again.
- Python 3.14.4, jax 0.10.2 (CUDA 12), numpy 2.4.6, scikit-learn 1.9.1, scipy 1.17.1, joblib 1.6.0; jaxfne 0.5.19 at `835f816a` on `PYTHONPATH`. Both exist on vlix as `~/.cache/w1/venv` and `~/.cache/w1/_jaxfne_w1`; that is a cache and may be cleared.
- Tests: `python -m pytest -q test_g3c_solve.py` and its neighbours in `code/`. They are not part of the project gate and have to be run by hand.
- A simulation of 400 circuits took about 2 GB of GPU memory; 3 GB were reserved; time per step hardly depends on the number of circuits, so batches should be large.
