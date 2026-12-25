"""Tasks of gate G3 from 128-bit secrets (G3_SPEC.md).

    PYTHONPATH=<jaxfne clone> python g3_tasks.py secrets SECRETS_FILE [--tasks 12]     # new secrets, mode 0600, not shown
    PYTHONPATH=<jaxfne clone> python g3_tasks.py make SECRETS_FILE OUT_DIR KEY_FILE    # packages and key; prints the key's SHA-256

The secrets file has one line per task with three independent words of 32 hex digits: draw (answer, size, direction, parameters),
wiring, noise. The key file must be outside OUT_DIR and outside everything an agent can reach.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import types
from pathlib import Path

import circuits
import g3_sandbox as sandbox
import jax
import numpy as np
from g2_run import BASE, JITTER, MECHANISMS_2, PROTOCOL, REST, STEP_PA, TRIALS, WARM, changed, draw_base
from g3_score import SUM_TOL
from jaxfne.emitters_adex import ADEX_CELL_TYPE_DEFAULTS

ANSWERS = MECHANISMS_2
SIZE = (1.2, 1.4)
EPOCH = 946684800  # time stamp of every package file and folder


def new_secrets(path, tasks: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        for _ in range(tasks):
            fh.write(" ".join(secrets.token_hex(16) for _ in range(3)) + "\n")


def read_secrets(path) -> list[tuple[int, int, int]]:
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    words = [w for r in rows for w in r]
    if not rows or any(len(r) != 3 for r in rows) or any(len(w) != 32 for w in words) or len(set(words)) != len(words):
        raise ValueError("expected one line per task with three different words of 32 hex digits")
    return [tuple(int(w, 16) for w in r) for r in rows]


def noise_key(secret: int):
    """A jax key that depends on all 128 bits: the four 32-bit words are folded in one after another."""
    words = [np.uint32((secret >> shift) & 0xFFFFFFFF) for shift in (96, 64, 32, 0)]
    key = jax.random.PRNGKey(words[0])
    for w in words[1:]:
        key = jax.random.fold_in(key, w)
    return key


def run_with_key(runs, protocol, key) -> np.ndarray:
    """``circuits.run_batch`` with a key in place of its 32-bit seed. circuits.py builds its key from the seed by one call of
    ``jax.random.PRNGKey``; for the duration of this call its name ``jax`` is replaced by one that returns ``key`` there.
    Not safe for threads."""
    original = circuits.jax
    circuits.jax = types.SimpleNamespace(jit=original.jit, random=types.SimpleNamespace(PRNGKey=lambda _: key))
    try:
        return circuits.run_batch(runs, protocol, noise_seed=0)
    finally:
        circuits.jax = original


def draw_task(draw: int, wiring: int):
    """(answer, log factor, parameters of state A, of state B)."""
    rng = np.random.default_rng(draw)
    answer = ANSWERS[rng.integers(len(ANSWERS))]
    lf = 0.0 if answer == "none" else float(rng.choice([-1, 1]) * rng.uniform(np.log(SIZE[0]), np.log(SIZE[1])))
    a = dict(draw_base(rng), wiring_seed=wiring)
    return answer, lf, a, changed(a, answer, lf)


def readme() -> str:
    centre = ", ".join(f"{k} = {v:g}" for k, v in BASE.items())
    names = ", ".join(f"`{m}`" for m in ANSWERS)
    example = json.dumps(dict(probabilities={m: round(1 / 7, 4) for m in ANSWERS[:2]} | {"...": "all seven"},
                              intervals={ANSWERS[1]: [0.75, 0.83], "...": "the six changes"}, evidence="at most 300 words"))
    e, i = ADEX_CELL_TYPE_DEFAULTS["E"], ADEX_CELL_TYPE_DEFAULTS["PV"]  # the two cell types of circuits.py
    return f"""# Two states of one circuit

`state_A.npy` and `state_B.npy` are spike counts of the same simulated circuit in two states. Either nothing differs between the
states except the noise, or exactly one parameter was multiplied or divided by a factor between {SIZE[0]} and {SIZE[1]}. Which one?

Each of the {len(ANSWERS)} answers was drawn with equal probability; the factor of a change is log-uniform between {SIZE[0]} and
{SIZE[1]}, up or down with equal probability.

## Data

uint8 array `[chunk, ms, cell]`: chunks of {circuits.CHUNK_MS:g} ms, 1 ms bins, {circuits.OBS_E} recorded excitatory cells followed by
{circuits.OBS_I} recorded inhibitory cells (the same cells in both states). `protocol.json` lists the current into all excitatory and all
inhibitory cells, [pA_E, pA_I], in every chunk: {REST} chunks of rest, then {TRIALS} trials of four chunks ({STEP_PA:g} pA into E, pause,
{STEP_PA:g} pA into I, pause). One second without current was simulated before the first chunk and is not included.

## Model family

{circuits.N_E} excitatory (E) and {circuits.N_I} inhibitory (I) adaptive exponential integrate-and-fire cells. Every ordered pair of
different cells is connected with probability {circuits.P_CONN}. Conductance synapses with exponential decay: excitatory reversal 0 mV,
decay {circuits.TAU_E_MS:g} ms; inhibitory reversal -80 mV, decay `tau_i_ms`. Every cell gets its own Poisson input of rate `ext_hz`
with weight 1 nS. Spike-triggered adaptation `b_pA` acts on E cells only. The delay of a connection is `delay_ms` times a number drawn
uniformly between 0.5 and 1.5. Weights in nS: `w_ee` (E to E), `w_ei` (E to I), `w_ie` (I to E), `w_ii` (I to I). Time step 0.1 ms.

All other cell constants are fixed and equal in every circuit: C = {e["C_pF"]:g} pF, leak {e["gL_nS"]:g} nS, rest {e["EL_mV"]:g} mV,
threshold V_T = {e["VT_mV"]:g} mV, reset {e["Vreset_mV"]:g} mV, refractory period {e["Tref_ms"]:g} ms; slope factor {e["Delta_mV"]:g} mV in E
and {i["Delta_mV"]:g} mV in I cells; a spike is counted at V_T + 5 slope factors. E cells also have subthreshold adaptation a = {e["a_nS"]:g} nS
with a time constant of {e["tauw_ms"]:g} ms, which is also that of `b_pA`; I cells have no adaptation.

Centre values: {centre}. In every circuit each of these is drawn anew, uniformly within {JITTER:.0%} of its centre, and is not told.
The wiring is not told either. Both states have the same wiring and, apart from a possible change, the same parameters.

## Answers

In this order: {names}. `none` means no change; `delay_ms` is never the changed parameter.

## Answer format

Write `answer.json` in this folder: probabilities of the seven answers, adding up to 1 (within {SUM_TOL:g}); for each of the six changes an 80 % interval
[low, high] of its factor, value in state B divided by value in state A, assuming that this change is the true one (below 1 for a
decrease); and your evidence in at most 300 words.

    {example}

## Limits

The limits of a session are given in its instructions. A session that is still running at its time limit is stopped and counts as
late, whatever it has written. The limit of circuit-seconds covers `simulate` only: you may also simulate inside `run`, with your own
code, where its {sandbox.CPUS} CPUs and the remaining time are the limit.

## Tools

`run` executes Python in a sandbox whose working directory is this folder, without network. A script that takes the folder past
{sandbox.FOLDER_BYTES / 2 ** 30:.3g} GiB or {sandbox.FOLDER_ENTRIES} files and folders is killed, and what it added is removed.
An earlier file that it lengthened is cut back to its earlier length, and one that it renamed or removed stays gone: check
`answer.json` afterwards.
`simulate` runs circuits of this family with parameters of your choice, on fresh noise. Arguments: `circuits`, a list of 1 to 40
objects with any of {", ".join(f"`{k}`" for k in BASE)} (default: the centre value) and `wiring_seed` (an integer below 2^32 that you
choose, default 0; equal seeds give equal wiring); `protocol`, optional, a list of [pA_E, pA_I] per chunk (default: that of the data).
It writes a file `sim_NNN.npz` here with `counts`, uint8 `[circuit, chunk, ms, cell]`, cells as above. A call costs
circuits x (4 + chunks) x 0.25 circuit-seconds (the warm-up is charged and not returned). A call with the protocol of the data takes
about a minute, several when it has to wait for the GPU, and its wall time grows with the number of chunks much more than with the
number of circuits: put many circuits into one call.
"""


def _array(x) -> bytes:
    b = io.BytesIO()
    np.save(b, x)
    return b.getvalue()


def make(secrets_path, out, key_path, protocol=PROTOCOL, warm=WARM) -> str:
    """Write one package folder per line of the secrets file and the key; returns and prints the key's SHA-256."""
    out, key_path = Path(out).resolve(), Path(key_path).resolve()
    if out.exists() or key_path.exists():
        raise SystemExit("the output folder or the key exists already")
    if key_path.is_relative_to(out):
        raise SystemExit("the key must not be inside the output folder")
    rows = read_secrets(secrets_path)
    out.mkdir(parents=True)
    text, proto = readme(), json.dumps(dict(chunk_ms=circuits.CHUNK_MS, bin_ms=1, chunks=[list(p) for p in protocol[warm:]])) + "\n"
    key = {}
    for i, (draw, wiring, noise) in enumerate(rows, 1):
        name = f"task_{i:02d}"
        answer, lf, a, b = draw_task(draw, wiring)
        x = run_with_key([a, b], protocol, noise_key(noise))[:, warm:]
        folder = out / name
        folder.mkdir()
        files = {"state_A.npy": _array(x[0]), "state_B.npy": _array(x[1]), "protocol.json": proto.encode(), "README.md": text.encode()}
        for fname, data in files.items():
            (folder / fname).write_bytes(data)
            os.utime(folder / fname, (EPOCH, EPOCH))
        os.utime(folder, (EPOCH, EPOCH))
        key[name] = dict(answer=answer, log_factor=lf, state_A=a, state_B=b,
                         secrets=dict(draw=f"{draw:032x}", wiring=f"{wiring:032x}", noise=f"{noise:032x}"),
                         counts_sha256=[hashlib.sha256(files[f"state_{s}.npy"]).hexdigest() for s in "AB"])
    data = (json.dumps(dict(backend=jax.default_backend(), tasks=key), indent=1) + "\n").encode()
    with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as fh:
        fh.write(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"{len(rows)} tasks; key SHA-256 {digest}", flush=True)
    return digest


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("secrets")
    s.add_argument("path", type=Path)
    s.add_argument("--tasks", type=int, default=12)
    m = sub.add_parser("make")
    for name in ("secrets", "out", "key"):
        m.add_argument(name, type=Path)
    a = ap.parse_args()
    if a.what == "secrets":
        new_secrets(a.path, a.tasks)
    else:
        make(a.secrets, a.out, a.key)


if __name__ == "__main__":
    main()
