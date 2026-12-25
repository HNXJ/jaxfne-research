"""MCP server over stdio with the two tools of gate G3, ``run`` and ``simulate``. Standard library JSON-RPC.

    PYTHONPATH=<jaxfne clone> python g3_server.py --folder TASK_FOLDER --state STATE_DIR --limit-s 2000 --seconds 2700 [--gpu-lock FILE]

``run`` executes in the sandbox of g3_sandbox.py. ``simulate`` runs outside it, in a worker process of its own that is killed at the
deadline. When standard input closes or a signal arrives, the running sandbox and worker are killed. STATE_DIR (outside the folder)
keeps the ledger of circuit-seconds and the deadline, set at the first start. Replies to the agent carry no paths and no traceback;
errors of the worker go to STATE_DIR/worker.log.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import g3_sandbox as sandbox

HERE = Path(__file__).resolve().parent
WARM_CHUNKS, CHUNK_S = 4, 0.25
MAX_CIRCUITS, MAX_CHUNKS, MAX_PA, MAX_CODE = 40, 400, 500.0, 100_000
RANGES = dict(w_ee=(0, 50), w_ei=(0, 50), w_ie=(0, 100), w_ii=(0, 100), b_pA=(0, 500), tau_i_ms=(1, 100), delay_ms=(0.1, 20),
              ext_hz=(0, 5000))

TOOLS = [
    dict(name="run", description="Run a Python script in a sandbox without network. The working directory holds the task files; "
         "files written there persist. numpy, scipy, scikit-learn and jax (CPU) are installed. Returns stdout and stderr, clipped "
         f"to {sandbox.OUTPUT_CHARS} characters each. A script that takes the directory past {sandbox.FOLDER_BYTES / 2 ** 30:.3g} GiB "
         f"or {sandbox.FOLDER_ENTRIES} files and folders is killed, and what it added is removed; an earlier file that it "
         "lengthened is cut back to its earlier length, and one that it renamed or removed stays gone.",
         inputSchema=dict(type="object", properties=dict(code=dict(type="string"), timeout_s=dict(type="number")), required=["code"],
                          additionalProperties=False)),
    dict(name="simulate", description="Simulate circuits of the model family on a GPU with fresh noise and write the spike counts "
         "to a file in the task folder. See README.md for the arguments and the cost in circuit-seconds. The limit of circuit-seconds "
         "covers this tool only.",
         inputSchema=dict(type="object", properties=dict(
             circuits=dict(type="array", minItems=1, maxItems=MAX_CIRCUITS, items=dict(type="object")),
             protocol=dict(type="array", minItems=1, maxItems=MAX_CHUNKS, items=dict(type="array", items=dict(type="number")))),
             required=["circuits"], additionalProperties=False)),
]


class Refused(Exception):
    """A call that the agent is told it may not make."""


class Ledger:
    """Circuit-seconds used and the deadline, in STATE_DIR, safe for threads and processes."""

    def __init__(self, state, limit_s: float, seconds: float):
        self.dir, self.limit, self.seconds = Path(state), limit_s, seconds
        self.dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _open(self):
        with open(self.dir / "lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.dir / "ledger.json"
            d = json.loads(path.read_text()) if path.exists() else dict(used_s=0.0, calls=0, deadline=time.time() + self.seconds)
            yield d
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(path)

    def left(self) -> float:
        with self._open() as d:
            return d["deadline"] - time.time()

    def reserve(self, cost: float) -> int:
        """Charge ``cost`` before the run; returns the number of the call. The charge stays if the run fails."""
        with self._open() as d:
            if d["used_s"] + cost > self.limit:
                raise Refused(f"simulation limit: {cost:g} circuit-seconds asked, {self.limit - d['used_s']:g} left")
            d["used_s"] += cost
            d["calls"] += 1
            return d["calls"]


def _number(x, lo, hi, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        raise Refused(f"{what} must be a number from {lo:g} to {hi:g}")
    return float(x)


def check_request(args: dict, centre: dict) -> tuple[list[dict], list[list[float]] | None]:
    """Validated circuits (all parameters filled in) and protocol."""
    if not isinstance(args, dict) or set(args) - {"circuits", "protocol"}:
        raise Refused("arguments are `circuits` and, optionally, `protocol`")
    circuits, protocol = args.get("circuits"), args.get("protocol")
    if not isinstance(circuits, list) or not 1 <= len(circuits) <= MAX_CIRCUITS:
        raise Refused(f"`circuits` must be a list of 1 to {MAX_CIRCUITS} objects")
    out = []
    for c in circuits:
        if not isinstance(c, dict) or set(c) - set(RANGES) - {"wiring_seed"}:
            raise Refused(f"a circuit has only the keys {', '.join(RANGES)} and wiring_seed")
        p = {k: _number(c.get(k, centre[k]), *r, k) for k, r in RANGES.items()}
        seed = c.get("wiring_seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
            raise Refused("wiring_seed must be an integer from 0 to 2^32 - 1")
        out.append(dict(p, wiring_seed=seed))
    if protocol is not None:
        if not isinstance(protocol, list) or not 1 <= len(protocol) <= MAX_CHUNKS or any(not isinstance(p, list) or len(p) != 2 for p in protocol):
            raise Refused(f"`protocol` must be a list of 1 to {MAX_CHUNKS} pairs [pA_E, pA_I]")
        protocol = [[_number(v, -MAX_PA, MAX_PA, "current") for v in p] for p in protocol]
    return out, protocol


class Server:
    def __init__(self, folder, state, limit_s, seconds, gpu_lock=None):
        self.folder = Path(folder).resolve()
        self.ledger = Ledger(state, limit_s, seconds)
        self.ledger.left()  # the deadline starts now
        self.sandbox_lock = threading.Lock()
        self.turn_lock = threading.Lock()
        self.stop = threading.Event()  # set when the client is gone or a signal arrived: kill what runs, start nothing more
        self.write_lock, self.written = threading.Lock(), set()  # the files that `simulate` wrote during the running script
        self.gpu_lock = Path(gpu_lock) if gpu_lock else self.ledger.dir / "gpu.lock"
        # Only the worker may use the GPU: a jax that the server itself loads must not take its memory.
        self.worker_env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
        os.environ["JAX_PLATFORMS"] = "cpu"

    def _left(self) -> float:
        if self.stop.is_set():
            raise Refused("the session is ending")
        left = self.ledger.left()
        if left <= 0:
            raise Refused("the deadline has passed")
        return left

    @contextmanager
    def _gpu_turn(self):
        """One simulation at a time over all servers that share the lock file: side by side on one GPU they take several times longer
        in total. Turns go in order of arrival, and each server has at most one call waiting or running, so that no agent can take
        turn after turn. A waiting call holds a locked ticket in ``<lock>.queue``. Waiting counts against the deadline."""
        queue = Path(f"{self.gpu_lock}.queue")
        queue.mkdir(exist_ok=True)
        with self.turn_lock, open(self.gpu_lock, "a") as gpu:
            name = f"{time.time_ns():020d}-{secrets.token_hex(4)}"
            with open(queue / f".{name}", "w") as ticket:
                fcntl.flock(ticket, fcntl.LOCK_EX)  # locked before it has its name, so that nobody takes it for a dead one
                (queue / f".{name}").rename(queue / name)
                try:
                    while not (self._first(queue, name) and self._lock(gpu)):
                        self._left()
                        time.sleep(0.2)
                    yield
                finally:
                    (queue / name).unlink(missing_ok=True)

    @staticmethod
    def _lock(fh) -> bool:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _first(self, queue: Path, name: str) -> bool:
        """Is no living call ahead of ``name``? Tickets that nobody holds any more are removed."""
        for other in sorted(p.name for p in queue.iterdir()):
            if other.startswith("."):
                continue
            if other >= name:
                return True
            try:
                with open(queue / other) as fh:
                    if not self._lock(fh):
                        return False
                    (queue / other).unlink(missing_ok=True)
            except FileNotFoundError:
                pass
        return True

    def tool_run(self, args: dict) -> str:
        if not isinstance(args, dict) or set(args) - {"code", "timeout_s"} or not isinstance(args.get("code"), str) or len(args["code"]) > MAX_CODE:
            raise Refused(f"arguments are `code`, a string of at most {MAX_CODE} characters, and optionally `timeout_s`")
        timeout = _number(args.get("timeout_s", 600), 1, 3600, "timeout_s")
        self._left()
        with self.sandbox_lock:  # one sandbox at a time: its CPU and memory limits are those of the run
            self.written.clear()
            r = sandbox.run(args["code"], self.folder, timeout_s=min(timeout, self._left()), stop=self.stop, keep=self.written,
                            lock=self.write_lock)
        if r["returncode"] is None:
            raise Refused(f"not started: {r['disk']}")
        note = "\n[killed at the time limit]" if r["timed_out"] else ""
        if r["disk"]:
            note += f"\n[{r['disk']}]"
        return f"exit code {r['returncode']}{note}\n--- stdout ---\n{r['stdout']}\n--- stderr ---\n{r['stderr']}"

    def tool_simulate(self, args: dict) -> str:
        from g2_run import BASE, PROTOCOL, WARM  # imports jax; kept out of the module for a fast start

        assert WARM == WARM_CHUNKS
        circuits, protocol = check_request(args, BASE)
        protocol = protocol or [list(p) for p in PROTOCOL[WARM:]]
        self._left()
        full = sandbox.over_limit(self.folder)
        if full:
            raise Refused(f"not simulated, nothing charged: {full}")
        cost = len(circuits) * (WARM_CHUNKS + len(protocol)) * CHUNK_S
        number = self.ledger.reserve(cost)
        name = f"sim_{number:03d}.npz"
        with self._gpu_turn(), tempfile.TemporaryDirectory(dir=self.ledger.dir) as tmp:
            request, result = Path(tmp) / "request.json", Path(tmp) / "counts.npz"
            request.write_text(json.dumps(dict(circuits=circuits, protocol=protocol)))
            out = self._work([sys.executable, str(HERE / "g3_server.py"), "--worker", str(request), str(result)], tmp)
            rates = json.loads(out.splitlines()[-1])
            k, path = 1, self.folder / name
            while path.is_file() and not path.is_symlink():  # an earlier session's file stays; the folder of the revision has some
                k += 1
                name = f"sim_{number:03d}_{k}.npz"
                path = self.folder / name
            try:
                with self.write_lock:
                    self.written.add(name)
                    sandbox.write_file(self.folder, name, result.read_bytes())
            except OSError:
                raise Refused(f"cannot write {name}: something else is in its place") from None
        return (f"wrote {name}: counts {rates['shape']}; mean rate per circuit E {rates['E']}, I {rates['I']} spikes/s. "
                f"Charged {cost:g} circuit-seconds, {self.ledger.limit - self._used():g} left; {max(0, self.ledger.left()):.0f} s of time left.")

    def _work(self, command: list[str], cwd: str) -> str:
        """Run a worker to its end, the deadline or the end of the session; returns what it printed."""
        end = time.monotonic() + self._left()
        with subprocess.Popen(command, cwd=cwd, env=self.worker_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
            try:
                while True:
                    try:
                        out, err = p.communicate(timeout=max(0.0, min(sandbox.POLL_S, end - time.monotonic())))
                        break
                    except subprocess.TimeoutExpired:
                        if self.stop.is_set() or time.monotonic() >= end:
                            raise Refused("the simulation was stopped at the deadline") from None
            finally:
                p.kill()  # no effect on one that has ended
        if p.returncode:
            with open(self.ledger.dir / "worker.log", "a") as fh:
                fh.write(err)
            raise Refused("the simulation failed")
        return out

    def _used(self) -> float:
        with self.ledger._open() as d:
            return d["used_s"]

    def reply(self, msg: dict) -> dict | None:
        method, ident = msg.get("method"), msg.get("id")
        if ident is None:
            return None
        head = dict(jsonrpc="2.0", id=ident)
        params = msg.get("params") or {}
        if method == "initialize":
            return head | dict(result=dict(protocolVersion=params.get("protocolVersion", "2025-06-18"), capabilities=dict(tools={}),
                                           serverInfo=dict(name="sim", version="1")))
        if method == "ping":
            return head | dict(result={})
        if method == "tools/list":
            return head | dict(result=dict(tools=TOOLS))
        if method != "tools/call":
            return head | dict(error=dict(code=-32601, message="method not found"))
        tool = dict(run=self.tool_run, simulate=self.tool_simulate).get(params.get("name"))
        error = True
        try:
            if tool is None:
                raise Refused("there is no such tool")
            text, error = tool(params.get("arguments") or {}), False
        except Refused as e:
            text = str(e)
        except Exception as e:  # no traceback to the agent: it would show paths
            print(repr(e), file=sys.stderr, flush=True)
            text = f"the call failed ({type(e).__name__})"
        return head | dict(result=dict(content=[dict(type="text", text=text)], isError=error))

    def serve(self, stdin=sys.stdin, stdout=sys.stdout):
        lock, threads = threading.Lock(), []

        def answer(msg):
            r = self.reply(msg)
            if r is not None:
                with lock, contextlib.suppress(BrokenPipeError):  # the client may be gone
                    stdout.write(json.dumps(r) + "\n")
                    stdout.flush()

        try:
            self._read(stdin, stdout, lock, threads, answer)
        finally:
            self.stop.set()
            for t in threads:
                t.join()

    def _read(self, stdin, stdout, lock, threads, answer):
        for line in stdin:
            try:
                msg = json.loads(line)
                assert isinstance(msg, dict)
            except (ValueError, AssertionError):
                continue
            except RecursionError:  # nested too deeply to read; answered if its id ends the line, so that the client does not wait
                ident = re.search(r'"id"\s*:\s*(\d+)\s*\}\s*$', line)
                if ident:
                    with lock:
                        error = dict(code=-32600, message="the message is nested too deeply")
                        stdout.write(json.dumps(dict(jsonrpc="2.0", id=int(ident[1]), error=error)) + "\n")
                        stdout.flush()
                continue
            t = threading.Thread(target=answer, args=(msg,))
            t.start()
            threads.append(t)


def worker(request: Path, result: Path) -> None:
    """One simulation: fresh noise from 128 random bits, counts without the warm-up chunks."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # die with the server
    import secrets

    import numpy as np
    from circuits import OBS_E
    from g3_tasks import noise_key, run_with_key

    r = json.loads(request.read_text())
    protocol = [(0.0, 0.0)] * WARM_CHUNKS + [tuple(p) for p in r["protocol"]]
    x = run_with_key(r["circuits"], protocol, noise_key(secrets.randbits(128)))[:, WARM_CHUNKS:]
    np.savez_compressed(result, counts=x)
    rate = 1e3 * x.mean((1, 2))
    print(json.dumps(dict(shape=list(x.shape), E=rate[:, :OBS_E].mean(1).round(2).tolist(), I=rate[:, OBS_E:].mean(1).round(2).tolist())))


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--limit-s", type=float, required=True, help="circuit-seconds")
    ap.add_argument("--seconds", type=float, required=True, help="wall time from the first start")
    ap.add_argument("--gpu-lock", help="file shared by the servers that share a GPU (default: in --state)")
    a = ap.parse_args()
    if Path(a.state).resolve().is_relative_to(Path(a.folder).resolve()):
        ap.error("the state directory must be outside the folder")
    server = Server(a.folder, a.state, a.limit_s, a.seconds, a.gpu_lock)

    def end(number, _frame):
        if not server.stop.is_set():  # once: a second signal must not cut the clean-up short
            server.stop.set()
            raise SystemExit(128 + number)

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, end)
    server.serve()


if __name__ == "__main__":
    main()
