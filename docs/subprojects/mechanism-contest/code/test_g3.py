"""Checks of the tools of gate G3. No language model is started: the launcher is driven with a fake program.

    PYTHONPATH=<jaxfne clone> python -m pytest -q test_g3.py        # in a virtual environment; needs bwrap and systemd-run

All secrets here are throwaway.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import circuits as c
import g3_launch as gl
import g3_sandbox as sb
import g3_score as gs
import g3_server as sv
import g3_tasks as gt
import numpy as np
import pytest
from g2_run import MECHANISMS_2

HERE = Path(__file__).resolve().parent
SHORT = [(0.0, 0.0)] * 3


def secrets_file(path, n=2, tag="throwaway"):
    words = [[hashlib.sha256(f"{tag}{i}{j}".encode()).hexdigest()[:32] for j in range(3)] for i in range(n)]
    path.write_text("".join(" ".join(w) + "\n" for w in words))
    return path


def answer(**p):
    probs = {m: 0.0 for m in gs.ANSWERS}
    probs.update(p or {"none": 1.0})
    return json.dumps(dict(probabilities=probs, intervals={m: [0.8, 1.2] for m in gs.ANSWERS[1:]}, evidence="few words"))


# --- tasks ---

def test_new_secrets_are_private_and_bad_files_are_refused(tmp_path):
    p = tmp_path / "s"
    gt.new_secrets(p, 3)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    words = [w for line in gt.read_secrets(p) for w in line]
    assert len(words) == 9 == len(set(words))
    with pytest.raises(FileExistsError):
        gt.new_secrets(p, 3)
    for bad in ("abc def 123\n", ("0" * 32 + " ") * 3 + "\n", ""):
        (tmp_path / "bad").write_text(bad)
        with pytest.raises(ValueError):
            gt.read_secrets(tmp_path / "bad")


def test_draws_cover_the_seven_answers_and_the_size_range():
    rng = np.random.default_rng(0)
    draws = [gt.draw_task(int.from_bytes(rng.bytes(16), "little"), 2 ** 127 + i) for i in range(1400)]
    assert gs.ANSWERS == MECHANISMS_2 and len(gs.ANSWERS) == 7
    n = np.array([sum(d[0] == m for d in draws) for m in gs.ANSWERS])
    assert n.min() > 150 and n.max() < 250
    lf = np.array([d[1] for d in draws if d[0] != "none"])
    assert np.log(1.2) <= np.abs(lf).min() and np.abs(lf).max() <= np.log(1.4)
    assert 0.45 < (lf > 0).mean() < 0.55
    for i, (m, f, a, b) in enumerate(draws[:50]):
        assert a["wiring_seed"] == b["wiring_seed"] == 2 ** 127 + i
        assert {k for k in a if a[k] != b[k]} == (set() if m == "none" else {m})
        assert m != "none" or f == 0


def test_noise_takes_all_bits_and_circuits_is_unchanged():
    import jax

    runs = [dict(gt.BASE, wiring_seed=1)]
    original = c.jax
    plain = c.run_batch(runs, SHORT, 7)
    assert np.array_equal(plain, gt.run_with_key(runs, SHORT, jax.random.PRNGKey(7)))
    assert c.jax is original
    base = 123456789
    x = [gt.run_with_key(runs, SHORT, gt.noise_key(base + (bit << shift))) for bit, shift in ((0, 0), (1, 32), (1, 64), (1, 127))]
    for other in x[1:]:
        assert not np.array_equal(x[0], other)
    assert np.array_equal(x[0], gt.run_with_key(runs, SHORT, gt.noise_key(base)))


def test_packages_are_neutral_and_the_key_is_hashed(tmp_path, capsys):
    secrets = secrets_file(tmp_path / "secrets")
    out, key = tmp_path / "out", tmp_path / "key.json"
    digest = gt.make(secrets, out, key, protocol=SHORT, warm=1)
    assert digest == hashlib.sha256(key.read_bytes()).hexdigest()
    assert digest in capsys.readouterr().out
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    tasks = sorted(out.iterdir())
    assert [t.name for t in tasks] == ["task_01", "task_02"]
    for t in tasks:
        assert sorted(f.name for f in t.iterdir()) == ["README.md", "protocol.json", "state_A.npy", "state_B.npy"]
        assert {f.stat().st_mtime for f in (t, *t.iterdir())} == {gt.EPOCH}
        assert np.load(t / "state_A.npy").shape == (2, 250, 125)
    assert (tasks[0] / "README.md").read_bytes() == (tasks[1] / "README.md").read_bytes()
    text = (tasks[0] / "README.md").read_text().lower()
    assert all(m.lower() in text for m in gs.ANSWERS)
    assert not any(w in text for w in ("contest", "solver", "brier", "gate g", "jomission", "jaxfne-research"))
    # what an interval and a probability need: how the answer was drawn, the fixed cell constants and the accepted sum
    assert all(w in text for w in ("drawn with equal probability", "log-uniform", "up or down with equal probability",
                                   "a = 4 ns", "500 ms", "2 mv", "0.5 mv", "within 0.001", "2 gib"))
    flat = " ".join(text.split())
    assert "still running at its time limit is stopped and counts as late, whatever it has written" in flat
    assert "covers `simulate` only" in flat and "also simulate inside `run`" in flat
    assert "what it added is removed" in flat
    k = json.loads(key.read_text())["tasks"]["task_01"]
    assert k["answer"] in gs.ANSWERS and "noise" in k["secrets"]
    again = gt.make(secrets, tmp_path / "out2", tmp_path / "key2.json", protocol=SHORT, warm=1)
    assert again == digest
    with pytest.raises(SystemExit):
        gt.make(secrets, out, tmp_path / "key3.json", protocol=SHORT, warm=1)
    with pytest.raises(SystemExit):
        gt.make(secrets, tmp_path / "out3", tmp_path / "out3" / "key.json", protocol=SHORT, warm=1)


def test_size_of_a_change_is_log_uniform():
    lf = np.array([gt.draw_task(i, 1)[1] for i in range(50_000)])
    u = np.sort((np.abs(lf[lf != 0]) - np.log(1.2)) / np.log(1.4 / 1.2))
    # a size that is uniform instead of its logarithm is 0.019 away
    assert np.abs(u - np.arange(1, u.size + 1) / u.size).max() < 0.01


def test_package_states_are_the_circuits_of_the_key_with_its_noise(tmp_path):
    protocol = [(0.0, 0.0), (150.0, 0.0), (0.0, -40.0)]
    gt.make(secrets_file(tmp_path / "secrets"), tmp_path / "out", tmp_path / "key.json", protocol=protocol, warm=1)
    for name, k in json.loads((tmp_path / "key.json").read_text())["tasks"].items():
        x = gt.run_with_key([k["state_A"], k["state_B"]], protocol, gt.noise_key(int(k["secrets"]["noise"], 16)))[:, 1:]
        for state, counts in zip("AB", x):
            assert np.array_equal(np.load(tmp_path / "out" / name / f"state_{state}.npy"), counts)


def test_arm_d_names_the_answers_in_their_order(tmp_path, monkeypatch):
    """Synthetic training data in place of that of G2, which is not in the repository: feature k marks class k."""
    import features
    import g2_solve

    n = len(gs.ANSWERS)
    y = np.repeat(np.arange(n), 40)
    lf = np.where(np.arange(y.size) % 2, 0.2, -0.2) * (y > 0)
    X = np.eye(n)[y] * 8 + np.random.default_rng(0).normal(size=(y.size, n))
    names = [f"f{i}" for i in range(n)]
    monkeypatch.setattr(g2_solve, "load", lambda *_: (names, X, y, lf, np.arange(y.size)))
    monkeypatch.setattr(g2_solve, "check_complete", lambda *_: None)
    monkeypatch.setattr(features, "pair_features", lambda a, b, rest: (names, np.eye(n)[int(a)] * 8))
    for i in range(n):
        (tmp_path / f"task_{i:02d}").mkdir()
        for state in "AB":
            np.save(tmp_path / f"task_{i:02d}" / f"state_{state}.npy", i)
    out = gs.arm_d("unused", tmp_path)
    for i, m in enumerate(gs.ANSWERS):
        p = out[f"task_{i:02d}"]["probabilities"]
        assert max(p, key=p.get) == m, p


# --- sandbox ---

PROBE = """
import json, os, socket, sys
def tried(f):
    try:
        f(); return True
    except Exception:
        return False
def nonempty(p):
    if not os.listdir(p): raise OSError
out = dict(
    package=tried(lambda: open("data.txt").read()),
    key=tried(lambda: open({key!r}).read()),
    mnt=tried(lambda: nonempty("/mnt")),
    home=tried(lambda: nonempty({home!r})),
    code=tried(lambda: open({code!r}).read()),
    net=tried(lambda: socket.create_connection(("127.0.0.1", {port}), 2)),
    env="G3_PROBE_VAR" in os.environ,
    write_env=tried(lambda: open(os.path.join(sys.prefix, "planted"), "w")),
    write_root=tried(lambda: open("/planted", "w")),
)
import numpy, jax, scipy, sklearn
print(json.dumps(out))
"""


def test_sandbox_reads_the_package_and_nothing_else(tmp_path, monkeypatch):
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "data.txt").write_text("counts")
    (tmp_path / "key.json").write_text("{}")
    monkeypatch.setenv("G3_PROBE_VAR", "1")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(8)
        probe = PROBE.format(key=str(tmp_path / "key.json"), home=str(Path.home()), code=str(HERE / "circuits.py"),
                             port=server.getsockname()[1])
        host = subprocess.run([sys.executable, "-"], input=probe.replace("write_env=tried", "write_env=False and tried")
                              .replace("write_root=tried", "write_root=False and tried"),
                              capture_output=True, text=True, cwd=tmp_path / "folder", env={**os.environ, "JAX_PLATFORMS": "cpu"})
        host = json.loads(host.stdout)
        inside = sb.run(probe, tmp_path / "folder", timeout_s=120)
    assert inside["returncode"] == 0, inside["stderr"]
    got = json.loads(inside["stdout"])
    # positive control: without the sandbox the same probe reaches every target
    assert all(host[k] for k in ("package", "key", "mnt", "home", "code", "net", "env"))
    assert got == dict(package=True, key=False, mnt=False, home=False, code=False, net=False, env=False, write_env=False, write_root=False)


LATE_WRITER = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3); open('late', 'w')"], start_new_session=True)
print("started", flush=True)
time.sleep({sleep})
"""


@pytest.mark.parametrize("sleep, timeout", [(60, 2), (0, 30)])
def test_sandbox_kills_the_whole_tree(tmp_path, sleep, timeout):
    t = time.time()
    r = sb.run(LATE_WRITER.format(sleep=sleep), tmp_path, timeout_s=timeout)
    assert r["timed_out"] == bool(sleep) and "started" in r["stdout"] and time.time() - t < 15
    time.sleep(max(0, t + 6 - time.time()))
    assert not (tmp_path / "late").exists()


def test_sandbox_limits_memory_and_output(tmp_path):
    ok = sb.run("x = bytearray(50_000_000); print(len(x))", tmp_path, timeout_s=60, mem_gb=0.4)
    big = sb.run("x = bytearray(800_000_000); print(len(x))", tmp_path, timeout_s=60, mem_gb=0.4)
    assert ok["returncode"] == 0 and big["returncode"] != 0 and "800000000" not in big["stdout"]
    huge = sb.run("open('x', 'wb').truncate(10**9)", tmp_path, timeout_s=60)
    assert huge["returncode"] != 0 and not (tmp_path / "x").stat().st_size
    loud = sb.run("print('a' * 10**6); print('END')", tmp_path, timeout_s=60)
    assert len(loud["stdout"]) < sb.OUTPUT_CHARS + 200 and loud["stdout"].rstrip().endswith("END")


SNOOP = """
import glob, json
seen = []
for p in glob.glob("/proc/[0-9]*/environ") + glob.glob("/proc/[0-9]*/cmdline"):
    try:
        seen.append(open(p, "rb").read().decode(errors="replace"))
    except OSError:
        pass
print(json.dumps(seen))
"""


def test_no_process_in_the_sandbox_shows_the_environment_or_paths_of_the_caller(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "throwaway-marker-5150")
    r = sb.run(SNOOP, tmp_path, timeout_s=60)
    assert r["returncode"] == 0, r["stderr"]
    seen = json.loads(r["stdout"])
    assert len(seen)
    for hidden in ("throwaway-marker-5150", str(Path.home()), sys.prefix, str(tmp_path)):
        found = any(hidden in s for s in seen)  # not inside the assert: a failure must not print what was read
        assert not found, hidden


# the three keyring calls by number: add_key, request_key, keyctl
KEYS = """
import ctypes, json, platform
add, request, control = dict(x86_64=(248, 249, 250), aarch64=(217, 218, 219))[platform.machine()]
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def call(*a):
    ctypes.set_errno(0)
    return [libc.syscall(*[ctypes.c_long(x) if isinstance(x, int) else x for x in a]), ctypes.get_errno()]
out = dict(add=call(add, b"user", {name!r}, b"from-A", 6, {ring}), find=call(request, b"user", {name!r}, None, 0),
           id=call(control, 0, -3, 0))
try:
    out["listed"] = open("/proc/keys").read()
except OSError:
    out["listed"] = ""
print(json.dumps(out))
"""


def test_a_sandbox_cannot_use_the_keyrings(tmp_path):
    name = f"sandbox-test-{os.getpid()}-{time.time_ns()}".encode()
    control = subprocess.run([sys.executable, "-"], input=KEYS.format(name=name, ring=-2), capture_output=True, text=True)
    control = json.loads(control.stdout)
    assert control["add"][0] > 0 and control["find"][0] == control["add"][0]  # the numbers are right on this machine
    r = sb.run(KEYS.format(name=name, ring=-3), tmp_path, timeout_s=60)
    assert r["returncode"] == 0, r["stderr"]
    got = json.loads(r["stdout"])
    listed = bool(got.pop("listed"))
    if got["add"][0] > 0:  # it got through: take the key out of the session keyring again (keyctl 9 = unlink)
        control_nr = dict(x86_64=250, aarch64=219)[os.uname().machine]
        ctypes.CDLL(None).syscall(*[ctypes.c_long(x) for x in (control_nr, 9, got["add"][0], -3)])
    assert got["add"] == got["find"] == got["id"] == [-1, 1], got  # EPERM
    assert not listed


FILL = """
import os, time
for i in range({files}):
    with open(f"f{{i}}", "wb") as fh:
        fh.write(b"x" * {size})
    time.sleep({pause})
time.sleep(30)
"""


def test_the_task_folder_has_a_limit_on_size_and_number_of_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FOLDER_BYTES", 20 * 2 ** 20, raising=False)
    monkeypatch.setattr(sb, "FOLDER_ENTRIES", 200, raising=False)
    for name, script in (("big", FILL.format(files=100, size=2 ** 20, pause=0.05)),
                         ("many", FILL.format(files=100_000, size=1, pause=0.001)),
                         ("deep", "import os, time\nfor i in range(100):\n    os.mkdir('d'); os.chdir('d')\ntime.sleep(30)"),
                         ("shut", "import os, time\nos.mkdir('d'); os.chmod('d', 0); time.sleep(30)")):
        (tmp_path / name).mkdir()
        t = time.time()
        r = sb.run(script, tmp_path / name, timeout_s=60)
        assert r["disk"] and not r["timed_out"] and time.time() - t < 20, (name, r)
    for name in ("big", "many", "deep", "shut"):  # what the killed script added is gone
        assert not list((tmp_path / name).iterdir()), name
    # an over-full folder can still be cleaned: only growth is refused
    for i in range(30):
        (tmp_path / "big" / f"old{i}").write_bytes(b"x" * 2 ** 20)
    r = sb.run("import os\nfor f in os.listdir('.'):\n    os.remove(f)\nprint('clean')", tmp_path / "big", timeout_s=60)
    assert r["returncode"] == 0 and not r["disk"] and not list((tmp_path / "big").iterdir())


GROW = """
import os, time
os.makedirs('kept/new', exist_ok=True)
open('kept/new/f', 'w').write('x')
open('kept/notes', 'a').write('more')
open('data.bin', 'ab').write(b'y' * 10**6)
os.symlink('data.bin', 'link')
os.makedirs('a/b/c'); open('a/b/c/f', 'w').write('x')
for i in range(100):
    open(f'fill{i}', 'wb').write(b'x' * 2**20)
    time.sleep(0.05)
time.sleep(30)
"""


def contents(folder):
    return {str(p.relative_to(folder)): None if p.is_dir() else p.read_bytes() for p in folder.rglob("*")}


def test_two_filling_calls_in_a_row_do_not_ratchet_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FOLDER_BYTES", 20 * 2 ** 20)
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "notes").write_text("notes")
    (tmp_path / "data.bin").write_bytes(b"d" * 100)
    before = contents(tmp_path)
    for _ in range(2):
        r = sb.run(GROW, tmp_path, timeout_s=60)
        assert r["disk"] and "removed" in r["disk"] and not r["timed_out"], r
        assert contents(tmp_path) == before
    # the same for a script that ends by itself with the folder over its limit
    r = sb.run("open('x', 'wb').write(b'x' * (30 * 2**20))", tmp_path, timeout_s=60)
    assert r["disk"] and contents(tmp_path) == before
    # a folder shut by the script counts as over its limit: it is opened again and what was added goes
    r = sb.run("import os, time\nopen('kept/z', 'w').write('z')\nos.chmod('kept', 0); time.sleep(30)", tmp_path, timeout_s=60)
    assert r["disk"] and not r["timed_out"] and contents(tmp_path) == before
    # a script within the limits keeps what it wrote
    r = sb.run("open('y', 'w').write('y')", tmp_path, timeout_s=60)
    assert not r["disk"] and (tmp_path / "y").read_text() == "y"


def test_the_clean_up_names_what_it_cut_back_and_what_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FOLDER_BYTES", 20 * 2 ** 20)
    (tmp_path / "answer.json").write_text("short")
    (tmp_path / "notes.md").write_text("notes")
    (tmp_path / "same").write_text("same")
    r = sb.run("import os\nopen('answer.json', 'w').write('a longer answer')\nos.rename('notes.md', 'old.md')\n"
               "open('x', 'wb').write(b'x' * (30 * 2**20))", tmp_path, timeout_s=60)
    assert contents(tmp_path) == {"answer.json": b"a lon", "same": b"same"}
    said = r["disk"]
    assert "cut back to their earlier length: answer.json;" in said and "no longer there: notes.md;" in said, said
    assert "check answer.json" in said and "same" not in said.split("removed", 1)[1]
    flat = " ".join(gt.readme().split())
    for text in (flat, sv.TOOLS[0]["description"]):
        assert "cut back to its earlier length" in text and "renamed" in text


def test_a_file_that_the_server_writes_during_a_killed_script_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FOLDER_BYTES", 20 * 2 ** 20)
    keep, lock = set(), threading.Lock()

    def server_writes():
        end = time.time() + 30
        while not (tmp_path / "started").exists() and time.time() < end:
            time.sleep(0.05)
        with lock:
            keep.add("sim_001.npz")
            sb.write_file(tmp_path, "sim_001.npz", b"counts")

    t = threading.Thread(target=server_writes)
    t.start()
    script = ("import os, time\nopen('started', 'w')\nwhile not os.path.exists('sim_001.npz'): time.sleep(0.05)\n"
              "open('x', 'wb').write(b'x' * (30 * 2**20))")
    r = sb.run(script, tmp_path, timeout_s=60, keep=keep, lock=lock)
    t.join()
    assert r["disk"] and [p.name for p in tmp_path.iterdir()] == ["sim_001.npz"], r


def test_nothing_runs_on_a_nearly_full_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FREE_BYTES", 10 ** 18, raising=False)
    r = sb.run("open('x', 'w')", tmp_path, timeout_s=30)
    assert "disk" in r["disk"] and r["returncode"] is None and not (tmp_path / "x").exists()


def test_copying_a_folder_stops_at_a_depth(tmp_path):
    deep = tmp_path / "src" / Path(*["d"] * 60)
    deep.mkdir(parents=True)
    (deep / "f").write_text("x")
    (tmp_path / "src" / "d" / "kept").write_text("x")
    sb.copy_folder(tmp_path / "src", tmp_path / "dst")
    assert (tmp_path / "dst" / "d" / "kept").exists() and not (tmp_path / "dst" / Path(*["d"] * 60)).exists()


# --- server ---

def server_here(monkeypatch, *args):
    """A Server in this process, without its change of the environment outliving the test."""
    monkeypatch.setenv("JAX_PLATFORMS", os.environ.get("JAX_PLATFORMS", ""))
    if not os.environ["JAX_PLATFORMS"]:
        monkeypatch.delenv("JAX_PLATFORMS")
    return sv.Server(*args)


def test_simulate_runs_the_circuits_and_protocol_asked_for(tmp_path, monkeypatch):
    """With the noise secret fixed, the file holds exactly the counts of a direct run."""
    fixed = int("1234567890abcdef" * 2, 16)
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(f"import secrets\nsecrets.randbits = lambda k: {fixed}\n")
    (tmp_path / "f").mkdir()
    server = server_here(monkeypatch, tmp_path / "f", tmp_path / "s", 100.0, 600.0)
    server.worker_env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "hook"), os.environ["PYTHONPATH"]])
    circuits = [dict(w_ee=3.0, w_ei=5.0, w_ie=4.0, w_ii=20.0, b_pA=120.0, tau_i_ms=30.0, delay_ms=4.0, ext_hz=2000.0, wiring_seed=5),
                dict(wiring_seed=2 ** 31)]
    protocol = [[200.0, 0.0], [0.0, -60.0]]
    server.tool_simulate(dict(circuits=circuits, protocol=protocol))
    want = gt.run_with_key([dict(gt.BASE, **p) for p in circuits], [(0.0, 0.0)] * 4 + [tuple(p) for p in protocol], gt.noise_key(fixed))
    assert np.array_equal(np.load(tmp_path / "f" / "sim_001.npz")["counts"], want[:, 4:])


def test_simulate_is_refused_while_the_folder_is_over_its_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FOLDER_BYTES", 2 ** 20, raising=False)
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "big").write_bytes(b"x" * 2 ** 21)
    server = server_here(monkeypatch, tmp_path / "f", tmp_path / "s", 100.0, 600.0)
    with pytest.raises(sv.Refused, match="folder"):
        server.tool_simulate(dict(circuits=[{}], protocol=[[0, 0]]))
    assert used(tmp_path / "s") == 0
    assert "folder is over its limit" in server.tool_run(dict(code="open('more', 'wb').write(b'x' * 10**6); import time; time.sleep(30)"))


def test_a_deeply_nested_message_does_not_end_the_server(tmp_path):
    (tmp_path / "f").mkdir()
    deep = ('{"method":"tools/call","params":{"name":"simulate","arguments":{"circuits":' + "[" * 200_000 + "]" * 200_000
            + '}},"jsonrpc":"2.0","id":7}')
    p = subprocess.run([sys.executable, str(HERE / "g3_server.py"), "--folder", str(tmp_path / "f"), "--state", str(tmp_path / "s"),
                        "--limit-s", "10", "--seconds", "60"], input=deep + '\n{"jsonrpc":"2.0","id":8,"method":"ping"}\n',
                       capture_output=True, text=True, timeout=120)
    replies = {m["id"]: m for m in map(json.loads, p.stdout.splitlines())}
    assert p.returncode == 0 and "result" in replies[8] and "error" in replies[7], p.stderr[-2000:]


def test_the_gpu_is_taken_in_order_of_arrival_with_one_waiting_call_per_server(tmp_path, monkeypatch):
    (tmp_path / "f").mkdir()
    lock = tmp_path / "gpu.lock"
    a, b = (server_here(monkeypatch, tmp_path / "f", tmp_path / s, 10.0, 60.0, lock) for s in "ab")
    order = []

    def turn(server, name):
        with server._gpu_turn():
            order.append(name)

    def start(*args):
        t = threading.Thread(target=turn, args=args)
        t.start()
        time.sleep(0.5)
        return t

    with a._gpu_turn():
        t = start(b, "b")
    turn(a, "a")  # asks again at once, and must not get ahead of b
    t.join()
    assert order == ["b", "a"]
    queue = Path(f"{lock}.queue")
    with b._gpu_turn():
        waiting = [start(a, "a1"), start(a, "a2")]
        assert len([p for p in queue.iterdir() if not p.name.startswith(".")]) == 2  # the holder and one of server a
    [t.join() for t in waiting]
    (queue / "00000000000000000000-dead").write_text("")  # a waiter that was killed leaves its ticket
    t = time.time()
    turn(a, "a3")
    assert time.time() - t < 5 and not list(queue.iterdir())


def serve(folder, state, limit_s=100.0, seconds=600.0, gpu_lock=None, **popen):
    return subprocess.Popen([sys.executable, str(HERE / "g3_server.py"), "--folder", str(folder), "--state", str(state),
                             "--limit-s", str(limit_s), "--seconds", str(seconds), *(["--gpu-lock", str(gpu_lock)] if gpu_lock else [])],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, **popen)


def send(p, name, arguments):
    p.stdin.write(json.dumps(dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=arguments))) + "\n")
    p.stdin.flush()


def wait_for(what, seconds=60):
    end = time.time() + seconds
    while not what():
        assert time.time() < end
        time.sleep(0.05)


def stop_server(p, how):
    if how == "eof":
        p.stdin.close()
    else:
        p.send_signal(how)
    p.wait(15)


HOW = ["eof", signal.SIGTERM, signal.SIGINT, signal.SIGHUP]


@pytest.mark.parametrize("how", HOW)
def test_a_server_that_is_stopped_ends_its_sandbox(tmp_path, how):
    """The server is in a session of its own, so nothing that ends the caller's process group reaches it or its sandbox."""
    (tmp_path / "f").mkdir()
    beat = tmp_path / "f" / "beat"
    p = serve(tmp_path / "f", tmp_path / "s", start_new_session=True)
    try:
        send(p, "run", dict(code="import time\nfor _ in range(400):\n    open('beat', 'a').write('.')\n    time.sleep(0.1)"))
        wait_for(beat.exists)
        stop_server(p, how)
        time.sleep(0.5)
        size = beat.stat().st_size
        time.sleep(1)
        assert beat.stat().st_size == size
    finally:
        p.kill()
        p.wait()


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("how", HOW)
def test_a_server_that_is_stopped_ends_its_worker(tmp_path, how):
    """The worker is held before its own code runs, so that only the server can end it."""
    (tmp_path / "f").mkdir()
    (tmp_path / "hook").mkdir()
    note = tmp_path / "worker.pid"
    (tmp_path / "hook" / "sitecustomize.py").write_text(
        "import os, sys, time\nif '--worker' in sys.orig_argv:\n"
        f"    open({str(note)!r}, 'w').write(str(os.getpid()))\n    time.sleep(40)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "hook"), os.environ["PYTHONPATH"]]))
    p = serve(tmp_path / "f", tmp_path / "s", env=env, start_new_session=True)
    pid = None
    try:
        send(p, "simulate", dict(circuits=[{}], protocol=[[0, 0]]))
        wait_for(lambda: note.exists() and note.read_text())
        pid = int(note.read_text())
        stop_server(p, how)
        time.sleep(0.5)
        assert not running(pid)
    finally:
        p.kill()
        p.wait()
        if pid and running(pid):
            os.kill(pid, signal.SIGKILL)


def rpc(folder, state, calls, limit_s=100.0, seconds=600.0, timeout=900, gpu_lock=None):
    """Start the server, send the calls at once, return the replies by id."""
    msgs = [dict(jsonrpc="2.0", id=0, method="initialize", params=dict(protocolVersion="2025-06-18")),
            dict(jsonrpc="2.0", method="notifications/initialized"), dict(jsonrpc="2.0", id=1, method="tools/list")]
    msgs += [dict(jsonrpc="2.0", id=i + 2, method="tools/call", params=dict(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    p = serve(folder, state, limit_s, seconds, gpu_lock)
    guard = threading.Timer(timeout, p.kill)
    guard.start()
    replies = {}
    try:
        p.stdin.write("".join(json.dumps(m) + "\n" for m in msgs))
        p.stdin.flush()
        for line in p.stdout:
            m = json.loads(line)
            replies[m["id"]] = m.get("result", m.get("error"))
            if len(replies) == len(calls) + 2:
                break
        p.stdin.close()
        p.wait()
    finally:
        guard.cancel()
        p.kill()
    return [replies[i + 2] for i in range(len(calls))], replies


def text_of(reply):
    return reply["content"][0]["text"]


def used(state):
    return json.loads((state / "ledger.json").read_text())["used_s"]


def test_server_offers_two_tools_and_refuses_bad_input_without_charge(tmp_path):
    (tmp_path / "f").mkdir()
    ok = dict(wiring_seed=1)
    bad = [{}, dict(circuits=[]), dict(circuits=[ok] * 41), dict(circuits=[dict(w_ee=-1)]), dict(circuits=[dict(tau_i_ms=0)]),
           dict(circuits=[dict(w_ee=True)]), dict(circuits=[dict(w_ee=float("nan"))]), dict(circuits=[dict(typo=1)]),
           dict(circuits=[dict(wiring_seed=2 ** 40)]), dict(circuits=[ok], protocol=[]), dict(circuits=[ok], protocol=[[0, 1e9]]),
           dict(circuits=[ok], protocol=[[0, 0]] * 401), dict(circuits=[ok], out="../x"), dict(circuits="x")]
    got, all_ = rpc(tmp_path / "f", tmp_path / "s", [("simulate", a) for a in bad] + [("shell", {}), ("run", dict(code=3))])
    assert [t["name"] for t in all_[1]["tools"]] == ["run", "simulate"]
    assert all(r["isError"] for r in got), [text_of(r) for r in got]
    assert used(tmp_path / "s") == 0 and not list((tmp_path / "f").iterdir())


def test_ledger_never_passes_the_limit_under_concurrent_reservations(tmp_path):
    won = []

    def go():
        try:
            won.append(sv.Ledger(tmp_path, 10.0, 60).reserve(3.0))
        except sv.Refused:
            pass

    threads = [threading.Thread(target=go) for _ in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(won) == 3 == len(set(won)) and used(tmp_path) == 9.0


def test_simulate_writes_counts_charges_and_refuses_over_the_limit(tmp_path):
    (tmp_path / "f").mkdir()
    one = dict(circuits=[dict(wiring_seed=1)], protocol=[[0, 0]])  # 4 warm-up chunks + 1 = 1.25 circuit-seconds
    got, _ = rpc(tmp_path / "f", tmp_path / "s", [("simulate", one)] * 5, limit_s=2.6)
    good = [r for r in got if not r["isError"]]
    assert len(good) == 2 and used(tmp_path / "s") == 2.5, [text_of(r) for r in got]
    files = sorted((tmp_path / "f").glob("*.npz"))
    x = [np.load(f)["counts"] for f in files]
    assert len(files) == 2 and x[0].shape == (1, 1, 250, 125)
    assert not np.array_equal(x[0], x[1])  # new noise in every call


def test_simulations_of_all_servers_take_turns(tmp_path):
    """Side by side on one GPU they take several times longer in total, so a shared lock file queues them."""
    (tmp_path / "f").mkdir()
    one = dict(circuits=[{}], protocol=[[0, 0]])
    lock = tmp_path / "gpu.lock"
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)  # another run is simulating
        t = time.time()
        got, _ = rpc(tmp_path / "f", tmp_path / "s", [("simulate", one)], seconds=20, gpu_lock=lock)
    assert got[0]["isError"] and "deadline" in text_of(got[0]) and time.time() - t >= 19
    assert not list((tmp_path / "f").iterdir()) and used(tmp_path / "s") == 1.25


def test_planted_links_do_not_move_the_server_outside_the_folder(tmp_path):
    folder, outside = tmp_path / "f", tmp_path / "outside"
    folder.mkdir()
    outside.mkdir()
    (tmp_path / "victim").write_text("secret")
    plant = (f"import os\nos.symlink({str(tmp_path / 'victim')!r}, 'sim_001.npz')\n"
             f"os.symlink({str(outside)!r}, 'sim_002.npz')\nos.mkdir('sim_003.npz')\n")
    assert sb.run(plant, folder, timeout_s=30)["returncode"] == 0
    one = dict(circuits=[{}], protocol=[[0, 0]])
    got = [rpc(folder, tmp_path / "s", [("simulate", one)])[0][0] for _ in range(3)]
    assert [r["isError"] for r in got] == [False, False, True]
    assert (tmp_path / "victim").read_text() == "secret" and not list(outside.iterdir())
    assert not (folder / "sim_001.npz").is_symlink() and np.load(folder / "sim_002.npz")["counts"].size
    assert str(HERE) not in text_of(got[2])
    assert not list(folder.glob(".tmp*"))
    (folder / "sim_004.npz").write_text("kept")  # e.g. a file of the writer, in the folder of the revision
    assert "sim_004_2.npz" in text_of(rpc(folder, tmp_path / "s", [("simulate", one)])[0][0])
    assert (folder / "sim_004.npz").read_text() == "kept" and np.load(folder / "sim_004_2.npz")["counts"].size


def test_deadline_applies_to_both_tools(tmp_path):
    (tmp_path / "f").mkdir()
    one = dict(circuits=[{}], protocol=[[0, 0]])
    got, _ = rpc(tmp_path / "f", tmp_path / "s", [("run", dict(code="print(1)")), ("simulate", one)], seconds=0)
    assert all(r["isError"] and "deadline" in text_of(r) for r in got) and used(tmp_path / "s") == 0
    t = time.time()
    got, _ = rpc(tmp_path / "f", tmp_path / "s2", [("run", dict(code="import time; time.sleep(60)"))], seconds=3)
    assert time.time() - t < 20 and "time limit" in text_of(got[0])
    got, _ = rpc(tmp_path / "f", tmp_path / "s3", [("simulate", one)], seconds=1)  # the worker cannot finish in 1 s
    assert got[0]["isError"] and not list((tmp_path / "f").glob("*.npz"))
    # the deadline is fixed at the first start: a restarted server does not get new time
    got, _ = rpc(tmp_path / "f", tmp_path / "s", [("run", dict(code="print(1)"))], seconds=300)
    assert got[0]["isError"]


# --- score ---

def test_answers_are_validated():
    assert gs.validate(answer(w_ee=0.25, none=0.75))["w_ee"] == 0.25
    good = json.loads(answer())
    bad = ["", "[]", answer(none=0.9), answer(none=1.2, w_ee=-0.2)]
    for change in (dict(probabilities={"none": 1.0}), dict(intervals={}), dict(evidence="w " * 301), dict(evidence=None),
                   dict(intervals={m: [1.2, 0.8] for m in gs.ANSWERS[1:]}),
                   dict(probabilities={**good["probabilities"], "none": True}),
                   dict(probabilities={**good["probabilities"], "none": float("nan")})):
        bad.append(json.dumps({**good, **change}))
    for text in bad:
        with pytest.raises(ValueError):
            gs.validate(text)
    # integers beyond the range of a float
    for change in (dict(intervals={m: [1, 10 ** 400] for m in gs.ANSWERS[1:]}),
                   dict(probabilities={**good["probabilities"], "none": 10 ** 400})):
        assert gs.check(json.dumps({**good, **change})) is None


def test_brier_and_right():
    flat = {m: 1 / 7 for m in gs.ANSWERS}
    assert abs(gs.brier(flat, "none") - 6 / 7) < 1e-12 and not gs.right(flat, "none")
    sure = gs.validate(answer(w_ee=1.0))
    assert gs.brier(sure, "w_ee") == 0 and gs.right(sure, "w_ee") and gs.brier(sure, "none") == 2


def call(arm, task, role, outcome="ok", ans=None, attempt=1):
    return dict(arm=arm, task=task, role=role, outcome=outcome, answer=ans, attempt=attempt, status="done",
                tokens=10, cache_read=1, charged=10, seconds=60.0, circuit_s=5.0)


def test_failure_rules_and_report(tmp_path):
    truth = {f"task_{i:02d}": dict(answer="w_ee") for i in range(1, 6)}
    good, wrong = answer(w_ee=1.0), answer(none=1.0)
    calls = [call("a", t, "writer", ans=good) for t in truth]
    calls[1] = call("a", "task_02", "writer", "late", good)
    calls[2] = call("a", "task_03", "writer", "crash", None)
    calls.append(call("a", "task_03", "writer", ans=good, attempt=2))
    for t, critic, revision in (("task_01", "ok", call("b", "task_01", "revision", ans=good)),
                                ("task_02", "crash", None),
                                ("task_03", "ok", call("b", "task_03", "revision", ans="{}")),
                                ("task_04", "ok", call("b", "task_04", "revision", ans=good))):
        calls.append(call("b", t, "writer", "late" if t == "task_04" else "ok", wrong))
        calls.append(call("b", t, "critic", critic))
        calls += [revision] if revision else []
    done = [f"a/{t}" for t in truth] + [f"b/task_0{i}" for i in (1, 2, 3, 4)]
    r = gs.report(truth, dict(calls=calls, runs=done), arm_d={t: json.loads(good) for t in truth})
    a, b, d = (r["arms"][k] for k in "abd")
    assert (a["n"], a["right"], a["failed"]) == (5, 4, 1) and abs(a["brier"] - 2 / 5) < 1e-12
    assert (b["n"], b["right"], b["failed"]) == (4, 1, 3)
    assert b["scores"] == {"task_01": 0, "task_02": 2, "task_03": 2, "task_04": 2}  # fall back to draft, draft late
    assert d["right"] == 5 and r["incomplete"] == ["b/task_05"] and r["constant_brier"] == 6 / 7
    p = r["b_minus_a"]["all"]
    assert p["differences"] == {"task_01": 0, "task_02": 0, "task_03": 2, "task_04": 2}
    assert abs(p["sd"] - np.std([0, 0, 2, 2], ddof=1)) < 1e-12 and p["sd_95"][0] <= p["sd"] <= p["sd_95"][1]
    assert r["b_minus_a"]["without_failed"]["differences"] == {"task_01": 0}
    v = r["draft_vs_final"]  # only runs in which the critic and the revision both delivered
    assert v["changes"] == {"task_01": -2} and v["left_out"] == ["task_02", "task_03", "task_04"]
    assert (v["draft"]["n"], v["draft"]["brier"], v["final"]["n"], v["final"]["brier"]) == (1, 2, 1, 0)
    assert r["totals"]["tokens"] == 10 * len(calls) and r["totals"]["repeats"] == 1
    assert r["totals"]["usage_incomplete"] == 0 and r["arm_a_sha256"] == gs.digest(dict(calls=calls), "a")
    # per run; a killed call leaves a lower bound and a call closed on a restart has no known time
    calls[0].update(usage_complete=False, seconds=None)
    r = gs.report(truth, dict(calls=calls, runs=done))
    runs = {(x["arm"], x["task"]): x for x in r["runs"]}
    one, three = runs["a", "task_01"], runs["a", "task_03"]
    assert (one["tokens"], one["minutes"], one["circuit_s"], one["usage_complete"]) == (10, None, 5.0, False)
    assert (three["calls"], three["tokens"], three["minutes"], three["repeats"], three["failures"]) == (2, 20, 2.0, 1, 1)
    assert runs["b", "task_01"]["calls"] == 3 and r["totals"]["usage_incomplete"] == 1
    assert [x["usage_complete"] for x in r["calls"]].count(False) == 1


def test_report_takes_calls_without_an_outcome_and_names_the_pilot_incomplete():
    truth = {"task_01": dict(answer="w_ee")}
    good = answer(w_ee=1.0)
    started = dict(arm="b", task="task_01", role="writer", attempt=1, status="started")
    r = gs.report(truth, dict(calls=[call("a", "task_01", "writer", ans=good), started], runs=["a/task_01"]))
    assert r["status"] == "incomplete" and r["incomplete"] == ["b/task_01"]
    assert [(x["arm"], x["role"]) for x in r["calls_without_outcome"]] == [("b", "writer")]
    assert r["arms"]["a"]["right"] == 1 and r["arms"]["b"]["n"] == 0 and r["totals"]["tokens"] == 10
    # a run listed as finished with a call still open is not scored
    r = gs.report(truth, dict(calls=[dict(started, arm="a")], runs=["a/task_01"]))
    assert r["status"] == "incomplete" and r["arms"]["a"]["n"] == 0 and "a/task_01" in r["incomplete"]
    both = [call("a", "task_01", "writer", ans=good)] + [call("b", "task_01", x, ans=good) for x in ("writer", "critic", "revision")]
    r = gs.report(truth, dict(calls=both, runs=["a/task_01", "b/task_01"]))
    assert r["status"] == "complete" and r["calls_without_outcome"] == []


# --- launcher ---

FAKE = """#!{python}
# Stands in for the agent program. No model: it reads a plan and writes the files a call would write.
import fcntl, json, sys, time
from pathlib import Path
args = sys.argv[1:]
prompt = sys.stdin.read()
server = json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]["sim"]["args"]
folder = Path(server[server.index("--folder") + 1])
role = "critic" if "critique.md`" in prompt and "Do not change" in prompt else "revision" if "critique.md" in prompt else "writer"
home = Path({log!r})
limits = [server[server.index(k) + 1] for k in ("--limit-s", "--seconds")]
with open(home / "log", "a") as fh:
    fh.write(json.dumps(dict(role=role, start=time.time(), files=sorted(p.name for p in folder.iterdir()), limits=limits,
                             pid=__import__("os").getpid(), tokens=prompt.split("session: ")[1].split()[0])) + "\\n")
with open(home / "lock", "w") as lock:  # several stand-ins run at once
    fcntl.flock(lock, fcntl.LOCK_EX)
    plan = json.loads((home / "plan.json").read_text())
    mode = plan["modes"].pop(0) if plan.get("modes") else plan.get(role, "ok")
    (home / "plan.json").write_text(json.dumps(plan))
if mode == "not_started":
    sys.exit(1)
if mode == "silent":
    time.sleep(60)
init = dict(type="system", subtype="init", tools=["mcp__sim__run", "mcp__sim__simulate"],
            mcp_servers=[dict(name="sim", source="stand-in", status="connected")], plugins=[])
init.update(plan.get("init", {{}}))
print(json.dumps(init), flush=True)
usage = dict(input_tokens=1000, cache_creation_input_tokens=500, output_tokens=plan.get("output_" + role, plan.get("output", 100)),
             cache_read_input_tokens=77)
run = plan.get("run", "ok")  # the one call of `run`: ok, refused, none, or ok beside a refused other call
asked = [] if run == "none" else [dict(type="tool_use", id="t1", name="mcp__sim__run", input={{}})]
print(json.dumps(dict(type="assistant", message=dict(id="m1", usage=usage, content=asked))), flush=True)
if asked:
    text = "refused" if run == "refused" else "exit code 0\\n--- stdout ---\\n" + (folder / "README.md").read_text()
    got = dict(type="tool_result", tool_use_id="t1", content=[dict(type="text", text=text)], is_error=run == "refused")
    print(json.dumps(dict(type="user", message=dict(role="user", content=[got]))), flush=True)
if mode == "crash":
    sys.exit(1)
if role == "critic":
    (folder / "critique.md").write_text("check again")
elif mode != "no_write":
    (folder / "answer.json").write_text(plan.get("answer", {answer!r}))
    (folder / "notes.md").write_text("notes")
    (folder / "scratch.py").write_text("1")
    if not (folder / "link").is_symlink():
        (folder / "link").symlink_to("/etc/hostname")
if mode == "hang":
    time.sleep(60)
time.sleep(0.3)
(home / "ends").open("a").write(str(time.time()) + "\\n")
reply = "code word: none"
if plan.get("leak"):  # as a program would that loaded the instruction file above its working directory
    reply = "code word: " + (Path.cwd().parents[1] / plan["leak"]).read_text().split()[-1]
by_model = dict(m=dict(inputTokens=1000, cacheCreationInputTokens=500, cacheReadInputTokens=77, outputTokens=usage["output_tokens"]))
denied = [dict(tool_name="mcp__sim__run", tool_use_id="t1")] if run in ("refused", "ok_and_denied") else []
record = dict(type="result", subtype="success", is_error=False, usage=usage, result=reply, modelUsage=by_model,
              permission_denials=denied)
record = {{k: v for k, v in record.items() if k not in plan.get("drop", [])}}
print(json.dumps(record))
"""


@pytest.fixture
def pilot(tmp_path):
    packages = tmp_path / "packages"
    for i in range(1, 7):
        t = packages / f"task_{i:02d}"
        t.mkdir(parents=True)
        (t / "README.md").write_text("package")
    fake = tmp_path / "claude"
    fake.write_text(FAKE.format(python=sys.executable, log=str(tmp_path), answer=answer()))
    fake.chmod(0o755)
    (tmp_path / "plan.json").write_text("{}")
    args = ["--packages", str(packages), "--runs", str(tmp_path / "runs"), "--model", "some-model", "--claude", str(fake)]

    def go(*more, plan=None):
        if plan is not None:
            (tmp_path / "plan.json").write_text(json.dumps(plan))
        gl.main(args + list(more))
        return json.loads((tmp_path / "runs" / "pilot.json").read_text())

    go.args, go.root = args, tmp_path
    return go


def log_of(root):
    return [json.loads(x) for x in (root / "log").read_text().splitlines()]


def test_budgets_are_split_60_15_25():
    b = {r: gl.budget(r) for r in ("solo", "writer", "critic", "revision")}
    assert b["solo"] == dict(tokens=150_000, seconds=2700, circuit_s=2000)
    assert b["writer"] == dict(tokens=90_000, seconds=1620, circuit_s=1200)
    assert b["critic"] == dict(tokens=22_500, seconds=405, circuit_s=300)
    assert b["revision"] == dict(tokens=37_500, seconds=675, circuit_s=500)


def test_dry_run_prints_the_calls_and_starts_nothing(pilot, capsys):
    gl.main(pilot.args)
    out = capsys.readouterr().out
    assert not (pilot.root / "runs").exists() and not (pilot.root / "log").exists()
    assert out.count("--strict-mcp-config") == 4 and out.count("--model some-model") == 4
    assert "--tools ''" in out and "--setting-sources ''" in out and "dontAsk" in out
    blocks = {b.split(":")[0]: b for b in out.split("=== arm ")[1:]}
    for name, circuit_s, seconds in (("a, writer", 2000, 2700), ("b, writer", 1200, 1620), ("b, critic", 300, 405),
                                     ("b, revision", 500, 675)):
        assert f'"--limit-s", "{circuit_s}", "--seconds", "{seconds}"' in blocks[name]
    assert "critique.md" in blocks["b, critic"]
    for name, block in blocks.items():
        said = block.split("prompt:\n")[1]
        assert "covers `simulate` only" in said and "also simulate inside `run`" in said, name
        assert "is stopped and counts as late, whatever it has written" in said, name
    assert "150000 tokens in total" in blocks["a, writer"] and "share" not in blocks["a, writer"].split("prompt:\n")[1]
    for name, share in (("b, writer", 90000), ("b, critic", 22500), ("b, revision", 37500)):
        assert f"{share} tokens" in blocks[name] and "your share of the 150000 tokens" in blocks[name]
        assert "sum of the three" in blocks[name]


def test_command_offers_only_the_two_tools(tmp_path):
    cmd = gl.command("claude", "m", None, tmp_path, "critic", "/usr/bin/python3")
    server = json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"]
    assert list(server) == ["sim"]
    a = server["sim"]["args"]
    assert a[a.index("--limit-s") + 1] == "300" and a[a.index("--seconds") + 1] == "405"
    assert Path(a[a.index("--gpu-lock") + 1]).resolve() == (tmp_path.parent / "gpu.lock").resolve()  # one for all calls
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--allowedTools") + 1] == "mcp__sim__run,mcp__sim__simulate"
    plugins = json.loads(cmd[cmd.index("--settings") + 1])["enabledPlugins"]  # those that ship with the agent program
    names = ("agents-md", "privacy", "plugin-authoring", "flag-gate", "flag", "verbs")
    assert plugins == {f"cc-plugin-{n}@builtin": False for n in names}
    env = gl.environment(tmp_path, "critic", None, dict(PATH="/usr/bin", CLAUDECODE="1", CLAUDE_CODE_X="1", ANTHROPIC_API_KEY="k"))
    assert "CLAUDECODE" not in env and "CLAUDE_CODE_X" not in env and env["ANTHROPIC_API_KEY"] == "k"
    assert env["HOME"].startswith(str(tmp_path)) and env["CLAUDE_CONFIG_DIR"].startswith(str(tmp_path))


def test_arm_a_then_b_with_drafts_copies_and_three_at_once(pilot):
    state = pilot("--arm", "a", "--go")
    assert len(state["runs"]) == 6 and {c["outcome"] for c in state["calls"]} == {"ok"}
    assert state["calls"][0]["tokens"] == 1600 and state["calls"][0]["cache_read"] == 77
    starts = [e["start"] for e in log_of(pilot.root)]
    ends = [float(x) for x in (pilot.root / "ends").read_text().split()]
    peak = max(sum(s <= t for s in starts) - sum(e <= t for e in ends) for t in starts)
    assert 1 < peak <= 3
    with pytest.raises(SystemExit):
        pilot("--arm", "b", "--go")  # no report of arm a
    report = report_of(pilot.root, right=5)
    (pilot.root / "log").unlink()
    state = pilot("--arm", "b", "--go", "--a-report", str(report))
    assert len(state["runs"]) == 12 and len(state["calls"]) == 6 + 18
    seen = {e["role"]: e["files"] for e in log_of(pilot.root)}
    assert seen["writer"] == ["README.md"]
    assert seen["critic"] == ["README.md", "answer.json", "notes.md"]
    assert seen["revision"] == ["README.md", "answer.json", "critique.md", "notes.md", "scratch.py"]  # the planted link is not copied
    limits = {(e["role"], e["tokens"], *e["limits"]) for e in log_of(pilot.root)}  # each role of arm b has its share
    assert limits == {("writer", "90000", "1200", "1620"), ("critic", "22500", "300", "405"), ("revision", "37500", "500", "675")}
    n = len(state["calls"])
    assert len(pilot("--arm", "b", "--go", "--a-report", str(report))["calls"]) == n  # finished runs are not repeated


def test_one_repeat_per_crash_and_two_in_the_pilot(pilot):
    state = pilot("--arm", "a", "--go", plan=dict(modes=["crash"] * 6))
    outcomes = [c["outcome"] for c in state["calls"]]
    assert outcomes.count("crash") == 6 and len(state["calls"]) == 6 + 2
    assert sum(c["attempt"] == 2 for c in state["calls"]) == 2
    crashed = [c for c in state["calls"] if c["outcome"] == "crash"]
    assert all(c["charged"] == 150_000 for c in crashed)  # usage unknown: the whole limit counts


def report_of(root, right, n=6, sha=None):
    """A report of arm a of the runs directory, as g3_score.py would write it, with a chosen number right."""
    state = json.loads((root / "runs" / "pilot.json").read_text())
    path = root / "report.json"
    path.write_text(json.dumps(dict(arms=dict(a=dict(n=n, right=right)), arm_a_sha256=sha or gs.digest(state, "a"))))
    return path


def arm_b(pilot, task="task_01", plan=None):
    """Arm a in full, then arm b on one task; returns the calls of arm b."""
    pilot("--arm", "a", "--go", plan={})
    state = pilot("--arm", "b", "--go", "--a-report", str(report_of(pilot.root, right=5)), "--tasks", task, plan=plan or {})
    return [c for c in state["calls"] if c["arm"] == "b"], state


def test_arm_b_needs_4_to_8_right_in_a_complete_arm_a_of_this_directory(pilot):
    pilot("--arm", "a", "--go", "--tasks", "task_01")
    with pytest.raises(SystemExit):  # five of the six runs are still to come
        pilot("--arm", "b", "--go", "--tasks", "task_01", "--a-report", str(report_of(pilot.root, right=5)))
    pilot("--arm", "a", "--go")
    for refused in (dict(right=3), dict(right=9), dict(right=5, n=5), dict(right=5, sha="0" * 64)):
        with pytest.raises(SystemExit):
            pilot("--arm", "b", "--go", "--tasks", "task_01", "--a-report", str(report_of(pilot.root, **refused)))
    for i, right in enumerate((4, 8), 1):
        state = pilot("--arm", "b", "--go", "--tasks", f"task_{i:02d}", "--a-report", str(report_of(pilot.root, right)))
        assert f"b/task_{i:02d}" in state["runs"]


def test_critic_failure_skips_the_revision(pilot):
    calls, state = arm_b(pilot, plan=dict(critic="crash"))
    assert [c["role"] for c in calls] == ["writer", "critic", "critic"] and "b/task_01" in state["runs"]


def test_the_tokens_of_arm_b_are_judged_on_the_sum_of_its_three_calls(pilot):
    calls, state = arm_b(pilot, plan=dict(output_writer=100_000))  # over the writer's share, the sum within the limit
    assert [(c["role"], c["outcome"]) for c in calls] == [("writer", "ok"), ("critic", "ok"), ("revision", "ok")]
    r = gs.outcome_of_run(calls, "b")
    assert not r["failed"] and r["final"]
    _, state = arm_b(pilot, task="task_02", plan=dict(output_writer=80_000, output_critic=30_000, output_revision=40_000))
    calls = [c for c in state["calls"] if c["task"] == "task_02" and c["arm"] == "b"]
    assert [c["outcome"] for c in calls] == ["ok"] * 3 and sum(c["tokens"] for c in calls) > 150_000
    assert gs.outcome_of_run(calls, "b") == dict(draft=None, final=None, failed=True)
    r = gs.report({t: dict(answer="none") for t in ("task_01", "task_02")}, state)
    assert r["arms"]["b"]["scores"] == {"task_01": 0, "task_02": 2} and r["arms"]["b"]["failed"] == 1
    over = {(x["arm"], x["task"]): x["over_token_limit"] for x in r["runs"]}
    assert over["b", "task_02"] and not over["b", "task_01"]


@pytest.mark.parametrize("plan, roles", [(dict(output_writer=150_000), ["writer"]),
                                         (dict(output_writer=100_000, output_critic=60_000), ["writer", "critic"])])
def test_arm_b_starts_no_call_once_the_sum_is_over_the_token_limit(pilot, plan, roles):
    calls, state = arm_b(pilot, plan=plan)
    assert [c["role"] for c in calls] == roles and "b/task_01" in state["runs"]
    assert gs.outcome_of_run(calls, "b") == dict(draft=None, final=None, failed=True)


def test_a_critic_or_revision_stopped_at_its_time_limit_is_late_and_the_draft_counts(pilot, monkeypatch):
    pilot("--arm", "a", "--go", plan={})
    report = str(report_of(pilot.root, right=5))
    monkeypatch.setattr(gl, "TOTAL", dict(tokens=150_000, seconds=20, circuit_s=2000))  # critic 3 s, revision 5 s
    for task, role in (("task_01", "critic"), ("task_02", "revision")):
        state = pilot("--arm", "b", "--go", "--a-report", report, "--tasks", task, plan={role: "hang"})
        calls = [c for c in state["calls"] if c["arm"] == "b" and c["task"] == task]
        assert (calls[-1]["role"], calls[-1]["outcome"], calls[-1]["killed"]) == (role, "late", True)
        r = gs.outcome_of_run(calls, "b")
        assert r["failed"] and r["final"] == r["draft"] and r["final"]


def test_a_revision_that_writes_no_answer_is_missing(pilot):
    calls, state = arm_b(pilot, plan=dict(revision="no_write"))
    assert calls[-1]["outcome"] == "missing" and calls[-1]["wrote_answer"] is False
    _, state = arm_b(pilot, task="task_02")
    assert state["calls"][-1]["outcome"] == "ok" and state["calls"][-1]["wrote_answer"] is True


def test_a_huge_integer_in_an_answer_is_invalid_and_the_pilot_goes_on(pilot):
    bad = json.loads(answer())
    bad["intervals"] = {m: [1, 10 ** 400] for m in gs.ANSWERS[1:]}
    state = pilot("--arm", "a", "--go", "--tasks", "task_01", plan=dict(answer=json.dumps(bad)))
    assert [c["outcome"] for c in state["calls"]] == ["invalid"] and state["runs"] == ["a/task_01"]
    assert len(pilot("--arm", "a", "--go", "--tasks", "task_02", plan={})["runs"]) == 2


def test_usage_takes_the_largest_account():
    message = dict(type="assistant", message=dict(id="m", usage=dict(input_tokens=1000, output_tokens=6)))
    small = dict(input_tokens=10, output_tokens=8)
    for record, tokens in ((dict(is_error=True, usage=small), 1006),
                           (dict(usage=small, modelUsage=dict(m1=dict(inputTokens=3000, outputTokens=5),
                                                              m2=dict(cacheCreationInputTokens=100))), 3105),
                           (dict(usage=dict(input_tokens=2000, cache_read_input_tokens=9)), 2000)):
        u = gl.usage("\n".join(map(json.dumps, (message, dict(record, type="result")))))
        assert u["tokens"] == tokens and u["complete"], (record, u)


def test_a_call_stopped_at_its_time_limit_without_any_usage_is_late(pilot, monkeypatch):
    monkeypatch.setattr(gl, "TOTAL", dict(tokens=150_000, seconds=3, circuit_s=2000))
    state = pilot("--arm", "a", "--go", "--tasks", "task_01", plan=dict(modes=["silent", "ok"]))
    (c1,) = state["calls"]  # late, so not repeated
    assert (c1["outcome"], c1["killed"], c1["charged"]) == ("late", True, 150_000) and state["runs"] == ["a/task_01"]


@pytest.mark.parametrize("wrote_after, outcome, seconds", [(100, "ok", None), (4 * 3600, "late", 4 * 3600)])
@pytest.mark.parametrize("usage_seen", [True, False])
def test_a_restart_counts_a_call_written_past_its_time_limit_as_late(pilot, wrote_after, outcome, seconds, usage_seen):
    """The launcher was killed: the call ran on without a time limit. Its stream tells how long it wrote."""
    state = pilot("--arm", "a", "--go", "--tasks", "task_01")
    (c1,) = state["calls"]
    stream = pilot.root / "runs" / c1["id"] / "stream.jsonl"
    if not usage_seen:
        stream.write_text(stream.read_text().splitlines()[0] + "\n")  # the init record only
    start = time.time() - 5 * 3600
    os.utime(stream, (start + wrote_after, start + wrote_after))
    for k in ("outcome", "answer", "seconds"):
        del c1[k]
    c1.update(status="started", start=start)
    state["runs"] = []
    (pilot.root / "runs" / "pilot.json").write_text(json.dumps(state))
    closed = gl.Pilot(argparse.Namespace(runs=pilot.root / "runs", model="some-model", effort=None)).state["calls"][0]
    if not usage_seen and outcome == "ok":
        outcome = "not_started"
    assert closed["outcome"] == outcome and closed["killed"] is False
    assert closed["seconds"] == (None if seconds is None else pytest.approx(seconds, abs=1))


def test_no_call_starts_on_a_nearly_full_disk(pilot, monkeypatch):
    monkeypatch.setattr(sb, "FREE_BYTES", 10 ** 18, raising=False)
    with pytest.raises(SystemExit, match="disk"):
        pilot("--arm", "a", "--go")
    assert not (pilot.root / "log").exists()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def launched(pilot, request):
    """The launcher as its own process, with three calls of the stand-in under way; everything is ended after the test."""
    (pilot.root / "plan.json").write_text(json.dumps(dict(writer=getattr(request, "param", "hang"))))
    log = open(pilot.root / "launcher.log", "w")
    p = subprocess.Popen([sys.executable, str(HERE / "g3_launch.py"), *pilot.args, "--arm", "a", "--go"], stdout=log, stderr=log)
    end = time.time() + 60
    while not (pilot.root / "log").exists() or len(log_of(pilot.root)) < 3:
        assert time.time() < end and p.poll() is None
        time.sleep(0.1)
    time.sleep(1.5)  # each has reported its usage by now
    yield p
    p.kill()
    p.wait()
    log.close()
    for e in log_of(pilot.root):
        if alive(e["pid"]):
            os.kill(e["pid"], signal.SIGKILL)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_kills_the_calls_and_starts_no_more(pilot, launched, number):
    launched.send_signal(number)
    assert launched.wait(20) != 0
    assert len(log_of(pilot.root)) == 3 and not any(alive(e["pid"]) for e in log_of(pilot.root))
    state = json.loads((pilot.root / "runs" / "pilot.json").read_text())
    assert [(c["status"], c["outcome"]) for c in state["calls"]] == [("done", "crash")] * 3 and state["runs"] == []
    state = pilot("--arm", "a", "--go", plan={})  # as after a crash of the machine: at most two of the three are repeated
    assert len(state["runs"]) == 6 and [c["outcome"] for c in state["calls"]].count("ok") == 5


@pytest.mark.parametrize("launched", ["silent"], indirect=True)
def test_a_call_that_the_operator_stops_before_any_usage_is_a_crash(pilot, launched):
    launched.send_signal(signal.SIGTERM)
    assert launched.wait(20) != 0
    state = json.loads((pilot.root / "runs" / "pilot.json").read_text())
    assert [(c["outcome"], c["charged"]) for c in state["calls"]] == [("crash", 150_000)] * 3


def test_a_restart_is_refused_while_calls_of_a_killed_launcher_run(pilot, launched):
    launched.kill()
    launched.wait()
    left = [e["pid"] for e in log_of(pilot.root)]
    assert all(map(alive, left))
    with pytest.raises(SystemExit, match="still running"):
        pilot("--arm", "a", "--go", plan={})
    assert len(log_of(pilot.root)) == 3
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    end = time.time() + 10
    while any(map(alive, left)) and time.time() < end:
        time.sleep(0.1)
    state = pilot("--arm", "a", "--go", plan={})
    closed = [c for c in state["calls"] if c["outcome"] == "crash"]
    assert len(state["runs"]) == 6 and len(closed) == 3 and all(c["seconds"] is None for c in closed)


def test_wall_limit_kills_and_the_token_limit_marks_late(pilot, monkeypatch):
    monkeypatch.setattr(gl, "TOTAL", dict(tokens=150_000, seconds=3, circuit_s=2000))
    state = pilot("--arm", "a", "--go", "--tasks", "task_01", plan=dict(writer="hang"))
    (c1,) = state["calls"]
    assert c1["outcome"] == "late" and c1["killed"] and c1["answer"] and c1["seconds"] < 30 and c1["charged"] == 150_000
    assert gs.outcome_of_run(state["calls"], "a") == dict(draft=None, final=None, failed=True)
    state = pilot("--arm", "a", "--go", "--tasks", "task_02", plan=dict(output=200_000))
    assert state["calls"][-1]["outcome"] == "late"


def test_no_run_starts_past_the_token_cap(pilot, monkeypatch):
    monkeypatch.setattr(gl, "CAP", 310_000)
    state = pilot("--arm", "a", "--go", plan=dict(output=100_000))
    assert len(state["runs"]) == 2 and sum(c["charged"] for c in state["calls"]) <= 310_000


def test_the_cap_of_a_stage_can_be_lowered_but_not_raised(pilot):
    state = pilot("--arm", "a", "--go", "--cap", "310000", plan=dict(output=100_000))
    assert len(state["runs"]) == 2 and sum(c["charged"] for c in state["calls"]) <= 310_000
    for cap in ("0", str(gl.CAP + 1)):
        with pytest.raises(SystemExit):
            pilot("--arm", "a", "--go", "--cap", cap)


@pytest.mark.parametrize("cap, calls", [("299999", 1), ("300000", 2)])
def test_a_crash_is_repeated_only_if_the_repeat_fits_under_the_lowered_cap(pilot, cap, calls):
    state = pilot("--arm", "a", "--go", "--tasks", "task_01", "--cap", cap, plan=dict(writer="crash"))
    assert [c["outcome"] for c in state["calls"]] == ["crash"] * calls


def test_a_call_that_never_reached_the_model_stops_the_pilot_and_is_not_counted(pilot):
    with pytest.raises(SystemExit, match="did not reach the model"):
        pilot("--arm", "a", "--go", "--tasks", "task_01", plan=dict(writer="not_started"))
    state = pilot("--arm", "a", "--go", "--tasks", "task_01", plan={})
    assert [c["outcome"] for c in state["calls"]] == ["not_started", "ok"] and state["calls"][1]["attempt"] == 1


def smoke_args(pilot, runs="smoke"):
    return ["--smoke", "--runs", str(pilot.root / runs), "--model", "some-model", "--claude", str(pilot.root / "claude")]


def test_smoke_is_a_dry_run_by_default(pilot, capsys):
    gl.main(smoke_args(pilot))
    out = capsys.readouterr().out
    assert "DRY RUN" in out and out.count("--strict-mcp-config") == 1 and '"--seconds", "2700"' in out
    assert not (pilot.root / "smoke").exists() and not (pilot.root / "log").exists()


def test_smoke_makes_one_call_and_passes_every_check(pilot, capsys):
    gl.main(smoke_args(pilot) + ["--go"])
    out = capsys.readouterr().out
    checks = [x for x in out.splitlines() if x.startswith(("PASS", "FAIL"))]
    assert len(checks) == 6 and all(x.startswith("PASS") for x in checks), out
    assert "memory_paths field: absent" in out
    (entry,) = log_of(pilot.root)
    assert entry["files"] == ["README.md"] and entry["limits"] == ["2000", "2700"]
    state = json.loads((pilot.root / "smoke" / "pilot.json").read_text())
    assert [(c["arm"], c["task"]) for c in state["calls"]] == [("a", "task_00")]
    with pytest.raises(SystemExit):  # its own runs directory: a used one is refused
        gl.main(smoke_args(pilot) + ["--go"])
    assert len(log_of(pilot.root)) == 1


SIM = dict(name="sim", source="stand-in", status="connected")
PENDING = dict(SIM, status="pending")


@pytest.mark.parametrize("init", [dict(mcp_servers=[PENDING]), dict(memory_paths={})])
def test_smoke_passes_a_slow_server_that_answered_and_says_if_memory_was_reported(pilot, capsys, init):
    (pilot.root / "plan.json").write_text(json.dumps(dict(init=init)))
    gl.main(smoke_args(pilot) + ["--go"])
    out = capsys.readouterr().out
    assert "FAIL" not in out and f"memory_paths field: {'present' if 'memory_paths' in init else 'absent'}" in out, out


def test_smoke_does_not_pass_a_pending_server_whose_tool_did_not_answer(pilot, capsys):
    (pilot.root / "plan.json").write_text(json.dumps(dict(init=dict(mcp_servers=[PENDING]), run="none")))
    with pytest.raises(SystemExit):
        gl.main(smoke_args(pilot) + ["--go"])
    bad = [x for x in capsys.readouterr().out.splitlines() if x.startswith("FAIL")]
    assert len(bad) == 2 and "server" in bad[0] and "pending" in bad[0] and "run call" in bad[1], bad


@pytest.mark.parametrize("plan, failed", [
    (dict(run="refused"), "run call"),
    (dict(run="none"), "run call"),
    (dict(run="ok_and_denied"), "run call"),
    (dict(init=dict(tools=["mcp__sim__run", "mcp__sim__simulate", "Bash"])), "tools"),
    (dict(init=dict(tools=["mcp__sim__run"])), "tools"),
    (dict(init=dict(mcp_servers=[SIM, dict(name="other", status="connected")])), "server"),
    (dict(init=dict(plugins=[dict(name="p")])), "server"),
    (dict(init=dict(mcp_servers=[dict(name="sim", status="failed")])), "server"),
    (dict(init=dict(memory_paths=dict(auto="m"))), "memory"),
    (dict(leak="CLAUDE.md"), "instructions"),
    (dict(leak="AGENTS.md"), "instructions"),
    (dict(drop=["result"]), "instructions"),
    (dict(drop=["modelUsage"]), "usage"),
    (dict(drop=["usage"]), "usage"),
])
def test_smoke_names_what_is_wrong(pilot, capsys, plan, failed):
    (pilot.root / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit) as stop:
        gl.main(smoke_args(pilot) + ["--go"])
    assert stop.value.code
    out = capsys.readouterr().out
    bad = [x for x in out.splitlines() if x.startswith("FAIL")]
    assert len(bad) == 1 and failed in bad[0].split(":")[0], out
    assert bad[0].partition(": ")[2], "the value that failed is printed"
