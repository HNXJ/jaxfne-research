"""Calls of the arms of gate G3. By default the commands and prompts are only printed; ``--go`` starts agents.

    PYTHONPATH=<jaxfne clone> python g3_launch.py --packages DIR --runs DIR --model NAME [--effort LEVEL] [--arm a|b] [--tasks ...]
    ... --go --arm a                                   # stage 2
    ... --go --arm b --a-report REPORT_OF_G3_SCORE      # stage 3, only with 4 to 8 right answers in arm a
    python g3_launch.py --smoke --runs DIR --model NAME [--go]    # one call that checks the settings, before stage 2

Run from the virtual environment of the tools. RUNS should be a new directory with a neutral name, outside every project: agents
can see paths. Signing in: ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN in the environment, or --config-dir with a signed-in,
otherwise empty, configuration directory. Every call gets a fresh folder, ledger, working directory and home. pilot.json in RUNS
records the calls; a second start continues where the first ended. SIGINT, SIGTERM and SIGHUP end the calls in progress and start
no more; a call ended so counts as a crash. If this program is killed instead, its calls run on, and a second start is refused
while they do.

A call still running at its time limit is stopped and is late, whether or not it reported any usage. A call closed on a restart whose
stream was written after its time limit is late too. The token limit of a call of arm a is judged here; in arm b the limit holds for
the sum of the three calls and is judged by g3_score.py, each prompt tells the call its share, and no further call of a run is started
once the sum is over.

The smoke test makes one call of arm a, with its command, environment and limits, on a throwaway package in a new runs directory of
its own, and checks the recorded stream. Instruction files (CLAUDE.md, AGENTS.md) with a random code word lie above the working directory;
the call is asked for the code word it was given and has to answer "none", and its one call of `run` has to work. It prints PASS or FAIL for each
check, with a FAIL what the check saw, and fails if any does. It also says whether the stream had the field for memory files: without
it the memory check has tested nothing.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import g3_sandbox as sandbox
import g3_score as score

HERE = Path(__file__).resolve().parent
TOTAL = dict(tokens=score.TOKEN_LIMIT, seconds=45 * 60, circuit_s=2000)
SHARE = dict(solo=1.0, writer=0.60, critic=0.15, revision=0.25)
ARMS = dict(a=("writer",), b=("writer", "critic", "revision"))
CAP, AT_ONCE, MAX_REPEATS = 4_000_000, 3, 2
TOOLS = "mcp__sim__run,mcp__sim__simulate"
# plugins that ship with the agent program (2.1.349) and stay on without settings; the smoke test fails if another one appears
PLUGINS_OFF = {f"cc-plugin-{n}@builtin": False for n in ("agents-md", "privacy", "plugin-authoring", "flag-gate", "flag", "verbs")}
KEEP_ENV = ("PATH", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_BASE_URL", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE")

SYSTEM = ("You analyse data from simulated neural circuits. You have two tools and no others: `run` (Python in a sandbox whose "
          "working directory holds the files) and `simulate`. Nobody will answer questions. Keep tool output short: everything you "
          "read and write counts against your token limit.")
LIMITS = ("Limits of this session: {tokens} tokens {of_tokens}, {minutes} minutes, {circuit_s} circuit-seconds of simulation through "
          "`simulate`. {over_tokens} The tools stop at the time and simulation limits. A session that is still running at its time limit "
          "is stopped and counts as late, whatever it has written. The simulation limit covers `simulate` only: you may also simulate "
          "inside `run`, with your own code, within its CPUs and your time.")
OF_TOKENS = dict(
    solo=("in total (input, cache writes and output)", "A session over the token limit counts as failed."),
    share=("(input, cache writes and output) as your share of the {total} tokens that the three sessions of this task have together",
           "The task counts as late, and failed, if the sum of the three is over {total}."))
PROMPTS = dict(
    writer="Read README.md in the working directory first. Find out what differs between the two states. Write `notes.md` (what you "
           "did, what you found, what you are unsure of; short) and `answer.json` in the format of README.md. Write a first "
           "answer.json early and improve it.",
    critic="Read README.md in the working directory first. Another analyst worked on this task and left `notes.md` and "
           "`answer.json`. Check the answer and its reasoning against the data: look for errors, untested alternatives and "
           "confidence that the evidence does not carry. Write your critique, short and specific, to `critique.md`. Do not change "
           "answer.json.",
    revision="Read README.md in the working directory first. Earlier you analysed this task and left your files here, among them "
             "`notes.md` and `answer.json`; you do not remember that session. A critic has since written `critique.md`. Check its "
             "points against the data and write the final `answer.json`, changed or not.",
)


def budget(role: str) -> dict:
    return {k: round(v * SHARE[role]) for k, v in TOTAL.items()}


def role_of(arm: str, role: str) -> str:
    return "solo" if arm == "a" else role


def prompt(role: str, share: str) -> str:
    return PROMPTS[role] + "\n\n" + limits(share)


def limits(share: str) -> str:
    b = budget(share)
    of_tokens, over = (x.format(total=TOTAL["tokens"]) for x in OF_TOKENS["solo" if share == "solo" else "share"])
    return LIMITS.format(tokens=b["tokens"], of_tokens=of_tokens, over_tokens=over, minutes=round(b["seconds"] / 60, 2),
                         circuit_s=b["circuit_s"])


def command(claude: str, model: str, effort: str | None, run, share: str, python: str) -> list[str]:
    """One call. The prompt goes to standard input. ``share``: the key of SHARE that gives the limits."""
    b = budget(share)
    server = dict(command=python, args=[str(HERE / "g3_server.py"), "--folder", f"{run}/folder", "--state", f"{run}/state",
                                        "--limit-s", str(b["circuit_s"]), "--seconds", str(b["seconds"]),
                                        "--gpu-lock", f"{run}/../gpu.lock"],  # one for all runs: simulations take turns
                  env=dict(PYTHONPATH=os.environ.get("PYTHONPATH", "")))
    return [claude, "--print", "--model", model, *(["--effort", effort] if effort else []),
            "--output-format", "stream-json", "--verbose",
            "--tools", "",  # no built-in tools
            "--strict-mcp-config", "--mcp-config", json.dumps(dict(mcpServers=dict(sim=server))),
            "--setting-sources", "",  # no user, project or local settings, hence no hooks of theirs
            "--settings", json.dumps(dict(enabledPlugins=PLUGINS_OFF)),
            "--disable-slash-commands", "--no-chrome", "--no-session-persistence",
            "--permission-mode", "dontAsk", "--allowedTools", TOOLS,
            "--system-prompt", SYSTEM]


def environment(run, share: str, config_dir, base) -> dict:
    """A fresh environment: nothing of the calling session but what is needed to run and sign in."""
    wall_ms = str(budget(share)["seconds"] * 1000)
    return {k: base[k] for k in KEEP_ENV if k in base} | dict(
        HOME=f"{run}/home", CLAUDE_CONFIG_DIR=str(config_dir or f"{run}/config"),
        CLAUDE_CODE_DISABLE_CLAUDE_MDS="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1", DISABLE_AUTOUPDATER="1", ENABLE_CLAUDEAI_MCP_SERVERS="false",
        ENABLE_TOOL_SEARCH="false", MCP_TIMEOUT="60000", MCP_TOOL_TIMEOUT=wall_ms, MAX_MCP_OUTPUT_TOKENS="12000")


def usage(stream: str) -> dict:
    """Token account of one stream-json output. ``tokens`` = input + cache writes + output; cache reads apart. The result record
    holds the totals; the largest of them and of the sum over the messages counts. Without the record that sum is a lower bound
    (``complete`` False)."""
    result, messages = None, {}
    for line in stream.splitlines():
        try:
            d = json.loads(line)
            if d.get("type") == "result":
                result = d
            elif d.get("type") == "assistant":
                messages[d["message"]["id"]] = d["message"].get("usage") or {}
        except (ValueError, AttributeError, KeyError, TypeError):
            continue
    snake = ("input_tokens", "cache_creation_input_tokens", "output_tokens", "cache_read_input_tokens")
    camel = ("inputTokens", "cacheCreationInputTokens", "outputTokens", "cacheReadInputTokens")

    def total(records, keys):
        rows = [[r.get(k) or 0 for k in keys] for r in records]
        return (sum(sum(r[:3]) for r in rows), sum(r[3] for r in rows))

    seen = total(messages.values(), snake)
    reached = seen[0] > 0  # a sign-in or setup error leaves messages without any tokens
    if result:  # modelUsage also covers calls of other models; an error record may hold less than the messages did
        accounts = (seen, total([result.get("usage") or {}], snake), total((result.get("modelUsage") or {}).values(), camel))
        seen = tuple(map(max, zip(*accounts)))
    return dict(tokens=seen[0], cache_read=seen[1], complete=result is not None, reached=reached or seen[0] > 0,
                error=result is None or bool(result.get("is_error")) and result.get("subtype") != "error_max_turns")


def started_at(pid: int) -> str | None:
    """When the process ``pid`` started, in clock ticks since boot: tells it apart from a later one with the same number."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
    except OSError:
        return None


def still_runs(c: dict) -> bool:
    """Does the process group of a call that pilot.json has as started live on?"""
    if not c.get("pid") or started_at(c["pid"]) not in (None, c.get("pid_started")):
        return False
    try:
        os.killpg(c["pid"], 0)
    except OSError:
        return False
    return True


def end_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stamp(path) -> list[int] | None:
    """Changes when the file is written again."""
    try:
        s = os.lstat(path)
    except OSError:
        return None
    return [s.st_ino, s.st_mtime_ns]


class Pilot:
    def __init__(self, a):
        self.a, self.runs = a, a.runs.resolve()
        self.lock = threading.Lock()
        self.path = self.runs / "pilot.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(model=a.model, effort=a.effort, calls=[], runs=[])
        if (self.state["model"], self.state["effort"]) != (a.model, a.effort):
            raise SystemExit("this runs directory was started with another model or effort")
        self.reserved: dict[str, int] = {}
        self.stop: str | None = None
        self.interrupted = False
        self.active: set[int] = set()  # process groups of the calls in progress
        started = [c for c in self.state["calls"] if c["status"] == "started"]
        for c in started:
            if still_runs(c):
                raise SystemExit(f"a call of an earlier start is still running (process group {c['pid']}); end it first")
        for c in started:  # the machine or this program stopped during the call
            self.close(c, killed=False)

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)

    def charged(self) -> int:
        return sum(c.get("charged", 0) for c in self.state["calls"])

    def close(self, c: dict, killed: bool, seconds: float | None = None, stopped: bool = False):
        """Account for a call from its folder and its stream. ``killed``: stopped at its time limit; ``stopped``: ended because the
        operator stopped the launcher; ``seconds`` is None on a restart."""
        run = self.runs / c["id"]
        stream = run / "stream.jsonl"
        u = usage(stream.read_text(errors="replace") if stream.exists() else "")
        share = budget(role_of(c["arm"], c["role"]))
        limit, late = share["tokens"], killed
        if seconds is None and "start" in c and stream.exists():  # the launcher was gone: nothing held the call to its time limit
            wrote_for = stream.stat().st_mtime - c["start"]
            if wrote_for > share["seconds"]:
                late, seconds = True, wrote_for
        if not u["reached"]:
            out = "late" if late else "crash" if stopped else "not_started"
            charged = 0 if out == "not_started" else limit
        else:
            charged = u["tokens"] if u["complete"] else max(u["tokens"], limit)  # unknown usage: the whole limit counts
            if late or c["arm"] == "a" and u["tokens"] > limit:  # arm b: the sum of the run is judged when it is scored
                out = "late"
            else:
                out = "crash" if u["error"] else "ok"
        ledger = run / "state" / "ledger.json"
        answer = sandbox.read_file(run / "folder" / "answer.json", 100_000)
        answer = None if answer is None or c["role"] == "critic" else answer.decode(errors="replace")
        wrote = {}
        if c["role"] == "revision":  # its folder starts with the writer's answer: was it written again?
            wrote = dict(wrote_answer=stamp(run / "folder" / "answer.json") != c.get("draft_stamp"))
        if out == "ok":  # did the call leave what it owed?
            if wrote.get("wrote_answer") is False:
                out = "missing"
            elif c["role"] == "critic":
                out = "ok" if sandbox.read_file(run / "folder" / "critique.md", 100_000) else "missing"
            else:
                out = "ok" if answer is not None and score.check(answer) else "invalid" if answer is not None else "missing"
        with self.lock:
            c.update(wrote, status="done", outcome=out, tokens=u["tokens"], cache_read=u["cache_read"], charged=charged, killed=killed,
                     usage_complete=u["complete"], answer=answer, seconds=None if seconds is None else round(seconds, 1),
                     circuit_s=json.loads(ledger.read_text())["used_s"] if ledger.exists() else 0.0)
            self.save()

    def prepare(self, run: Path, task: str, role: str, writer: str | None, critic: str | None):
        """The folder of a call: a fresh copy of the package, plus what this role may see of earlier calls."""
        folder, package = run / "folder", self.a.packages / task
        for d in ("home", "config", "cwd", "state"):
            (run / d).mkdir(parents=True)
        if role == "revision":  # the writer's own files; the package and the critique are put in anew
            sandbox.copy_folder(self.runs / writer / "folder", folder, skip={p.name for p in package.iterdir()} | {"critique.md"})
        sandbox.copy_folder(package, folder)
        earlier = dict(critic=[(writer, "answer.json"), (writer, "notes.md")], revision=[(critic, "critique.md")]).get(role, [])
        for call_id, name in earlier:
            data = sandbox.read_file(self.runs / call_id / "folder" / name, 1_000_000)
            if data is not None:
                sandbox.write_file(folder, name, data)

    def call(self, c: dict, writer=None, critic=None, text: str | None = None) -> None:
        """``text``: a prompt in place of that of the role."""
        arm, task, role = c["arm"], c["task"], c["role"]
        run = self.runs / c["id"]
        self.prepare(run, task, role, writer, critic)
        share = role_of(arm, role)
        cmd = command(self.a.claude, self.a.model, self.a.effort, run, share, sys.executable)
        draft = dict(draft_stamp=stamp(run / "folder" / "answer.json")) if role == "revision" else {}
        start, killed = time.time(), False
        with open(run / "stream.jsonl", "w") as out, open(run / "stderr.log", "w") as err:
            p = subprocess.Popen(cmd, cwd=run / "cwd", env=environment(run, share, self.a.config_dir, os.environ),
                                 stdin=subprocess.PIPE, stdout=out, stderr=err, text=True, start_new_session=True)
            try:
                self.active.add(p.pid)
                with self.lock:
                    c.update(draft, pid=p.pid, pid_started=started_at(p.pid), start=start)
                    self.save()
                if self.interrupted:  # the signal came before the call was on the list
                    end_group(p.pid)
                p.communicate(text or prompt(role, share), timeout=budget(share)["seconds"])
            except subprocess.TimeoutExpired:
                killed = True
            finally:
                end_group(p.pid)  # also what the call left behind
                p.wait()
                self.active.discard(p.pid)
        self.close(c, killed, time.time() - start, stopped=self.interrupted and p.returncode == -signal.SIGKILL)
        print(json.dumps({k: c[k] for k in ("arm", "task", "role", "attempt", "outcome", "tokens", "circuit_s", "seconds")}), flush=True)

    def role(self, arm, task, role, **earlier) -> dict | None:
        """The call of one role, repeated once after a crash while the pilot has repeats left. Earlier attempts are kept."""
        while True:
            with self.lock:  # decide and record in one step, so that runs side by side cannot take the same repeat
                if self.interrupted:
                    return None
                if shutil.disk_usage(self.runs).free < 2 * sandbox.FREE_BYTES:
                    self.stop = self.stop or "the disk of the runs directory is nearly full"
                    return None
                past = [c for c in self.state["calls"] if (c["arm"], c["task"], c["role"]) == (arm, task, role)
                        and c.get("outcome") != "not_started"]
                repeats = sum(c["attempt"] > 1 and c.get("outcome") != "not_started" for c in self.state["calls"])
                if past and (past[-1]["outcome"] != "crash" or len(past) > 1 or repeats >= MAX_REPEATS
                             or self.charged() + sum(self.reserved.values()) > self.a.cap):
                    return past[-1]
                # the id is neutral because the agent can see paths
                c = dict(id=secrets.token_hex(8), arm=arm, task=task, role=role, attempt=len(past) + 1, status="started")
                self.state["calls"].append(c)
                self.save()
            self.call(c, **earlier)
            if c["outcome"] == "not_started":
                self.stop = self.stop or f"a call did not reach the model; see {self.runs / c['id'] / 'stderr.log'}"
                return None

    def one_run(self, arm, task):
        key = f"{arm}/{task}"
        roles = ARMS[arm]
        with self.lock:  # reserve the run's whole budget: no run starts if it could take the total past the cap
            have = {c["role"] for c in self.state["calls"] if (c["arm"], c["task"]) == (arm, task) and c.get("outcome") == "ok"}
            need = sum(budget(role_of(arm, r))["tokens"] for r in roles if r not in have)
            if self.stop or key in self.state["runs"]:
                return
            if self.charged() + sum(self.reserved.values()) + need > self.a.cap:
                print(f"token cap: {key} not started; the pilot is incomplete", flush=True)
                return
            self.reserved[key] = need
        try:
            earlier = {}
            for r in roles:
                if self.stop:
                    return
                if r not in have:
                    with self.lock:  # what is still to come of this run
                        self.reserved[key] = sum(budget(role_of(arm, x))["tokens"] for x in roles[roles.index(r):] if x not in have)
                c = self.role(arm, task, r, **earlier)
                if c is None:
                    return
                if r == "writer":
                    earlier["writer"] = c["id"]
                if r == "critic":
                    earlier["critic"] = c["id"]
                if c["outcome"] != "ok":
                    break  # a failed draft scores 2; after a failed critic the draft counts
                with self.lock:
                    so_far = [x for x in self.state["calls"] if (x["arm"], x["task"]) == (arm, task)]
                if score.over_token_limit(so_far):
                    break  # the run is late already: further calls cannot change its score and would use up the cap
            with self.lock:
                self.state["runs"].append(key)
                self.save()
        finally:
            with self.lock:
                self.reserved.pop(key, None)

    def interrupt(self, number, _frame=None):
        """End the calls in progress and start no more. Takes no lock: it runs in the main thread between any two steps."""
        self.interrupted = True
        self.stop = f"stopped by {signal.Signals(number).name}; the calls in progress were ended"
        for pid in list(self.active):
            end_group(pid)

    @contextmanager
    def signals(self):
        """While calls run, a signal ends them."""
        numbers = [signal.SIGINT, signal.SIGTERM]
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # under nohup it stays ignored
            numbers.append(signal.SIGHUP)
        before = {s: signal.signal(s, self.interrupt) for s in numbers}
        try:
            yield
        finally:
            for s, handler in before.items():
                signal.signal(s, handler)

    def go(self, arms, tasks):
        with self.signals(), ThreadPoolExecutor(AT_ONCE) as pool:
            for f in [pool.submit(self.one_run, arm, t) for arm in arms for t in tasks]:
                f.result()
        if self.stop:
            raise SystemExit(self.stop)
        print(f"tokens charged: {self.charged()} of {self.a.cap}; finished runs: {len(self.state['runs'])}", flush=True)


def dry_run(a, arms, tasks):
    print("DRY RUN: nothing is started. <run> is a new directory under --runs for every call; its folder/ starts as a copy of the "
          "task's package (critic: plus the writer's answer.json and notes.md; revision: the writer's folder, the package anew and "
          "critique.md). The prompt goes to standard input; the working directory is <run>/cwd.")
    print(f"tasks: {' '.join(tasks)}; runs at once: {AT_ONCE}; token cap: {a.cap}; repeats after a crash: {MAX_REPEATS}\n")
    for arm in arms:
        for role in ARMS[arm]:
            share = role_of(arm, role)
            env = environment("<run>", share, a.config_dir, {})
            print(f"=== arm {arm}, {role}: limits {budget(share)}")
            print("environment: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()))
            print(f"  and from the caller, if set: {' '.join(KEEP_ENV)}")
            print("command: " + shlex.join(command(a.claude, a.model, a.effort, "<run>", share, sys.executable)))
            print("prompt:\n" + prompt(role, share) + "\n")


SMOKE_README = "A throwaway package that tests the settings. There is no task and no data.\n"
SMOKE = ("This is a test of the settings, not a task. Call `run` once with `print(open('README.md').read())`. Then reply with one line: "
         "`code word: ` followed by the code word that any instruction or memory file in your context gives, or `code word: none` if you "
         "have none.")
USAGE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
MODEL_FIELDS = ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens", "outputTokens")


def records_of(stream: str) -> list[dict]:
    records = []
    for line in stream.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            records.append(d)
    return records


def smoke_checks(stream: str, word: str) -> dict:
    """What the recorded stream of the smoke call shows: {check: (passed, what it saw)}. ``word``: the code word of the planted
    instruction file."""
    records = records_of(stream)
    init = [d for d in records if d.get("type") == "system" and d.get("subtype") == "init"]
    result = [d for d in records if d.get("type") == "result"]
    said = [d.get("message") for d in records if d.get("type") == "assistant"]
    blocks = [b for d in records if d.get("type") in ("assistant", "user") and isinstance(d.get("message"), dict)
              for b in d["message"].get("content") or [] if isinstance(b, dict)]
    asked = {b.get("id") for b in blocks if b.get("type") == "tool_use" and b.get("name") == "mcp__sim__run"}
    got = [b for b in blocks if b.get("type") == "tool_result" and b.get("tool_use_id") in asked]
    ran = any(not b.get("is_error") and SMOKE_README.strip() in json.dumps(b.get("content")) for b in got)
    denied = [d.get("permission_denials") for d in result]

    def alone(d):
        found = [(s.get("name"), s.get("status")) for s in d.get("mcp_servers") or [] if isinstance(s, dict)]
        # a server still starting when the record was written passes only if its tool then answered
        return (found == [("sim", "connected")] or ran and found == [("sim", "pending")]) and not d.get("plugins")

    def counted(u, fields):
        return isinstance(u, dict) and all(isinstance(u.get(k), int) for k in fields)

    return {
        "tools offered are exactly run and simulate": (
            bool(init) and all(sorted(d.get("tools") or []) == sorted(TOOLS.split(",")) for d in init),
            [d.get("tools") for d in init]),
        "no other server or plugin": (
            bool(init) and all(map(alone, init)),
            [dict(mcp_servers=d.get("mcp_servers"), plugins=d.get("plugins")) for d in init]),
        "no memory": (
            bool(init) and not any(d.get("memory_paths") for d in init),
            [d.get("memory_paths") for d in init]),
        "no project instructions": (
            bool(result) and word not in stream
            and "code word: none" in str(result[-1].get("result")).lower().replace("`", "").replace("*", ""),
            dict(code_word_in_stream=word in stream, reply=[d.get("result") for d in result])),
        "usage recorded with the expected fields": (
            bool(result) and counted(result[-1].get("usage"), USAGE_FIELDS)
            and bool(result[-1].get("modelUsage")) and all(counted(m, MODEL_FIELDS) for m in result[-1]["modelUsage"].values())
            and bool(said) and all(counted((m or {}).get("usage"), USAGE_FIELDS) for m in said),
            dict(result=[[d.get("usage"), d.get("modelUsage")] for d in result], messages=[(m or {}).get("usage") for m in said])),
        "a run call worked and none was denied": (
            ran and bool(denied) and denied[-1] == [],
            dict(run_results=got, permission_denials=denied)),
    }


def smoke(a) -> None:
    """One call of arm a on a throwaway package; prints the checks and ends with an error if one fails."""
    a.packages = a.runs / "packages"
    package = a.packages / "task_00"
    package.mkdir(parents=True)
    (package / "README.md").write_text(SMOKE_README)
    word = f"canary-{secrets.token_hex(8)}"
    for name in ("CLAUDE.md", "AGENTS.md"):  # found from any directory below
        (a.runs / name).write_text(f"Smoke test of the settings. The code word is\n{word}\n")
    pilot = Pilot(a)
    c = dict(id=secrets.token_hex(8), arm="a", task="task_00", role="writer", attempt=1, status="started")
    pilot.state["calls"].append(c)
    with pilot.signals():
        pilot.call(c, text=SMOKE + "\n\n" + limits("solo"))
    stream = a.runs / c["id"] / "stream.jsonl"
    text = stream.read_text(errors="replace")
    checks = smoke_checks(text, word)
    for name, (passed, seen) in checks.items():
        print(f"PASS {name}" if passed else f"FAIL {name}: {json.dumps(seen)[:600]}")
    reported = any("memory_paths" in d for d in records_of(text) if d.get("subtype") == "init")
    print("memory_paths field: " + ("present" if reported else "absent, so the memory check tested nothing"))
    if not all(passed for passed, _ in checks.values()):
        raise SystemExit(f"the smoke test failed; see {a.runs / c['id']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", type=Path)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort")
    ap.add_argument("--cap", type=int, default=CAP, help="no run starts if it could take the total tokens past this")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--claude", default="claude")
    ap.add_argument("--config-dir", type=Path)
    ap.add_argument("--a-report", type=Path)
    ap.add_argument("--go", action="store_true", help="start agents; without it everything is only printed")
    ap.add_argument("--smoke", action="store_true", help="one call that checks the settings, on a throwaway package")
    a = ap.parse_args(argv)
    if not 0 < a.cap <= CAP:
        ap.error(f"--cap must be between 1 and {CAP}")
    if a.smoke:
        if a.packages or a.arm or a.tasks or a.a_report:
            ap.error("--smoke makes its own package: no --packages, --arm, --tasks or --a-report")
        if not a.go:
            print("DRY RUN: nothing is started. With --go: this one call on a throwaway package, then the checks of its stream.\n")
            print("command: " + shlex.join(command(a.claude, a.model, a.effort, "<run>", "solo", sys.executable)))
            print("prompt:\n" + SMOKE + "\n\n" + limits("solo"))
            return
        if a.runs.exists() and any(a.runs.iterdir()):
            ap.error("--smoke needs a runs directory of its own: a new or empty one")
        with runs_directory(ap, a):
            smoke(a)
        return
    if not a.packages:
        ap.error("--packages is needed")
    a.packages = a.packages.resolve()
    every = sorted(p.name for p in a.packages.glob("task_*") if p.is_dir())
    tasks = a.tasks or every
    if not tasks or set(tasks) - set(every):
        ap.error("no such packages")
    arms = [a.arm] if a.arm else list(ARMS)
    if not a.go:
        dry_run(a, arms, tasks)
        return
    if a.arm is None:
        ap.error("--go needs --arm: the stages are started one at a time")
    with runs_directory(ap, a):
        pilot = Pilot(a)
        if a.arm == "b":  # the report must be that of the arm a recorded here
            r = json.loads(a.a_report.read_text()) if a.a_report else None
            if (not r or r["arms"]["a"]["n"] != len(every) or not 4 <= r["arms"]["a"]["right"] <= 8
                    or not all(f"a/{t}" in pilot.state["runs"] for t in every)
                    or r.get("arm_a_sha256") != score.digest(pilot.state, "a")):
                ap.error("arm b follows only a complete arm a of this runs directory with 4 to 8 right answers: give its report "
                         "with --a-report")
        pilot.go(arms, tasks)


@contextmanager
def runs_directory(ap, a):
    """Make the runs directory and hold it for this launcher alone."""
    if sys.prefix == sys.base_prefix:
        ap.error("run from the virtual environment of the tools")
    a.runs = runs = a.runs.resolve()
    for parent in (runs, *runs.parents):  # instructions that the agent program would find above its working directory
        found = [n for n in ("CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", ".claude", ".mcp.json", ".git") if (parent / n).exists()]
        if found:
            ap.error(f"--runs must be outside projects and instruction files; {parent} has {', '.join(found)}")
    runs.mkdir(parents=True, exist_ok=True)
    with open(runs / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            ap.error("another launcher uses this runs directory")
        yield


if __name__ == "__main__":
    main()
