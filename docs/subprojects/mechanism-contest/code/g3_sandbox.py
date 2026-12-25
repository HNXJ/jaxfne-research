"""Run a Python script in bwrap: no network, only the Python environment, system libraries and the task folder.

    python g3_sandbox.py TASK_FOLDER SCRIPT [--timeout-s 600]

Needs bwrap and a user systemd (memory, CPU and process-count limits of a transient scope). Run it from the virtual environment that
the script may use. The folder appears as /task, the environment as /venv. The script gets no environment variable of the caller,
cannot use the kernel keyrings, and is killed when the folder grows past its limits or the disk runs low. What a script added to a
folder that it left over its limits is removed again, so that call after call cannot make the folder grow; this does not restore
earlier files that it rewrote, renamed or removed, and the result names those that were cut back or are gone. Also here: reading and
writing files of a folder that a sandboxed script could write to, without following its links.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import os
import platform
import secrets
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MEM_GB, CPUS = 8, 2
OUTPUT_CHARS = 20_000
FILE_BYTES = 256 * 2 ** 20  # largest file a script may write
COPY_BYTES = 512 * 2 ** 20
FOLDER_BYTES, FOLDER_ENTRIES = 2 * 2 ** 30, 10_000  # the task folder in total: size, and number of files and folders
FOLDER_DEPTH = 32  # a deeper folder cannot be measured and counts as over the limit
FREE_BYTES = 10 * 2 ** 30  # what must stay free on the disk of the folder
POLL_S = 0.5
# audit number of the machine and its numbers of add_key, request_key and keyctl
KEY_CALLS = dict(x86_64=(0xC000003E, (248, 249, 250)), aarch64=(0xC00000B7, (217, 218, 219)))


def no_keyrings() -> bytes:
    """A seccomp program for bwrap: the three keyring calls fail with EPERM. Without it the session keyring of the caller is open to
    every sandbox, and through it sandboxes reach each other and the host."""
    arch, calls = KEY_CALLS[platform.machine()]
    load, equal, at_least, ret = 0x20, 0x15, 0x35, 0x06
    deny = len(calls) + 1  # instructions from the first test of the number to the refusal
    rows = [(load, 0, 0, 4), (equal, 1, 0, arch), (ret, 0, 0, 0x80000000),  # another architecture: kill
            (load, 0, 0, 0), (at_least, deny, 0, 0x40000000),  # the x32 numbers of x86_64
            *[(equal, len(calls) - i, 0, n) for i, n in enumerate(calls)],
            (ret, 0, 0, 0x7FFF0000), (ret, 0, 0, 0x00050000 | errno.EPERM)]
    return b"".join(struct.pack("=HBBI", *r) for r in rows)


def options(folder, seccomp_fd: int) -> list[str]:
    """The bwrap options. They go through a file descriptor: on the command line, /proc/1/cmdline would show their host paths."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("run from a virtual environment: it is the only Python the sandbox sees")
    python = os.path.realpath(os.path.join(sys.prefix, "bin", "python"))
    cmd = ["--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--clearenv",
           "--seccomp", str(seccomp_fd)]
    for lib in ("/usr/lib", "/usr/lib64"):
        cmd += ["--ro-bind-try", lib, lib]
    cmd += ["--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--ro-bind", python, python,
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    if python != "/usr/bin/python3":
        cmd += ["--symlink", python, "/usr/bin/python3"]
    env = dict(HOME="/tmp", PATH="/venv/bin:/usr/bin", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd + ["--ro-bind", sys.prefix, "/venv", "--proc", "/proc", "--ro-bind", "/dev/null", "/proc/keys", "--dev", "/dev",
                  "--tmpfs", "/tmp", "--bind", os.path.abspath(folder), "/task", "--chdir", "/task", "--remount-ro", "/"]


def command(unit: str, mem_gb: float, cpus: int, args_fd: int) -> list[str]:
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}", "-p", f"MemoryMax={int(mem_gb * 2 ** 30)}",
            "-p", "MemorySwapMax=0", "-p", f"CPUQuota={100 * cpus}%", "-p", "TasksMax=256", "--",
            # prlimit and not preexec_fn: a fork with hooks can deadlock a caller that has jax loaded
            "prlimit", f"--fsize={FILE_BYTES}", "--",
            # env -i: --clearenv clears the environment of the child only, and /proc/1/environ would show that of bwrap itself
            "/usr/bin/env", "-i", "/usr/bin/bwrap", "--args", str(args_fd), "/venv/bin/python", "-"]


def _size(s: os.stat_result) -> int:
    return max(s.st_size, s.st_blocks * 512) if stat.S_ISREG(s.st_mode) else s.st_blocks * 512


def folder_size(folder, seen: dict | None = None) -> tuple[int, int] | None:
    """(bytes, files and folders) below ``folder``, links not followed; None if it is too deep or cannot be listed. ``seen`` receives
    every entry by its path in the folder, as (type, length, bytes)."""
    size = entries = 0

    def walk(fd, depth, prefix):
        nonlocal size, entries
        with os.scandir(fd) as found:
            for e in found:
                try:
                    s = e.stat(follow_symlinks=False)
                    entries += 1
                    size += _size(s)
                    if seen is not None:
                        seen[prefix + e.name] = (stat.S_IFMT(s.st_mode), s.st_size, _size(s))
                    if stat.S_ISDIR(s.st_mode):
                        if depth >= FOLDER_DEPTH:
                            raise OSError(errno.ELOOP, "too deep")
                        sub = os.open(e.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            walk(sub, depth + 1, f"{prefix}{e.name}/")
                        finally:
                            os.close(sub)
                except (FileNotFoundError, NotADirectoryError):
                    pass  # removed or replaced meanwhile

    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            walk(fd, 0, "")
        finally:
            os.close(fd)
    except OSError:
        return None
    return size, entries


def over_limit(folder, allowed: tuple[int, int] | None = None) -> str | None:
    """Why nothing more may be written, or None. ``allowed``: (bytes, entries) in place of the limits of the folder."""
    if shutil.disk_usage(folder).free < FREE_BYTES:
        return "the disk is nearly full"
    most = allowed or (FOLDER_BYTES, FOLDER_ENTRIES)
    now = folder_size(folder)
    if now is None or now[0] > most[0] or now[1] > most[1]:
        return (f"the task folder is over its limit of {FOLDER_BYTES / 2 ** 30:.3g} GiB, {FOLDER_ENTRIES} files and folders and "
                f"{FOLDER_DEPTH} levels, all of them readable")
    return None


def _open_directory(name, dir_fd: int | None = None) -> int:
    """Open a directory of ours, not through a link, after giving back the rights that a script may have taken from it."""
    mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
    os.chmod(name, stat.S_IMODE(mode) | 0o700, dir_fd=dir_fd)
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)


def remove_added(folder, before: dict, keep=()) -> tuple[list[str], list[str]]:
    """Take back what a script added to ``folder``: an entry that was not in ``before`` (``seen`` of folder_size) or has another type
    now is removed, a file that grew is cut to its earlier length; the names in ``keep`` stay if they are new. For use when the
    script's processes are gone. Links are not followed. A new tree of any depth is taken apart from the top, one level at a time.
    Returns the paths of the files that were cut and of the earlier files that are no longer there."""
    cut = []
    top = _open_directory(folder)
    kept, doomed = [""], []  # directories that stay (path with a final /), and new ones, all moved to the top

    def remove(name, dir_fd, mode):
        if not stat.S_ISDIR(mode):
            os.unlink(name, dir_fd=dir_fd)
            return
        os.close(_open_directory(name, dir_fd))  # moving a directory needs the right to write to it
        new = f".removed-{secrets.token_hex(8)}"
        os.rename(name, new, src_dir_fd=dir_fd, dst_dir_fd=top)
        doomed.append(new)

    try:
        while kept:
            prefix = kept.pop()
            d = _open_directory(prefix or ".", top)
            try:
                for name in os.listdir(d):
                    s = os.stat(name, dir_fd=d, follow_symlinks=False)
                    old = before.get(prefix + name)
                    if old is None and prefix + name in keep:
                        continue
                    if old is None or old[0] != stat.S_IFMT(s.st_mode):
                        remove(name, d, s.st_mode)
                    elif stat.S_ISDIR(s.st_mode):
                        kept.append(f"{prefix}{name}/")
                    elif stat.S_ISREG(s.st_mode) and (s.st_size > old[1] or _size(s) > old[2]):
                        os.chmod(name, stat.S_IMODE(s.st_mode) | 0o200, dir_fd=d)
                        fd = os.open(name, os.O_WRONLY | os.O_NOFOLLOW, dir_fd=d)
                        try:
                            os.ftruncate(fd, old[1])
                        finally:
                            os.close(fd)
                        if s.st_size > old[1]:
                            cut.append(prefix + name)
            finally:
                os.close(d)
        while doomed:
            gone = doomed.pop()
            d = _open_directory(gone, top)
            try:
                for name in os.listdir(d):
                    remove(name, d, os.stat(name, dir_fd=d, follow_symlinks=False).st_mode)
            finally:
                os.close(d)
            os.rmdir(gone, dir_fd=top)
    finally:
        os.close(top)
    lost = [p for p, (kind, *_) in before.items() if not stat.S_ISDIR(kind) and not os.path.lexists(os.path.join(folder, p))]
    return sorted(cut), sorted(lost)


def _names(paths: list[str], most: int = 10) -> str:
    text = ", ".join(paths[:most]) + (f" and {len(paths) - most} more" if len(paths) > most else "")
    return text.encode(errors="replace").decode()  # a name need not be valid UTF-8


def _clip(fh) -> str:
    """Head and tail of a captured stream."""
    size = fh.seek(0, os.SEEK_END)
    fh.seek(0)
    if size <= OUTPUT_CHARS:
        return fh.read().decode(errors="replace")
    head = fh.read(OUTPUT_CHARS * 3 // 4)
    fh.seek(size - OUTPUT_CHARS // 4)
    return f"{head.decode(errors='replace')}\n[... {size - OUTPUT_CHARS} bytes left out ...]\n{fh.read().decode(errors='replace')}"


def run(code: str, folder, *, timeout_s: float, mem_gb: float = MEM_GB, cpus: int = CPUS, stop=None, keep=(), lock=None) -> dict:
    """Run ``code`` with ``folder`` as working directory. The whole process tree is gone when this returns. ``disk`` in the result
    says why the script was killed or left the folder over its limit; ``returncode`` is None if it was not started. Setting the event
    ``stop`` kills the script. ``keep``: names that others write into the folder meanwhile, holding ``lock``; they are not removed."""
    unit = f"sandbox-{secrets.token_hex(8)}"
    env = {k: os.environ[k] for k in ("PATH", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR") if k in os.environ}
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if shutil.disk_usage(folder).free < FREE_BYTES:
        return dict(returncode=None, timed_out=False, disk="the disk is nearly full", stdout="", stderr="")
    before = {}
    start = folder_size(folder, before)
    # a folder that is over its limit already may still be cleaned: only growth is refused
    allowed = (max(FOLDER_BYTES, start[0]), max(FOLDER_ENTRIES, start[1])) if start else None
    timed_out, disk = False, None
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, \
            tempfile.TemporaryFile() as args, tempfile.TemporaryFile() as keys:
        keys.write(no_keyrings())
        args.write(b"".join(os.fsencode(o) + b"\0" for o in options(folder, keys.fileno())))
        src.write(code.encode())
        for fh in (src, args, keys):
            fh.seek(0)
        p = subprocess.Popen(command(unit, mem_gb, cpus, args.fileno()), stdin=src, stdout=out, stderr=err, env=env,
                             pass_fds=(args.fileno(), keys.fileno()), start_new_session=True)
        end = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    p.wait(max(0.0, min(POLL_S, end - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= end:
                        timed_out = True
                        break
                    if stop is not None and stop.is_set():
                        break
                    disk = over_limit(folder, allowed)
                    if disk:
                        break
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)  # bwrap dies, and with it the process namespace
                subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", f"{unit}.scope"], env=env, capture_output=True)
                p.wait()
        disk = disk or over_limit(folder, allowed)
        now = folder_size(folder)
        if allowed and (now is None or now[0] > allowed[0] or now[1] > allowed[1]):
            with lock or contextlib.nullcontext():
                cut, lost = remove_added(folder, before, keep)
            disk = f"{disk}; what the script added to the folder was removed"
            disk += f"; cut back to their earlier length: {_names(cut)}" if cut else ""
            disk += f"; earlier files no longer there: {_names(lost)}" if lost else ""
            disk += "; check answer.json and your other files" if cut or lost else ""
        return dict(returncode=p.returncode, timed_out=timed_out, disk=disk, stdout=_clip(out), stderr=_clip(err))


def write_file(folder, name: str, data: bytes) -> None:
    """Put ``data`` at ``folder/name``. A link or a file planted there is replaced, never followed."""
    d = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    tmp = f".tmp-{secrets.token_hex(8)}"
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=d), "wb") as fh:
            fh.write(data)
        try:
            os.replace(tmp, name, src_dir_fd=d, dst_dir_fd=d)
        except OSError:
            os.unlink(tmp, dir_fd=d)
            raise
    finally:
        os.close(d)


def read_file(path, limit: int) -> bytes | None:
    """Contents of a regular file of at most ``limit`` bytes that is not a link; else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as fh:
        s = os.fstat(fd)
        return fh.read(limit) if stat.S_ISREG(s.st_mode) and s.st_size <= limit else None


def copy_folder(src, dst, skip=()) -> None:
    """Copy the directories and regular files of ``src``; links, special files, the top-level names in ``skip`` and folders below
    FOLDER_DEPTH levels are left out."""
    left = COPY_BYTES
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target = Path(dst) / rel
        target.mkdir(parents=True, exist_ok=True)
        if rel == ".":
            dirs[:], files = [d for d in dirs if d not in skip], [f for f in files if f not in skip]
        deep = rel != "." and rel.count(os.sep) + 1 >= FOLDER_DEPTH
        dirs[:] = [] if deep else [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for f in files:
            data = read_file(os.path.join(root, f), left)
            if data is not None:
                left -= len(data)
                write_file(target, f, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("script", type=Path)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    a = ap.parse_args()
    r = run(a.script.read_text(), a.folder, timeout_s=a.timeout_s)
    sys.stdout.write(r["stdout"])
    sys.stderr.write(r["stderr"])
    if r["disk"]:
        print(r["disk"], file=sys.stderr)
    sys.exit(124 if r["timed_out"] else 1 if r["disk"] else r["returncode"])


if __name__ == "__main__":
    main()
