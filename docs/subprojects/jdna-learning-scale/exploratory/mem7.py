"""Exploratory (development seeds 1 to 6): memory.py at 57 inputs, 240 rounds, c 4 bytes, 0.45 nS, 167 pA, 96 cues per reading.

ARM: protect (full rate only at a source trace >= 1.0, else 0.001), old (one rate), unpaired (protect, single cues in training).
usage: mem7.py ARM SEED SPREAD OUT.json"""
import inspect
import sys
from pathlib import Path

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import many  # noqa: E402

arm, seed, spread, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
slow = {"protect": "0.001", "old": "0.1", "unpaired": "0.001"}[arm]
cues = "su.ALONE" if arm == "unpaired" else "su.PAIRED"


def swap(s, pairs):
    for a, b in pairs:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    return s


many.prepare(57, spread)
su = many.su
exec(swap(inspect.getsource(su.probe), [("for _ in range(6)", "for _ in range(24)")]), su.__dict__)
s = swap((Path(__file__).parent / "memory.py").read_text(), [
    ("    net = su.Net(lib, seed, su.GATED, 0.3, 173.0)",
     "    net = su.Net(lib, seed, dict(su.GATED, ap=0.1 * 4 / 255), 0.45, 167.0)"),
    ("[q for cue in su.PAIRED for q in [cue] * 10] * 60, True)", f"[q for cue in {cues} for q in [cue] * 10] * 240, True)"),
    ("res = dict(seed=seed,", f"res = dict(arm={arm!r}, c=4, D=su.DEPTH, K=57, rounds=240, e_pv=0.45, pv_pA=167.0, spread={spread}, cues=96, seed=seed,"),
])
sys.argv = [sys.argv[0], str(seed), "1.0", slow, out]
exec(compile(s, "memory7", "exec"))
