"""memory.py with 57 inputs per cell and level at 14 levels (network of many.py: 0.45 nS, 167 pA, PV spread 25 %).

usage: mem5.py SEED PRE SLOW C ROUNDS OUT.json"""
import sys
from pathlib import Path

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import many  # noqa: E402

many.prepare(57, 0.25)
s = (Path(__file__).parent / "memory.py").read_text()
for a, b in (("float(sys.argv[3]), Path(sys.argv[4])", "float(sys.argv[3]), Path(sys.argv[6])"),
             ("    net = su.Net(lib, seed, su.GATED, 0.3, 173.0)",
              "    net = su.Net(lib, seed, dict(su.GATED, ap=0.1 * float(sys.argv[4]) / 255), 0.45, 167.0)"),
             ("for q in [cue] * 10] * 60, True)", "for q in [cue] * 10] * int(sys.argv[5]), True)"),
             ("res = dict(seed=seed,", "res = dict(c=float(sys.argv[4]), D=su.DEPTH, K=57, rounds=int(sys.argv[5]), e_pv=0.45, pv_pA=167.0, spread=0.25, seed=seed,")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
exec(compile(s, "memory5", "exec"))
