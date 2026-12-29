"""mem5.py with the E-to-PV conductance (nS), the PV current (pA) and its spread as arguments.

usage: mem6.py SEED PRE SLOW C ROUNDS E_PV PV_PA SPREAD OUT.json"""
import sys
from pathlib import Path

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import many  # noqa: E402

many.prepare(57, float(sys.argv[8]))
s = (Path(__file__).parent / "memory.py").read_text()
for a, b in (("float(sys.argv[3]), Path(sys.argv[4])", "float(sys.argv[3]), Path(sys.argv[9])"),
             ("    net = su.Net(lib, seed, su.GATED, 0.3, 173.0)",
              "    net = su.Net(lib, seed, dict(su.GATED, ap=0.1 * float(sys.argv[4]) / 255), float(sys.argv[6]), float(sys.argv[7]))"),
             ("for q in [cue] * 10] * 60, True)", "for q in [cue] * 10] * int(sys.argv[5]), True)"),
             ("res = dict(seed=seed,", "res = dict(c=float(sys.argv[4]), D=su.DEPTH, K=57, rounds=int(sys.argv[5]), e_pv=float(sys.argv[6]), pv_pA=float(sys.argv[7]), spread=float(sys.argv[8]), seed=seed,")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
exec(compile(s, "memory6", "exec"))
