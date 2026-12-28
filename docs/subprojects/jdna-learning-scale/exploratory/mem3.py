"""memory.py at depth D with other inhibition. usage: mem3.py SEED PRE SLOW C D EPV PV OUT.json"""
import sys
from pathlib import Path
s = (Path(__file__).parent / "memory.py").read_text()
for a, b in (("float(sys.argv[3]), Path(sys.argv[4])", "float(sys.argv[3]), Path(sys.argv[8])"),
             ("    net = su.Net(lib, seed, su.GATED, 0.3, 173.0)",
              "    su.GATED = dict(su.GATED, ap=0.1 * float(sys.argv[4]) / 255)\n    su.DEPTH = int(sys.argv[5])\n"
              "    net = su.Net(lib, seed, su.GATED, float(sys.argv[6]), float(sys.argv[7]))"),
             ("res = dict(seed=seed,", "res = dict(c=float(sys.argv[4]), D=su.DEPTH, e_pv=float(sys.argv[6]), pv_pA=float(sys.argv[7]), seed=seed,")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
exec(compile(s, "memory3", "exec"))
