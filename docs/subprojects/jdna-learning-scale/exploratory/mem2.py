"""memory.py with a ceiling c: derive it from memory.py. usage: mem2.py SEED PRE SLOW C OUT.json"""
import sys
from pathlib import Path
s = (Path(__file__).parent / "memory.py").read_text()
for a, b in (("float(sys.argv[3]), Path(sys.argv[4])", "float(sys.argv[3]), Path(sys.argv[5])"),
             ("    net = su.Net(lib, seed, su.GATED,", "    su.GATED = dict(su.GATED, ap=0.1 * float(sys.argv[4]) / 255)\n    net = su.Net(lib, seed, su.GATED,"),
             ("res = dict(seed=seed,", "res = dict(c=float(sys.argv[4]), seed=seed,")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
exec(compile(s, "memory2", "exec"))
