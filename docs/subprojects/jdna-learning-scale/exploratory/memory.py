"""Exploratory (development seeds 1, 2, 3 only): protect a stored pair from single cues.

The gated rule moves W toward c*min(x_pre,1) at rate h. Here the rate is h only if x_pre >= PRE, else the slower rate SLOW.
SLOW = 0.1 is the rule of tests 7 to 9. After training and 1 s of rest: 100, then 400 single cues in random order, one every 600 ms.

usage: memory.py SEED PRE SLOW OUT.json"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

STUDY = Path("RESEARCH/docs/subprojects/jdna-learning-scale")
sys.path.insert(0, str(STUDY))
import surrogate as su  # noqa: E402

seed, pre, slow, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
c = (STUDY / "surrogate.c").read_text()
old = "if(h>0) d-=h*W[f];"
assert c.count(old) == 1
c = c.replace(old, f"if(h>0){{ d-=h*W[f]; if(x[ipre[e]]<{pre}f) d*={slow}f/h; }}")
with tempfile.TemporaryDirectory() as folder:
    (Path(folder) / "surrogate.c").write_text(c)
    here, su.HERE = su.HERE, Path(folder)
    lib = su.library(folder)
    su.HERE = here
    net = su.Net(lib, seed, su.GATED, 0.3, 173.0)

    def read(st, name):
        r = dict(net.bytes(st), **su.probe(net, st, 21000 + seed))
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
        return r

    st, _ = net.go(net.init(), [0] * 120, True)
    st, _ = net.go(st, [q for cue in su.PAIRED for q in [cue] * 10] * 60, True)
    st, _ = net.go(st, [0] * su.TICK, True)
    res = dict(seed=seed, pre=pre, slow=slow, trained=read(st, "trained"))
    rng, done = np.random.default_rng(23000 + seed), 0
    for n in (100, 400):
        order = rng.permutation([1, 2, 4, 8] * ((n - done) // 4))
        st, _ = net.go(st, [q for cue in order for q in [0] * 110 + [int(cue)] * 10], True)
        s, _ = net.go(st, [0] * su.TICK, True)
        res[f"after_{n}"], done = read(s, f"after {n} single cues"), n
out.write_text(json.dumps(res))
