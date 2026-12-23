"""usage: size.py GENOME.json : the score (bytes of the canonical genome) and the canonical text; no simulation"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import canonical  # noqa: E402

from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

raw = json.loads(Path(sys.argv[1]).read_text())
raw = raw.get("genome", raw)
raw.setdefault("name", "x")
raw.setdefault("seed", 0)
text = canonical(fj.FractalGenome.from_dict(raw))
print(len(text.encode()), text)
