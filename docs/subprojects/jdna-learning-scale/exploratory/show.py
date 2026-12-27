import json
from pathlib import Path
H = Path(__file__).parent
f = lambda r: f"in {r['in_group']:.2f} AB {r['A_B']:.2f} intoB {r['into_B']:.2f} CD {r['C_D']:.2f} x {r['cross']:.2f} | sd {r['sd']:.2f} B {r['B']:.2f}±{r['se_B']:.2f} D {r['D']:.2f} E {r['E']:.1f} PV {r['PV']:.1f}"
print("== memory")
for p in sorted((H / "memory").glob("*.json"), key=lambda p: (p.stem.split("_")[1:], p.stem)):
    r = json.loads(p.read_text())
    for k in ("trained", "after_100", "after_400"):
        print(f"{p.stem:18s} {k:9s} {f(r[k])}")
print("== depth")
for folder in ("scan", "scan2"):
    print("--", folder)
    runs = [(p.stem, json.loads(p.read_text())) for p in (H / folder).glob("*.json")]
    for name, r in sorted(runs, key=lambda q: (q[1]["arm"], q[1]["K"], q[1]["D"], q[0])):
        for a in r["after"]:
            print(f"{name:28s} {a['s']:2d}s {f(a)}")
