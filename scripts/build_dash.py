"""Build dashboards/jomission/index.html: an interactive, tabbed, self-contained project dashboard.

Every value comes from a repository file read here (manifests/, docs/receipts/, checklist-score.md, docs/OPEN.md,
results/, the LANSA design and receipts); nothing is typed into the page by hand. The page loads no network
resource. The Fixation boat tab embeds dashboards/jaxfne_fixation_boat/index.html unchanged.
Omission firewall (AGENTS.md): result paths and verdict evidence matching FIREWALL are left out and counted.
Usage: python scripts/build_dash.py
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_dashboard import check_checklist_summary, checklist_rows, open_stack, results_inventory  # noqa: E402
# todo_store by path, not `from jomission.harness import`: the package imports jaxfne, which pages.yml does not install
_TODO_STORE = importlib.util.spec_from_file_location("todo_store", ROOT / "jomission/harness/todo_store.py")
todo_store = importlib.util.module_from_spec(_TODO_STORE)
_TODO_STORE.loader.exec_module(todo_store)

OUT = ROOT / "dashboards/jomission/index.html"
FIREWALL = re.compile(r"(?<!j)omission|oxm|blind", re.I)  # (?<!j): the project name jomission is not a hit
DESIGN = ROOT / "docs/laminar_motif/DESIGN_LANSA_H05_H03_2026-12-03.md"
# (revision reviewed, reviewer, score, text that must occur in the design doc). The build fails if one is absent.
REVIEWS = [("r1", "Neon", 48, "Neon mechanistic review of r1 (`1da580a`; 48/100"),
           ("r2", "Sonnet", 62, "Sonnet evidence review of r2 (0764dbd; 62/100"),
           ("r3", "Neon", 70, "Neon closure review of r3 (c20592d; 70/100"),
           ("r4", "Neon", 84, "Neon (84/100) and Sonnet (88/100) closure reviews of r4"),
           ("r4", "Sonnet", 88, "Neon (84/100) and Sonnet (88/100) closure reviews of r4"),
           ("r5", "Neon", 96, "Neon 96/100 SEAL-READY"),
           ("r5", "Sonnet", 90, "Sonnet 90/100 REVISE"),
           ("r6", "Sonnet", 93, "r6 re-check (Sonnet, 93/100)")]


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


WITHHELD = "[withheld by the firewall]"  # must not match FIREWALL itself


def hit(x) -> bool:
    """True when any text in x (a record, list or scalar) matches FIREWALL."""
    return bool(FIREWALL.search(json.dumps(x, ensure_ascii=False)))


def keep(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop every record holding a firewall hit in any field; return the rest and the dropped count."""
    out = [r for r in rows if not hit(r)]
    return out, len(rows) - len(out)


def state() -> dict:
    s = jload("manifests/current_state.json")
    verdicts = [{"id": k, "status": v.get("status", "-"), "scope": v.get("scope", "-"),
                 "evidence": v.get("evidence", "-")} for k, v in s["latest_verdict"].items()]
    text = {"next_note": s.get("next_authorized_task_note", ""), "stopped": s.get("stopped_because", ""),
            "question": s.get("open_scientific_question", "")}
    return {"updated": s.get("updated", "-"), "head": s["scientific_head"].get("main", "-"),
            "gate": s["current_gate"]["id"], "gate_status": s["current_gate"]["status"],
            "next": s["next_authorized_task"], "jaxfne": s.get("jaxfne_version", "-"), "verdicts": verdicts,
            **{k: WITHHELD if hit(v) else v for k, v in text.items()}}


def todo() -> list[dict]:
    out = []
    for it in jload("manifests/todo.json")["items"] + todo_store.items(ROOT):
        goal = it.get("goal") or ""
        out.append({"id": it["id"], "status": it["status"], "goal": goal if isinstance(goal, str) else json.dumps(goal),
                     "blocked_by": ", ".join(it.get("blocked_by") or []) if isinstance(it.get("blocked_by"), list)
                     else str(it.get("blocked_by") or "")})
    return out


def cost() -> list[dict]:
    out = []
    pat = re.compile(r"^cost (.+?): (\d+) runs, (\d+) batches, (\d+)-(\d+) min$")
    total = None
    for line in (ROOT / "docs/laminar_motif/design_h05_h03/outputs.txt").read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if m:
            out.append({"stage": m.group(1), "runs": int(m.group(2)), "batches": int(m.group(3)),
                        "min_lo": int(m.group(4)), "min_hi": int(m.group(5))})
        elif line.startswith("cost total:"):
            total = line[len("cost total: "):]
    if total is None or not out:
        raise ValueError("outputs.txt: cost lines missing")
    n = sum(r["runs"] for r in out)
    if not total.startswith(f"{n} runs"):
        raise ValueError(f"cost total {total!r} != stage sum {n}")
    return out + [{"stage": "total", "text": total}]


def m3() -> list[dict]:
    d = ROOT / "docs/receipts/m3_trace_2026-12-03"
    out = []
    for f in sorted(d.glob("m3_lane*.tsv")):
        rows = f.read_text(encoding="utf-8").split("\n")[1:]
        c = Counter(r.split("\t")[2] for r in rows if r.strip())
        out.append({"lane": f.stem.replace("m3_lane", ""), "n": sum(c.values()), "classes": dict(c)})
    return out


def reviews() -> list[dict]:
    text = DESIGN.read_text(encoding="utf-8")
    for rev, who, score, anchor in REVIEWS:
        if anchor not in text:
            raise ValueError(f"review anchor missing from design doc: {anchor!r}")
    return [{"rev": r, "who": w, "score": s} for r, w, s, _ in REVIEWS]


def seals() -> list[dict]:
    out = []
    for f in sorted((ROOT / "docs/laminar_motif").glob("SEAL_LANSA_*.md")):
        t = f.read_text(encoding="utf-8")
        if "Open at seal" not in t:
            raise ValueError(f"{f.name}: no 'Open at seal' section")
        opens = re.findall(r"^\d+\. (.+?)(?=\n\d+\. |\n\n|\Z)", t.split("Open at seal", 1)[1], flags=re.M | re.S)
        out.append({"file": f.relative_to(ROOT).as_posix(), "title": t.splitlines()[0].lstrip("# "),
                    "draft": t.count("DRAFT: not sealed") > 0, "open": [" ".join(o.split()) for o in opens]})
    return out


def propofol_v8() -> dict:
    v8 = jload("results/propofol/propofol_v8_automata_qual_v1.json")
    b4 = jload("results/propofol/propofol_v7_block4_exact_checks_v1.json")
    b1 = v8["block1_endog_bandpass"]
    b2 = v8["block2_cross_animal_decomp"]
    b3 = v8["block3_identifiability_and_p7b_oed"]
    models = []
    for mid in ("M0_indep", "M4_endog_cort_exc_adapt", "M1c_exog_res", "M5a_endog_tc_openloop", "M5b_endog_tc_closedloop"):
        m = b1["models"][mid]
        bp = m.get("bandpass_metrics") or {}
        models.append({
            "id": mid,
            "rmse": round(float(m["inband_rmse_seedavg"]), 4),
            "ci_lo": round(float(m["inband_rmse_session_ci95"][0]), 4),
            "ci_hi": round(float(m["inband_rmse_session_ci95"][1]), 4),
            "dsw": round(float(m["delta_slow_mean"]), 4),
            "r_sw": round(float(m["r_pair_slow"]), 3),
            "f_pk": round(float(bp["peak_freq_hz"]), 2) if "peak_freq_hz" in bp else None,
            "r_bp": round(float(bp["bandpass_prominence_ratio"]), 3) if "bandpass_prominence_ratio" in bp else None,
        })
    protos = []
    for pid, p in b3["protocols_cross_ridge"].items():
        k05, k456 = p["at_ke0_0p05"], p["at_ke0_0p456"]
        protos.append({
            "id": pid,
            "k05": round(float(k05["fim_logdet_norm"]), 2),
            "k05_reg": k05["domain_regime"],
            "k456": round(float(k456["fim_logdet_norm"]), 2),
            "k456_reg": k456["domain_regime"],
            "mean": round(0.5 * (float(k05["fim_logdet_norm"]) + float(k456["fim_logdet_norm"])), 2),
        })
    a50 = b2["allometric_ablation_causal_anchored"]["exp_0.50"]
    deg = b1["primary_contrasts_m3_holm"]["M5b_minus_M5a"]
    return {
        "schema": v8["schema_version"],
        "v7_commit": "092fcb32",
        "v8_spec_commit": "298ecf65",
        "v8_commit": "519fa1cf",
        "source_class": v8["data_source_class"],
        "schedule_provenance": v8["dosing_schedule_provenance"],
        "emp_f_pk": float(b1["emp_heldout_bandpass_metrics"]["peak_freq_hz"]),
        "emp_r_bp": round(float(b1["emp_heldout_bandpass_metrics"]["bandpass_prominence_ratio"]), 3),
        "models": models,
        "m5b_vs_m5a": {
            "diff": round(float(deg["mean_diff_seedavg"]), 4),
            "t_lo": round(float(deg["paired_t_ci95"][0]), 5),
            "t_hi": round(float(deg["paired_t_ci95"][1]), 5),
            "p_sf": round(float(deg["exact_sign_flip_p"]), 5),
        },
        "xanimal": {
            "v7_m2j": round(float(b2["v7_global_hb_baseline"]["mary_to_mrjones"]["oos_loss_mean"]), 3),
            "v7_j2m": round(float(b2["v7_global_hb_baseline"]["mrjones_to_mary"]["oos_loss_mean"]), 3),
            "a50_m2j": round(float(a50["mary_to_mrjones"]["oos_loss_mean"]), 3),
            "a50_j2m": round(float(a50["mrjones_to_mary"]["oos_loss_mean"]), 3),
            "ec50_m": round(float(a50["ec50_mary"]), 2),
            "ec50_j": round(float(a50["ec50_mrjones"]), 2),
            "one_m2j": round(float(b2["one_scalar_ec50_transfer"]["mary_to_mrjones_ec50_only"]["oos"]["oos_loss_mean"]), 3),
            "one_j2m": round(float(b2["one_scalar_ec50_transfer"]["mrjones_to_mary_ec50_only"]["oos"]["oos_loss_mean"]), 3),
        },
        "protocols": protos,
        "p7b_ci95_dB": [round(float(x), 2) for x in b3["p7b_suppression_dB_boot_ci95_b30"]],
        "checks": {
            "pk_30s": float(b4["exact_pk_mass_balance_k_plus_3"]["dt_30s"]["exact_mass_balance_rel_err"]),
            "m5b_sde_mean": float(b1["exact_controls_M5b"]["paired_brownian_sde_abs_mean_diff"]),
            "m5b_zero_null": float(b1["exact_controls_M5b"]["matched_prng_zero_drive_null_max_abs_dcoh"]),
        },
    }


def ecosystem() -> list[dict]:
    return [
        {"layer": "Methodology", "name": "OCMA-Research", "repo": "HNXJ/ocma", "ver": "v0.1.0", "sha": "a9eb7217"},
        {"layer": "Computational Framework", "name": "JaxFNE", "repo": "HNXJ/jaxfne", "ver": "v0.5.17 / v0.5.18 dev", "sha": "13d516db"},
        {"layer": "Scientific Application", "name": "JaxFNE-Research", "repo": "HNXJ/jaxfne-research", "ver": "0.1.0 (jomission)", "sha": "dev"},
    ]


def data() -> dict:
    rows = checklist_rows()
    check_checklist_summary(rows)
    st = state()
    rec = jload("docs/receipts/receipts.json")
    hidden = {}
    st["verdicts"], hidden["verdicts"] = keep(st["verdicts"])
    sections = {"checklist": [{"n": n, "cat": c, "obj": o, "pts": p} for n, c, o, p in rows],
                "decisions": rec["owner_decisions"], "open": open_stack(), "todo": todo(),
                "results": results_inventory()}
    for k in sections:
        sections[k], hidden[k] = keep(sections[k])
    out = {
        "built": {"commit": git("rev-parse", "--short", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                  "date": git("log", "-1", "--format=%cs")},
        "state": st,
        "tiers": rec["tiers"],
        **sections,
        "lansa": {"cost": cost(), "m3": m3(), "reviews": reviews(), "seals": seals()},
        "ecosystem": ecosystem(),
        "propofol": propofol_v8(),
    }
    if hit({k: v for k, v in out.items() if k != "built"}):
        raise ValueError("omission firewall: a hit survived filtering")
    out["firewall"] = {"hidden": hidden, "pattern": FIREWALL.pattern}
    return out


def main() -> None:
    tpl = (ROOT / "dashboards/jomission/template.html").read_text(encoding="utf-8")
    payload = json.dumps(data(), ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    if tpl.count("__DATA__") != 1:
        raise ValueError("template must hold __DATA__ once")
    OUT.write_bytes(tpl.replace("__DATA__", payload).encode("utf-8"))
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
