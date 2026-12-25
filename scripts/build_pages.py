"""Jomission Pages atlas generator (workstream B, read-only publication layer).

Reads: site-src/ (manifest, templates, pages, style.css),
       results/<allowlisted>.json, manifests/<allowlisted>.json,
       docs/_static/plotly/<allowlisted>.html.
Writes: ONLY into --out (default site/).
Never runs simulations. Never writes outside --out.
Deterministic: sorted keys, fixed number formatting, no timestamps.
Commit identity via git rev-parse (override JOMISSION_PAGES_COMMIT for tests).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "site-src")
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_atlas_data  # noqa: E402

STATUS_COLOR = {
    "PASS": "#4ade80",
    "FAIL": "#f43f5e",
    "LOCKED": "#8b949e",
    "SUPERSEDED": "#94a3b8",
}

EVIDENCE_BADGE = '<span class="badge badge-{e}">{e}</span>'


def esc(x):
    return html.escape(str(x), quote=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def repo_commit():
    new_val = (os.environ.get("JAXFNE_RESEARCH_PAGES_COMMIT") or "").strip() or None
    old_val = (os.environ.get("JOMISSION_PAGES_COMMIT") or "").strip() or None
    if new_val is not None and old_val is not None and new_val != old_val:
        raise ValueError(
            f"conflicting JAXFNE_RESEARCH_PAGES_COMMIT={new_val!r} and JOMISSION_PAGES_COMMIT={old_val!r}"
        )
    override = new_val or old_val
    if override:
        return override
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "not recorded"


def fmt(x, digits=4):
    if x is None:
        return "not recorded"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return esc(x)


def svg_open(w, h, title):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">'
        f"<title>{esc(title)}</title>"
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#0d1117"/>'
    )


def svg_line_chart(series, w=560, h=300, title="", xlabel="", ylabel="", xlog=False, colors=None):
    """series: list of (label, xs, ys). Hand-rolled deterministic SVG."""
    colors = colors or ["#38bdf8", "#4ade80", "#fb923c", "#c084fc", "#f43f5e"]
    pad_l, pad_r, pad_t, pad_b = 64, 16, 14, 40
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    allx = [x for _, xs, _ in series for x in xs]
    ally = [y for _, _, ys in series for y in ys]
    if not allx or not ally:
        return svg_open(w, h, title) + "</svg>"
    import math

    if xlog:
        allx = [max(x, 1e-12) for x in allx]
        lx0, lx1 = math.log10(min(allx)), math.log10(max(allx))
        span = (lx1 - lx0) or 1.0

        def sx(x):
            return pad_l + (math.log10(max(x, 1e-12)) - lx0) / span * iw
    else:
        x0, x1 = min(allx), max(allx)
        span = (x1 - x0) or 1.0

        def sx(x):
            return pad_l + (x - x0) / span * iw

    y0, y1 = min(0.0, min(ally)), max(ally)
    yspan = (y1 - y0) or 1.0

    def sy(y):
        return pad_t + ih - (y - y0) / yspan * ih

    s = [svg_open(w, h, title)]
    desc = "; ".join(
        f"{label}: " + ",".join(f"({x:.4g},{y:.4g})" for x, y in zip(xs, ys))
        for label, xs, ys in series
    )
    s.append(f"<desc>source values: {esc(desc)}</desc>")
    s.append(f'<text x="{pad_l}" y="{h - 8}" fill="#8b949e" font-size="12">{esc(xlabel)}</text>')
    s.append(f'<text x="10" y="{pad_t + 10}" fill="#8b949e" font-size="12">{esc(ylabel)}</text>')
    for (label, xs, ys), c in zip(series, colors):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
        for x, y in zip(xs, ys):
            s.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{c}" '
                f'data-x="{x:.4g}" data-y="{y:.4g}"/>'
            )
    lx = pad_l
    for (label, _, _), c in zip(series, colors):
        s.append(
            f'<circle cx="{lx}" cy="18" r="4" fill="{c}"/>'
            f'<text x="{lx + 8}" y="22" fill="#c9d1d9" font-size="12">{esc(label)}</text>'
        )
        lx += 8 + len(label) * 7 + 18
    return "".join(s) + "</svg>"


def svg_gate_graph(gates, historical, w=900, h=None):
    n = len(gates)
    bw, bh, gap, pad = 150, 54, 26, 20
    h = pad * 2 + bh + (60 if historical else 0)
    s = [svg_open(w, h, "gate graph")]
    x = pad
    for g in gates:
        color = STATUS_COLOR.get(g["status"], "#8b949e")
        s.append(
            f'<rect x="{x}" y="{pad}" width="{bw}" height="{bh}" rx="6" '
            f'fill="#161b22" stroke="{color}" stroke-width="2"/>'
        )
        s.append(
            f'<text x="{x + bw / 2}" y="{pad + 22}" fill="#c9d1d9" font-size="11" '
            f'text-anchor="middle">{esc(g["label"])}</text>'
        )
        s.append(
            f'<text x="{x + bw / 2}" y="{pad + 42}" fill="{color}" font-size="12" '
            f'text-anchor="middle" font-weight="bold">{esc(g["status"])}</text>'
        )
        x += bw + gap
    if historical:
        gh = historical[0]
        y0 = pad + bh + 24
        s.append(
            f'<text x="{pad}" y="{y0}" fill="#94a3b8" font-size="12">Historical (not current): '
            f"{esc(gh['label'])} — {esc(gh['status'])}. {esc(gh.get('note', ''))}</text>"
        )
    return "".join(s) + "</svg>"


def render_gate_graph(ctx):
    svg = svg_gate_graph(ctx["manifest"]["gates"], ctx["manifest"].get("gates_historical", []))
    return "assets/svg/gate_graph.svg", svg


def _probe_rows(nt):
    order = ["rest", "below", "transition", "active", "above"]
    rows = []
    for name in order:
        r = nt.get(name)
        if isinstance(r, dict):
            rows.append((name, r))
    return rows


def render_g_curve(ctx):
    nt = load_json(os.path.join(REPO, "results", "native_transformation.json"))
    rows = _probe_rows(nt)
    xs = [r["rate"] for _, r in rows]
    ws = [r["w"] for _, r in rows]
    svg = svg_line_chart(
        [("w_EE(rate)", xs, ws)],
        title="native EE efficacy vs rate",
        xlabel="driver rate (Hz)",
        ylabel="w_EE (native units)",
    )
    return "assets/svg/g_curve.svg", svg


def render_i_curve(ctx):
    nt = load_json(os.path.join(REPO, "results", "native_transformation.json"))
    rows = _probe_rows(nt)
    xs = [r["rate"] for _, r in rows]
    cur = [r["I_exact"] for _, r in rows]
    svg = svg_line_chart(
        [("I_EE(rate)", xs, cur)],
        title="realized EE current vs rate",
        xlabel="driver rate (Hz)",
        ylabel="I_EE (exact offline, a.u.)",
        colors=["#4ade80"],
    )
    return "assets/svg/i_curve.svg", svg


def render_f_curves(ctx):
    b1 = load_json(os.path.join(REPO, "results", "battery_b1.json"))
    series = []
    for c in ("E", "PV", "SST", "VIP"):
        f = b1["F"][c]
        series.append((c, f["I"], f["r"]))
    svg = svg_line_chart(
        series,
        title="single-cell F-I per class (fresh)",
        xlabel="input current (a.u.)",
        ylabel="rate (Hz)",
    )
    return "assets/svg/f_curves.svg", svg


def render_susceptibility(ctx):
    su = load_json(os.path.join(REPO, "results", "susceptibility.json"))
    curve = su["curve"]
    xs = sorted(float(k) for k in curve)
    ys = [curve[str(x) if str(x) in curve else x] for x in xs]
    svg = svg_line_chart(
        [("V4 rate", xs, ys)],
        title="V4 dose-response (direct current)",
        xlabel="added current (units)",
        ylabel="V4 rate (Hz)",
        colors=["#fb923c"],
    )
    return "assets/svg/susceptibility.svg", svg


def render_attractor_diagram(ctx):
    at = load_json(os.path.join(REPO, "results", "attractor_solve.json"))
    fp = at["solution"]["fp"]
    w, h = 560, 320
    pad = 56
    x0, x1 = 0.0, 40.0

    def sx(r):
        return pad + (r - x0) / (x1 - x0) * (w - pad - 20)

    s = [svg_open(w, h, "reduced attractor schematic (derived diagram)")]
    s.append(f'<text x="{pad}" y="{h - 12}" fill="#8b949e" font-size="12">rE (Hz)</text>')
    for lo, hi, label in [(2, 4, "lower separatrix"), (25, 35, "upper separatrix")]:
        s.append(
            f'<rect x="{sx(lo):.1f}" y="30" width="{sx(hi) - sx(lo):.1f}" height="{h - 80}" '
            f'fill="#fb923c" opacity="0.18"/>'
        )
        s.append(
            f'<text x="{(sx(lo) + sx(hi)) / 2:.1f}" y="24" fill="#fb923c" font-size="11" '
            f'text-anchor="middle">{label}</text>'
        )
    s.append(f'<circle cx="{sx(0):.1f}" cy="{h - 60:.1f}" r="6" fill="#8b949e"/>')
    s.append(
        f'<text x="{sx(0):.1f}" y="{h - 44:.1f}" fill="#8b949e" font-size="11" '
        f'text-anchor="middle">silent co-attractor</text>'
    )
    s.append(f'<circle cx="{sx(fp[0]):.1f}" cy="120" r="7" fill="#4ade80"/>')
    s.append(
        f'<text x="{sx(fp[0]):.1f}" y="104" fill="#4ade80" font-size="12" '
        f'text-anchor="middle">active fp ({fp[0]}, {fp[1]})</text>'
    )
    s.append(
        f'<text x="{sx(fp[0]):.1f}" y="140" fill="#8b949e" font-size="11" '
        f'text-anchor="middle">maxRe {at["solution"]["maxRe"]}, capture {at["solution"]["capture"]}</text>'
    )
    return "assets/svg/attractor.svg", "".join(s) + "</svg>"


def render_prep_transition(ctx):
    series = []
    for tag, s in (("s50p0", 50), ("s54p0", 54), ("s57p0", 57), ("s61p0", 61)):
        try:
            d = load_json(os.path.join(REPO, "results", f"s9_init_{tag}_P1.json"))
        except FileNotFoundError:
            continue
        scan = d.get("prep_scan", [])
        xs = [r["amp"] for r in scan]
        ys = [r["rate"] for r in scan]
        series.append((f"s_E={s}", xs, ys))
    svg = svg_line_chart(
        series,
        title="prep steering: settled E rate vs drive amp",
        xlabel="prep drive amp (E cells)",
        ylabel="settled E rate (Hz)",
    )
    return "assets/svg/prep_transition.svg", svg


def render_ladder_outcome(ctx):
    series = []
    for tag, s in (("s50p0", 50), ("s54p0", 54), ("s57p0", 57), ("s61p0", 61)):
        xs, ys = [], []
        for T in (0.5, 1.0, 2.0, 4.0, 8.0):
            try:
                d = load_json(os.path.join(REPO, "results", f"b_ladder_{tag}_{T}.json"))
            except FileNotFoundError:
                continue
            xs.append(T)
            ys.append(d.get("rE_release", 0.0))
        series.append((f"s_E={s}", xs, ys))
    svg = svg_line_chart(
        series,
        title="duration ladder: release E rate vs drive duration",
        xlabel="prep duration T (s)",
        ylabel="release E rate (Hz)",
    )
    return "assets/svg/ladder_outcome.svg", svg


RENDERERS = {
    "gate_graph": render_gate_graph,
    "g_curve": render_g_curve,
    "i_curve": render_i_curve,
    "f_curves": render_f_curves,
    "susceptibility": render_susceptibility,
    "attractor_diagram": render_attractor_diagram,
    "prep_transition": render_prep_transition,
    "ladder_outcome": render_ladder_outcome,
}


def panel_html(panel, inner, commit):
    ev = panel.get("evidence_class", "not recorded")
    src = panel.get("source") or "manifest state specification"
    status = panel.get("status")
    badge = EVIDENCE_BADGE.format(e=esc(ev))
    title = esc(panel.get("title", panel.get("id", "panel")))
    foot = f"Evidence class: {esc(ev)} · Source: <code>{esc(src)}</code> · commit <code>{esc(commit)}</code>"
    if status:
        foot += f" · Status: {esc(status)}"
    return (
        f'<section class="panel" id="{esc(panel.get("id", ""))}">'
        f"<h3>{badge}{title}</h3>{inner}"
        f'<footer class="panel-foot">{foot}</footer></section>'
    )


def render_table(panel, ctx):
    src = panel.get("source")
    data = load_json(os.path.join(REPO, src)) if src else {}
    keys = panel.get("keys", [])
    # List-of-dicts value renders as a multi-row table.
    for k in keys:
        v = data
        for part in k.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
            cols = sorted({c for r in v for c in r})
            th = "".join(f"<th>{esc(c)}</th>" for c in cols)
            trs = "".join(
                "<tr>" + "".join(f"<td>{esc(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                for r in v
            )
            return f'<table class="data"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'
    rows = []
    for k in keys:
        v = data
        for part in k.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if v is None:
            raise ValueError(f"panel {panel.get('id')}: key {k!r} missing in {src}")
        rows.append((k, v))
    trs = "".join(
        f"<tr><td><code>{esc(k)}</code></td><td>{fmt(v) if not isinstance(v, (dict, list)) else esc(json.dumps(v, sort_keys=True))}</td></tr>"
        for k, v in rows
    )
    return f'<table class="data"><thead><tr><th>quantity</th><th>value</th></tr></thead><tbody>{trs}</tbody></table>'


def render_lineage(ctx):
    edges = ctx["manifest"].get("lineage_edges", [])
    rows = []
    for e in edges:
        c = e["commit"]
        r = subprocess.run(["git", "cat-file", "-e", c], cwd=REPO, capture_output=True)
        if r.returncode != 0:
            raise ValueError(f"lineage edge references unknown commit {c!r}")
        subject = subprocess.run(
            ["git", "log", "-1", "--format=%s", c],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        rows.append((c, subject, e.get("gate", ""), e.get("verdict", ""), e.get("evidence", "")))
    trs = "".join(
        f"<tr><td><code>{esc(c)}</code></td><td>{esc(s)}</td>"
        f"<td>{esc(g)}</td><td>{esc(v)}</td><td><code>{esc(e)}</code></td></tr>"
        for c, s, g, v, e in rows
    )
    return (
        f'<table class="data"><thead><tr><th>commit</th><th>subject</th>'
        f"<th>gate</th><th>verdict</th><th>evidence</th></tr></thead>"
        f"<tbody>{trs}</tbody></table>"
    )


def check_vocabulary(manifest):
    """Every published evidence class and status comes from manifests/vocabulary.json.

    A label with no vocabulary home fails the build (surfaced, never invented).
    """
    vocab = load_json(os.path.join(REPO, "manifests", "vocabulary.json"))
    classes, labels = set(vocab["evidence_classes"]), set(vocab["status_labels"])

    def check(where, ec, st):
        if ec not in classes:
            raise ValueError(f"{where}: evidence_class {ec!r} not in manifests/vocabulary.json")
        if st is not None and st not in labels:
            raise ValueError(f"{where}: status {st!r} not in manifests/vocabulary.json")

    for pid, panel in manifest.get("panels", {}).items():
        check(f"panel {pid}", panel.get("evidence_class"), panel.get("status"))
    for section in ("results_allowlist", "results_manifests_allowlist", "plotly_allowlist", "viz_allowlist", "media_allowlist"):
        for fn, e in manifest.get(section, {}).items():
            check(f"{section} {fn}", e.get("evidence_class"), e.get("status"))
    for g in manifest.get("gates", []) + manifest.get("gates_historical", []):
        if g.get("status") not in labels:
            raise ValueError(
                f"gate {g.get('id')}: status {g.get('status')!r} not in manifests/vocabulary.json"
            )
    allowlist_path = os.path.join(REPO, "manifests", "public_pages_allowlist.json")
    if os.path.isfile(allowlist_path):
        al = load_json(allowlist_path)
        for art in al.get("artifacts", []):
            check(f"public_pages_allowlist {art.get('id')}", art.get("evidence_class"), art.get("status"))
            url = art.get("public_url")
            if url is not None:
                if not url.startswith("https://drive.google.com/"):
                    raise ValueError(f"public_pages_allowlist {art.get('id')}: non-Drive URL {url!r}")
                if "uc?export" in url:
                    raise ValueError(f"public_pages_allowlist {art.get('id')}: fragile direct-download URL {url!r}")


def build(out_dir, commit=None):
    commit = commit or repo_commit()
    manifest = load_json(os.path.join(SRC, "manifest.json"))
    check_vocabulary(manifest)
    # Verify allowlisted artifacts exist and parse.
    for fn in manifest["results_allowlist"]:
        load_json(os.path.join(REPO, "results", fn))
    for fn in manifest["results_manifests_allowlist"]:
        load_json(os.path.join(REPO, "manifests", fn))
    for fn in manifest["plotly_allowlist"]:
        p = os.path.join(REPO, "docs", "_static", "plotly", fn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"plotly allowlist missing: {fn}")
    for key in manifest.get("viz_allowlist", {}):
        if ".." in key or os.path.isabs(key):
            raise ValueError(f"viz allowlist escapes results/viz: {key!r}")
        p = os.path.join(REPO, "results", "viz", key)
        if not os.path.exists(p):
            raise FileNotFoundError(f"viz allowlist missing: {key}")
    for key in manifest.get("media_allowlist", {}):
        if ".." in key or os.path.isabs(key):
            raise ValueError(f"media allowlist escapes allowed roots: {key!r}")
        if key.startswith("works/"):
            if not key.startswith("works/propofol/paper/figures/"):
                raise ValueError(f"media allowlist paper path outside allowed figure dir: {key!r}")
            p = os.path.join(REPO, key)
        else:
            p = os.path.join(REPO, "results", key)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"media allowlist missing: {key}")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    with open(os.path.join(SRC, "templates", "shell.html"), encoding="utf-8") as f:
        shell = f.read()
    shutil.copy(os.path.join(SRC, "style.css"), os.path.join(out_dir, "style.css"))
    atlas_js = os.path.join(SRC, "atlas.js")
    if os.path.isfile(atlas_js):
        shutil.copy(atlas_js, os.path.join(out_dir, "atlas.js"))
    export_atlas_data.write_bundle(Path(REPO), manifest, Path(out_dir) / "data" / "atlas" / "atlas_bundle.json")
    # Copy allowlisted data + plotly.
    for fn in manifest["results_allowlist"]:
        d = os.path.join(out_dir, manifest["build"]["results_subdir"])
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(REPO, "results", fn), os.path.join(d, fn))
    for fn in manifest["results_manifests_allowlist"]:
        d = os.path.join(out_dir, manifest["build"]["manifests_subdir"])
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(REPO, "manifests", fn), os.path.join(d, fn))
    for fn in manifest["plotly_allowlist"]:
        d = os.path.join(out_dir, manifest["build"]["plotly_subdir"])
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(REPO, "docs", "_static", "plotly", fn), os.path.join(d, fn))
    for key in manifest.get("viz_allowlist", {}):
        src = os.path.join(REPO, "results", "viz", key)
        dst = os.path.join(out_dir, manifest["build"]["viz_subdir"], key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            # manifest.json is a build receipt with a machine-local path; it stays
            # sealed in results/ and is not published.
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("manifest.json"))
        else:
            shutil.copy(src, dst)
    for key in manifest.get("media_allowlist", {}):
        src = os.path.join(REPO, key) if key.startswith("works/") else os.path.join(REPO, "results", key)
        dst = os.path.join(out_dir, manifest["build"]["media_subdir"], key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
    os.makedirs(os.path.join(out_dir, manifest["build"]["svg_subdir"]), exist_ok=True)
    pages = manifest["pages"]
    titles = {}
    for p in pages:
        with open(os.path.join(SRC, "pages", p + ".html"), encoding="utf-8") as f:
            frag = f.read()
        m = re.search(r"<h1>(.*?)</h1>", frag, re.S)
        titles[p] = html.unescape(m.group(1).strip()) if m else p
    ctx = {"manifest": manifest, "commit": commit, "_out": out_dir}
    rendered_panels = set()
    for p in pages:
        with open(os.path.join(SRC, "pages", p + ".html"), encoding="utf-8") as f:
            frag = f.read()

        def slot(m):
            pid = m.group(1)
            panel = manifest.get("panels", {}).get(pid)
            if panel is None:
                raise ValueError(f"page {p}: panel {pid!r} not in manifest registry")
            if panel.get("page", p) != p:
                raise ValueError(f"panel {pid!r} registered to different page")
            rendered_panels.add(pid)
            return render_panel({**panel, "id": pid}, ctx)

        frag2, n = re.subn(r'<div class="panel-slot" data-panel="([\w\-]+)"></div>', slot, frag)
        nav_groups = manifest.get("nav")
        active_attr = ' class="active"'
        if nav_groups:
            parts = []
            for g in nav_groups:
                links = "".join(
                    f'<a href="{q}.html"{active_attr if q == p else ""}>{esc(titles[q])}</a>'
                    for q in g["pages"]
                )
                parts.append(
                    f'<div class="nav-group"><span class="nav-group-title">{esc(g["group"])}</span>{links}</div>'
                )
            page_nav = "".join(parts)
        else:
            page_nav = "".join(
                f'<a href="{q}.html"{active_attr if q == p else ""}>{esc(titles[q])}</a> '
                for q in pages
            )
        page = (
            shell.replace("{{title}}", esc(titles[p]))
            .replace("{{root}}", "")
            .replace("{{nav}}", page_nav)
            .replace("{{content}}", frag2)
            .replace("{{commit}}", esc(commit))
        )
        check_output(page, manifest, out_dir)
        with open(os.path.join(out_dir, p + ".html"), "w", encoding="utf-8") as f:
            f.write(page)
    # Every registered panel must be used.
    unused = set(manifest.get("panels", {})) - rendered_panels
    if unused:
        raise ValueError(f"manifest panels never rendered: {sorted(unused)}")
    return out_dir


def render_panel(panel, ctx):
    out = ctx["_out"]
    ptype = panel.get("type", "figure")
    if ptype == "figure":
        renderer = RENDERERS.get(panel.get("renderer", ""))
        if renderer is None:
            raise ValueError(f"panel {panel.get('id')}: unknown renderer")
        rel, svg = renderer(ctx)
        with open(os.path.join(out, rel), "w", encoding="utf-8") as f:
            f.write(svg)
        inner = f'<figure><img src="{rel}" alt="{esc(panel.get("title", ""))}"></figure>'
        if panel.get("note"):
            inner += f'<div class="status-note">{esc(panel["note"])}</div>'
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "table":
        return panel_html(panel, render_table(panel, ctx), ctx["commit"])
    if ptype == "lineage":
        return panel_html(panel, render_lineage(ctx), ctx["commit"])
    if ptype == "embed":
        fn = panel["plotly"]
        if fn not in ctx["manifest"]["plotly_allowlist"]:
            raise ValueError(f"embed {fn} not allowlisted")
        rel = ctx["manifest"]["build"]["plotly_subdir"] + "/" + fn
        note = panel.get("note", "")
        inner = f'<iframe src="{rel}" loading="lazy"></iframe>' + (
            f'<div class="status-note">{esc(note)}</div>' if note else ""
        )
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "viz":
        key = panel.get("viz", "")
        if key not in ctx["manifest"].get("viz_allowlist", {}):
            raise ValueError(f"panel {panel.get('id')}: viz {key!r} not allowlisted")
        rel = ctx["manifest"]["build"]["viz_subdir"] + "/" + key
        inner = f'<figure><img src="{rel}" alt="{esc(panel.get("title", ""))}"></figure>'
        if panel.get("note"):
            inner += f'<div class="status-note">{esc(panel["note"])}</div>'
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "media":
        key = panel.get("media", "")
        if key not in ctx["manifest"].get("media_allowlist", {}):
            raise ValueError(f"panel {panel.get('id')}: media {key!r} not allowlisted")
        rel = ctx["manifest"]["build"]["media_subdir"] + "/" + key
        cap = f'<figcaption class="muted">{esc(panel["caption"])}</figcaption>' if panel.get("caption") else ""
        inner = f'<figure><img src="{rel}" alt="{esc(panel.get("title", ""))}">{cap}</figure>'
        if panel.get("note"):
            inner += f'<div class="status-note">{esc(panel["note"])}</div>'
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "atlas":
        key = panel.get("atlas", "")
        if key not in ctx["manifest"].get("viz_allowlist", {}):
            raise ValueError(f"panel {panel.get('id')}: atlas {key!r} not allowlisted")
        rel = ctx["manifest"]["build"]["viz_subdir"] + "/" + key + "/index.html"
        note = panel.get("note", "")
        inner = f'<p><a href="{rel}">Open lineage atlas</a></p>' + (
            f'<div class="status-note">{esc(note)}</div>' if note else ""
        )
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "interactive":
        widget = esc(panel.get("widget", ""))
        kind = esc(panel.get("content_kind", "derived"))
        fig_id = esc(panel.get("fig_id", ""))
        fig_badge = f'<span class="fig-id">{fig_id}</span>' if fig_id else ""
        kind_badge = f'<span class="kind-pill kind-{kind}">{kind.upper()}</span>'
        note = f'<div class="status-note">{esc(panel["note"])}</div>' if panel.get("note") else ""
        inner = (
            f'<div class="panel-meta">{fig_badge}{kind_badge}</div>'
            f'<div class="atlas-widget" data-widget="{widget}">'
            f'<p class="loading-note">Loading interactive scientific figure from local allowlisted bundle...</p>'
            f"</div>"
            f'<noscript><p class="status-note">JavaScript is required for interactive controls. Verified numbers are archived in <code>data/atlas/atlas_bundle.json</code>.</p></noscript>'
            f"{note}"
        )
        return panel_html(panel, inner, ctx["commit"])
    if ptype == "allowlist_catalog":
        al = load_json(os.path.join(REPO, "manifests", "public_pages_allowlist.json"))
        gd = al["gdrive_root_folder"]
        arts = [_resolve_allowlist_artifact(a) for a in al["artifacts"]]
        refs = al["references"]
        excl = "".join(f"<li>{esc(item)}</li>" for item in al.get("excluded_and_protected", []))
        rows = []
        for a in arts:
            link = (
                f'<a href="{esc(a["public_url"])}" target="_blank" rel="noopener noreferrer">Open on Drive</a>'
                if a.get("public_url")
                else '<span class="muted">Metadata only (held)</span>'
            )
            sha_short = esc((a.get("sha256") or "")[:12])
            size_kb = f"{a['bytes'] / 1024:.0f} KB" if a.get("bytes") else "-"
            status_str = f' · <span class="gate-{esc(a["status"])}">{esc(a["status"])}</span>' if a.get("status") else ""
            auth_st = esc(a.get("authorization_status", "UNSPECIFIED"))
            rows.append(
                f'<tr data-track="{esc(a["track"])}">'
                f'<td><code>{esc(a["figure_or_doc_id"])}</code></td>'
                f'<td><strong>{esc(a["title"])}</strong><br><span class="muted">{esc(a["restrictions"])}</span><br><span class="muted">Auth: <code>{auth_st}</code></span></td>'
                f'<td>{esc(a["track"])}</td>'
                f'<td><span class="badge badge-{esc(a["evidence_class"])}">{esc(a["evidence_class"])}</span>'
                f'<span class="kind-pill kind-{esc(a["content_kind"])}">{esc(a["content_kind"]).upper()}</span>{status_str}</td>'
                f'<td>{esc(a["units"])}<br><span class="muted">{esc(size_kb)}</span></td>'
                f'<td><code>{sha_short}</code><br><span class="muted">commit <code>{esc(a["source_commit"][:8])}</code></span></td>'
                f'<td>{link}</td>'
                f"</tr>"
            )
        ref_rows = []
        for r in refs:
            doi = esc(r["doi"])
            ref_rows.append(
                f"<tr>"
                f'<td><code>{esc(r["id"])}</code></td>'
                f'<td>{esc(r["authors"])} ({esc(r["year"])}). <em>{esc(r["title"])}</em>. {esc(r["journal"])}.</td>'
                f'<td><a href="https://doi.org/{doi}" target="_blank" rel="noopener noreferrer">{doi}</a></td>'
                f'<td>{esc(r["license"])}</td>'
                f"</tr>"
            )
        inner = (
            f'<div class="drive-banner">'
            f'<strong>Public Read-Only Google Drive Folder:</strong> '
            f'<a href="{esc(gd["url"])}" target="_blank" rel="noopener noreferrer">{esc(gd["name"])}/{esc(gd["subfolder_name"])}</a> '
            f'<span class="muted">({esc(gd["access"])} · ordinary view links; no CORS fetch)</span>'
            f"</div>"
            f'<div class="ctrl-bar" data-catalog-filter>'
            f'<span>Filter by track:</span> '
            f'<button type="button" class="btn-filter active" data-track="ALL">All</button> '
            f'<button type="button" class="btn-filter" data-track="LANSA">LANSA</button> '
            f'<button type="button" class="btn-filter" data-track="Anatomy">Anatomy</button> '
            f'<button type="button" class="btn-filter" data-track="Fixation">Fixation</button> '
            f'<button type="button" class="btn-filter" data-track="Propofol">Propofol</button>'
            f"</div>"
            f'<div class="table-wrap"><table class="data" id="allowlist-artifacts-table">'
            f"<thead><tr><th>ID</th><th>Artifact &amp; Restrictions</th><th>Track</th><th>Epistemic Class</th><th>Units &amp; Size</th><th>Checksum &amp; SHA</th><th>Drive Link</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f"<h4>Protected &amp; Excluded Scope</h4><ul>{excl}</ul>"
            f"<h4>Scholarly References</h4>"
            f'<div class="table-wrap"><table class="data">'
            f"<thead><tr><th>Key</th><th>Citation</th><th>DOI</th><th>License / Role</th></tr></thead>"
            f'<tbody>{"".join(ref_rows)}</tbody></table></div>'
        )
        return panel_html(panel, inner, ctx["commit"])
    raise ValueError(f"panel {panel.get('id')}: unknown type {ptype!r}")


ABS_PATH_RE = re.compile(r"[A-Z]:[\\/]|/home/|/mnt/|/tmp/|\\\\")


def _resolve_allowlist_artifact(art):
    """Derive sha256, byte size, and last git commit directly from canonical files on disk."""
    local_rel = art["local_path"]
    p = Path(REPO) / local_rel
    if not p.is_file():
        # Held/retired metadata baselines (absent from tree after single-version works/ consolidation)
        # are absent in fresh CI checkouts; fall back to their recorded expected_sha256.
        if (not art.get("hosted", True) or art.get("retired_from_tree")) and art.get("expected_sha256"):
            return {
                **art,
                "sha256": art["expected_sha256"],
                "bytes": None,
                "source_commit": art.get("held_commit", "b34caa5"),
            }
        raise FileNotFoundError(f"allowlist artifact missing on disk: {local_rel}")
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    expected = art.get("expected_sha256")
    if expected and sha != expected:
        raise ValueError(f"frozen artifact {art['id']} sha256 {sha} != expected {expected}")
    r = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", local_rel],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    src_commit = r.stdout.strip() or repo_commit()
    return {**art, "sha256": sha, "bytes": len(raw), "source_commit": src_commit}


def check_output(page, manifest, out_dir):
    for bad in manifest.get("prohibited_strings", []):
        if bad in page:
            raise ValueError(f"prohibited pre-freeze string in output: {bad!r}")
    if ABS_PATH_RE.search(page):
        m = ABS_PATH_RE.search(page)
        raise ValueError(f"absolute path leak in output near: {page[m.start() : m.start() + 80]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    ap.add_argument("--commit", default=None)
    args = ap.parse_args()
    out = os.path.join(REPO, args.out) if not os.path.isabs(args.out) else args.out
    build(out, commit=args.commit)
    print(f"site built: {out}")


if __name__ == "__main__":
    main()
