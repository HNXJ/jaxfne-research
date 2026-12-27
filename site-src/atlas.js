/* JaxFNE-Research Scientific Atlas — lightweight vanilla JS interactive renderers */
(function () {
  "use strict";

  const COLORS = {
    ab: "#38bdf8",
    gm: "#fb923c",
    model: "#4ade80",
    s: "#60a5fa",
    m: "#eab308",
    d: "#c084fc",
    e: "#38bdf8",
    pv: "#f43f5e",
    sst: "#4ade80",
    vip: "#fbbf24",
    other: "#94a3b8",
    grid: "#21262d",
    axis: "#484f58",
    text: "#c9d1d9",
    muted: "#8b949e",
  };

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "text") node.textContent = v;
        else if (k === "html") node.innerHTML = v;
        else node.setAttribute(k, v);
      }
    }
    if (children) {
      for (const c of children) {
        if (typeof c === "string") node.appendChild(document.createTextNode(c));
        else if (c) node.appendChild(c);
      }
    }
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }
    return node;
  }

  function pearson(a, b) {
    const n = a.length;
    if (!n) return 0;
    let ma = 0, mb = 0;
    for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < n; i++) {
      const x = a[i] - ma, y = b[i] - mb;
      num += x * y; da += x * x; db += y * y;
    }
    const den = Math.sqrt(da * db);
    return den > 1e-30 ? num / den : 0;
  }

  function normMax(arr) {
    let m = 0;
    for (const v of arr) if (Math.abs(v) > m) m = Math.abs(v);
    return m > 1e-30 ? arr.map((v) => v / m) : arr.slice();
  }

  function setupChrome() {
    const btn = document.querySelector(".nav-toggle");
    const sb = document.querySelector(".sidebar");
    if (btn && sb) {
      btn.addEventListener("click", () => {
        const open = sb.classList.toggle("open");
        btn.setAttribute("aria-expanded", open ? "true" : "false");
      });
    }
    const filterBar = document.querySelector("[data-catalog-filter]");
    if (filterBar) {
      const table = document.getElementById("allowlist-artifacts-table");
      filterBar.addEventListener("click", (ev) => {
        const b = ev.target.closest("button[data-track]");
        if (!b || !table) return;
        for (const x of filterBar.querySelectorAll("button")) x.classList.remove("active");
        b.classList.add("active");
        const tr = b.getAttribute("data-track");
        for (const row of table.querySelectorAll("tbody tr")) {
          const rt = row.getAttribute("data-track");
          row.style.display = tr === "ALL" || rt === tr ? "" : "none";
        }
      });
    }
  }

  function makeSvg(w, h, label) {
    return svgEl("svg", {
      viewBox: `0 0 ${w} ${h}`,
      role: "img",
      "aria-label": label,
    });
  }

  function drawAxes(svg, w, h, pad, xMin, xMax, yMin, yMax, xlabel, ylabel, title, opts) {
    const iw = w - pad.l - pad.r;
    const ih = h - pad.t - pad.b;
    const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * iw;
    const sy = (y) => pad.t + ih - ((y - yMin) / (yMax - yMin || 1)) * ih;

    for (let i = 0; i <= 4; i++) {
      const gy = pad.t + (ih * i) / 4;
      const yVal = yMax - ((yMax - yMin) * i) / 4;
      svg.appendChild(svgEl("line", { x1: pad.l, y1: gy, x2: w - pad.r, y2: gy, stroke: COLORS.grid }));
      const t = svgEl("text", { x: pad.l - 7, y: gy + 4, fill: COLORS.muted, "font-size": 10, "text-anchor": "end" });
      t.textContent = yVal.toFixed(2);
      svg.appendChild(t);
    }
    if (!opts || !opts.hideXTicks) {
      for (let i = 0; i <= 4; i++) {
        const gx = pad.l + (iw * i) / 4;
        const xVal = xMin + ((xMax - xMin) * i) / 4;
        svg.appendChild(svgEl("line", { x1: gx, y1: pad.t, x2: gx, y2: h - pad.b, stroke: COLORS.grid }));
        const t = svgEl("text", { x: gx, y: h - pad.b + 15, fill: COLORS.muted, "font-size": 10, "text-anchor": "middle" });
        t.textContent = xVal.toFixed(2).replace(/\.00$/, "");
        svg.appendChild(t);
      }
    }
    svg.appendChild(svgEl("rect", { x: pad.l, y: pad.t, width: iw, height: ih, fill: "none", stroke: COLORS.axis }));
    const tt = svgEl("text", { x: pad.l, y: 18, fill: COLORS.text, "font-size": 12, "font-weight": "bold" });
    tt.textContent = title;
    svg.appendChild(tt);
    const xl = svgEl("text", { x: pad.l + iw / 2, y: h - 6, fill: COLORS.muted, "font-size": 11, "text-anchor": "middle" });
    xl.textContent = xlabel;
    svg.appendChild(xl);
    const yl = svgEl("text", {
      x: 14, y: pad.t + ih / 2, fill: COLORS.muted, "font-size": 11,
      "text-anchor": "middle", transform: `rotate(-90 14 ${pad.t + ih / 2})`
    });
    yl.textContent = ylabel;
    svg.appendChild(yl);
    return { sx, sy };
  }

  function drawPolyline(svg, xs, ys, sx, sy, color, dash, width) {
    const pts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ");
    const attrs = { fill: "none", stroke: color, "stroke-width": width || 2.2, points: pts };
    if (dash) attrs["stroke-dasharray"] = dash;
    svg.appendChild(svgEl("polyline", attrs));
  }

  function drawLegend(items) {
    return el("div", { class: "svg-legend" }, items.map(([txt, c]) =>
      el("span", { class: "svg-legend-item" }, [
        el("span", { class: "svg-swatch", style: `background:${c}` }),
        txt,
      ])
    ));
  }

  /* ---- Section 0: Dashboard Overview (auto-derived project status) ---- */
  function mountDashboardOverview(host, bundle) {
    const ps = bundle.project_status;
    const al = bundle.allowlist_summary;
    const kpis = el("div", { class: "kpi-strip" }, [
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Next authorized task"]), el("div", { class: "kpi-val" }, [ps.next_authorized_task])]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, [`Gate: ${ps.current_gate}`]), el("div", { class: "kpi-val" }, [ps.current_gate_status])]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Active TODOs / Open rows"]), el("div", { class: "kpi-val" }, [`${ps.active_todo_count} / ${ps.open_items_count}`])]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Firewall withheld / Seed 2026"]), el("div", { class: "kpi-val" }, [`${ps.firewall_withheld_count} / RETIRED`])]),
    ]);
    const rows = (ps.key_open_rows || []).map((r) =>
      el("tr", {}, [
        el("td", {}, [el("code", { text: r.id })]),
        el("td", {}, [r.status]),
        el("td", {}, [r.summary]),
      ])
    );
    const tbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [el("th", { text: "Open ID" }), el("th", { text: "Status" }), el("th", { text: "Summary (firewall-screened)" })])]),
        el("tbody", {}, rows),
      ]),
    ]);
    const meta = el("p", { class: "muted" }, [
      `Updated ${ps.updated} · Scientific head `, el("code", { text: ps.scientific_head }),
      ` · Execution authority JaxFNE ${ps.jaxfne_version} · `,
      el("a", { href: "dashboard/index.html" }, ["Open full tabular project dashboard"]),
      ` · ${al.n_artifacts} allowlisted publication entries.`,
    ]);
    host.replaceChildren(kpis, tbl, meta);
  }

  /* ---- Section 1: LANSA Spectrolaminar Profiles ---- */
  function mountLansaProfiles(host, bundle) {
    const lp = bundle.lansa_profiles;
    const z = lp.z_mm;
    const emp = lp.empirical;
    const res = lp.cl1_tier3.stage2b_residuals.by_reference;

    const areaSel = el("select", { id: "lp-area" }, [
      el("option", { value: "PROTO" }, ["PROTO (median 11 areas)"]),
      ...emp.areas.map((a) => el("option", { value: a }, [`Empirical area: ${a}`])),
    ]);
    const refSel = el("select", { id: "lp-ref" }, [
      el("option", { value: "ref_guide_tube_200um" }, ["Guide tube 200 um"]),
      el("option", { value: "unipolar_inf" }, ["Unipolar infinity"]),
    ]);
    const armSel = el("select", { id: "lp-arm" }, [
      el("option", { value: "A0_B0_C0" }, ["A0_B0_C0 (baseline, dend FB)"]),
      el("option", { value: "A1_B0_C0" }, ["A1_B0_C0 (somatic FF)"]),
      el("option", { value: "A0_Bsoma_C0" }, ["A0_Bsoma_C0 (somatic FB)"]),
      el("option", { value: "A1_Bsoma_C0" }, ["A1_Bsoma_C0 (FF + somatic FB)"]),
    ]);

    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["Empirical target: ", areaSel]),
      el("label", {}, ["LFP reference: ", refSel]),
      el("label", {}, ["CL1-T3 arm: ", armSel]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const svgBox = el("div", { class: "svg-wrap" });

    host.replaceChildren(ctrl, kpis, svgBox);

    function render() {
      const aKey = areaSel.value;
      const rKey = refSel.value;
      const armKey = armSel.value;
      const empAb = aKey === "PROTO" ? emp.proto_ab : emp.per_area[aKey].ab;
      const empGm = aKey === "PROTO" ? emp.proto_gm : emp.per_area[aKey].gm;
      const armData = res[rKey][armKey];
      const pFull = normMax(armData.mean_profiles.p_full);
      const pS = normMax(armData.mean_profiles.p_S);
      const pD = normMax(armData.mean_profiles.p_D);

      const node0cKey = lp.node0c.anova_by_group["Stage2:ref"] ? "Stage2:ref" : "T8B:ref";
      const node0cEta = lp.node0c.anova_by_group[node0cKey]?.main_eta2?.R_reference ?? 0;
      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["r_ab (model vs PROTO)"]), el("div", { class: "kpi-val" }, [armData.r_full_mean.toFixed(4)])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["S-unit power share"]), el("div", { class: "kpi-val" }, [`${(armData.diag_power_share.S * 100).toFixed(1)}%`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["D-unit peak depth"]), el("div", { class: "kpi-val" }, [`${armData.z_pk_mm.D >= 0 ? "+" : ""}${armData.z_pk_mm.D.toFixed(2)} mm`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, [`Node 0c ${node0cKey} Ref eta^2`]), el("div", { class: "kpi-val" }, [node0cEta.toFixed(4)])])
      );

      const w = 720, h = 320;
      const svg = makeSvg(w, h, "LANSA spectrolaminar depth profiles");
      const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, -0.6, 0.4, 0, 1.05, "Cortical depth z relative to L4 (mm; negative=superficial)", "Normalized power (a.u.)", `Fig. A1 — Empirical (${aKey}) vs CL1-T3 (${armKey}, ${rKey})`);
      drawPolyline(svg, z, empAb, sx, sy, COLORS.ab, null, 2.5);
      drawPolyline(svg, z, empGm, sx, sy, COLORS.gm, "5,3", 2.0);
      drawPolyline(svg, z, pFull, sx, sy, COLORS.model, null, 2.5);
      drawPolyline(svg, z, pS, sx, sy, COLORS.s, "3,3", 1.5);
      drawPolyline(svg, z, pD, sx, sy, COLORS.d, "3,3", 1.5);

      const leg = drawLegend([
        ["Empirical alpha-beta (10-30 Hz)", COLORS.ab],
        ["Empirical gamma (50-150 Hz)", COLORS.gm],
        ["CL1-T3 full LFP (10-30 Hz)", COLORS.model],
        ["S-unit only", COLORS.s],
        ["D-unit only", COLORS.d],
      ]);
      svgBox.replaceChildren(svg, leg);
    }
    areaSel.addEventListener("change", render);
    refSel.addEventListener("change", render);
    armSel.addEventListener("change", render);
    render();
  }

  /* ---- Section 2: Chen 2023 Macaque Architecture ---- */
  function mountChen2023(host, bundle) {
    const ch = bundle.chen2023_anatomy;
    const areaNames = Object.keys(ch.areas).sort();
    const quarantined = new Set(ch.missingness_inventory.quarantined_7a_areas);

    const areaSel = el("select", { id: "ch-area" }, areaNames.map((a) =>
      el("option", { value: a }, [quarantined.has(a) ? `${a} [QUARANTINED 7A]` : ch.areas[a].agranular ? `${a} [agranular L4=None]` : a])
    ));
    areaSel.value = "V1";
    const viewSel = el("select", { id: "ch-view" }, [
      el("option", { value: "layers_6" }, ["6-layer (L1..L6)"]),
      el("option", { value: "modules_4" }, ["4-module (S, M, D, L1)"]),
    ]);
    const modeSel = el("select", { id: "ch-mode" }, [
      el("option", { value: "stacked" }, ["Stacked cell-class composition"]),
      el("option", { value: "sst_pv_ci" }, ["SST/PV ratio + 95% counting CI"]),
    ]);
    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["Macaque cortical area: ", areaSel]),
      el("label", {}, ["Laminar partition: ", viewSel]),
      el("label", {}, ["Plot: ", modeSel]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const warn = el("div", { class: "warn-box" });
    const svgBox = el("div", { class: "svg-wrap" });

    host.replaceChildren(ctrl, kpis, warn, svgBox);

    function render() {
      const a = areaSel.value;
      const v = viewSel.value;
      const ad = ch.areas[a];
      const n1vsn3 = ch.empirical_n1_vs_n3_area_sst_pv;
      const isQuar = quarantined.has(a);
      const isV4 = a === "V4";

      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Area E fraction (mmc5 n=3)"]), el("div", { class: "kpi-val" }, [`${(ad.mmc5_area_neuronal_composition.E * 100).toFixed(1)}%`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["SST / PV (mmc5 n=3)"]), el("div", { class: "kpi-val" }, [(ad.mmc5_area_neuronal_composition.SST / ad.mmc5_area_neuronal_composition.PV).toFixed(3)])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["n=1 vs n=3 Pearson r"]), el("div", { class: "kpi-val" }, [n1vsn3.pearson_r.toFixed(4)])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["JaxFNE Canonical / Suite2 JS"]), el("div", { class: "kpi-val" }, [`${ch.jaxfne_canonical_vs_V1.mean_js_divergence_bits.toFixed(4)} / ${ch.jaxfne_suite2_v1_vs_V1.mean_js_divergence_bits.toFixed(4)} bits`])])
      );

      const notes = [];
      if (isQuar) notes.push(`QUARANTINED (CONFLICT_7A): ${a} is excluded from canonical 18-area tensor until PF/PFG/PG/Opt mapping is resolved (OPEN-84).`);
      if (ad.agranular) notes.push(`Agranular cortex: L4 is explicitly None (missingness preserved, never plotted as 0).`);
      if (isV4) notes.push(`V4 partial portal coverage: ${(ch.missingness_inventory.v4_portal_layer_coverage_ratio * 100).toFixed(2)}% of total area neurons carry L1-L6 spatial assignments.`);
      notes.push(`Animal replication: spatial layer counts from monkey_f001 (n=1); between-animal uncertainty UNKNOWN_OPEN84; Clopper-Pearson 95% CI median half-width = ${ch.counting_ci95_half_width_6l.median_half_width.toFixed(4)}.`);
      warn.textContent = notes.join(" ");

      const keys = v === "layers_6" ? ["L1", "L2", "L3", "L4", "L5", "L6"] : ["L1", "S", "M", "D"];
      const mode = modeSel.value;
      const w = 720, h = 320;
      const svg = makeSvg(w, h, `Chen 2023 composition for ${a}`);
      const pad = { l: 54, r: 20, t: 38, b: 44 };
      let legEl = null;
      if (mode === "sst_pv_ci") {
        let maxY = 2.5;
        for (const k of keys) {
          const rec = ad[v][k];
          if (rec && rec.sst_over_pv_ci95_counting[1] > maxY) maxY = rec.sst_over_pv_ci95_counting[1];
        }
        maxY = Math.ceil(maxY * 2) / 2 + 0.2;
        const { sx, sy } = drawAxes(svg, w, h, pad, 0, keys.length, 0, maxY, "Cortical layer / module", "SST / PV ratio (95% Clopper-Pearson CI)", `Fig. A2 — ${a} (${v}) SST/PV ratio + 95% CI`, { hideXTicks: true });
        svg.appendChild(svgEl("line", { x1: sx(0), y1: sy(1.0), x2: sx(keys.length), y2: sy(1.0), stroke: COLORS.muted, "stroke-dasharray": "4,3" }));
        keys.forEach((k, idx) => {
          const rec = ad[v][k];
          const cx = sx(idx + 0.5);
          if (rec === null) {
            const nt = svgEl("text", { x: cx, y: sy(maxY * 0.5), fill: COLORS.muted, "font-size": 10, "text-anchor": "middle" });
            nt.textContent = "L4=None";
            svg.appendChild(nt);
          } else {
            const [lo, hi] = rec.sst_over_pv_ci95_counting;
            svg.appendChild(svgEl("line", { x1: cx, y1: sy(lo), x2: cx, y2: sy(hi), stroke: COLORS.sst, "stroke-width": 2.2 }));
            svg.appendChild(svgEl("line", { x1: cx - 6, y1: sy(lo), x2: cx + 6, y2: sy(lo), stroke: COLORS.sst, "stroke-width": 2 }));
            svg.appendChild(svgEl("line", { x1: cx - 6, y1: sy(hi), x2: cx + 6, y2: sy(hi), stroke: COLORS.sst, "stroke-width": 2 }));
            svg.appendChild(svgEl("circle", { cx, cy: sy(rec.sst_over_pv_n1), r: 4.5, fill: COLORS.ab }));
          }
          const kt = svgEl("text", { x: cx, y: h - pad.b + 16, fill: COLORS.text, "font-size": 11, "text-anchor": "middle", "font-weight": "bold" });
          kt.textContent = k;
          svg.appendChild(kt);
        });
        legEl = drawLegend([["Point estimate (n=1)", COLORS.ab], ["95% Clopper-Pearson counting CI", COLORS.sst]]);
      } else {
        const { sx, sy } = drawAxes(svg, w, h, pad, 0, keys.length, 0, 1.05, "Cortical layer / module", "Cell-class fraction (simplex)", `Fig. A2 — ${a} (${v}) cell-class composition + missingness`, { hideXTicks: true });
        const classes = ["E", "PV", "SST", "VIP"];
        const cMap = { E: COLORS.e, PV: COLORS.pv, SST: COLORS.sst, VIP: COLORS.vip };
        const bw = ((w - pad.l - pad.r) / keys.length) * 0.56;

        keys.forEach((k, idx) => {
          const rec = ad[v][k];
          const x0 = sx(idx + 0.5) - bw / 2;
          if (rec === null) {
            svg.appendChild(svgEl("rect", { x: x0, y: sy(1.0), width: bw, height: sy(0) - sy(1.0), fill: "none", stroke: COLORS.muted, "stroke-dasharray": "4,3" }));
            const nt = svgEl("text", { x: x0 + bw / 2, y: sy(0.5), fill: COLORS.muted, "font-size": 10, "text-anchor": "middle" });
            nt.textContent = "L4=None";
            svg.appendChild(nt);
          } else {
            let yAcc = 0;
            for (const cls of classes) {
              const val = rec.derived_neuronal_simplex[cls] || 0;
              const yTop = sy(yAcc + val);
              const yBot = sy(yAcc);
              svg.appendChild(svgEl("rect", { x: x0, y: yTop, width: bw, height: Math.max(0, yBot - yTop), fill: cMap[cls], opacity: 0.88 }));
              yAcc += val;
            }
            const other = Math.max(0, 1.0 - yAcc);
            if (other > 0.001) {
              svg.appendChild(svgEl("rect", { x: x0, y: sy(1.0), width: bw, height: Math.max(0, sy(yAcc) - sy(1.0)), fill: COLORS.other, opacity: 0.7 }));
            }
            const st = svgEl("text", { x: x0 + bw / 2, y: sy(1.02) - 4, fill: COLORS.text, "font-size": 9, "text-anchor": "middle" });
            st.textContent = `SST/PV ${rec.sst_over_pv_n1.toFixed(2)}`;
            svg.appendChild(st);
          }
          const kt = svgEl("text", { x: x0 + bw / 2, y: h - pad.b + 16, fill: COLORS.text, "font-size": 11, "text-anchor": "middle", "font-weight": "bold" });
          kt.textContent = k;
          svg.appendChild(kt);
        });
        legEl = drawLegend([["E", COLORS.e], ["PV", COLORS.pv], ["SST", COLORS.sst], ["VIP", COLORS.vip], ["CHC/LAMP5/RELN", COLORS.other]]);
      }
      svgBox.replaceChildren(svg, legEl);
    }
    areaSel.addEventListener("change", render);
    viewSel.addEventListener("change", render);
    modeSel.addEventListener("change", render);
    render();
  }

  /* ---- Section 3: Network Architecture & Targeting Schematic ---- */
  function mountNetworkArchitecture(host, bundle) {
    const lp = bundle.lansa_profiles.cl1_tier3;
    const sstDg = lp.stage2a.sst_dend_check.A0_C1_minus_C0.mean;
    const pathways = [
      { id: "ALL", label: "All pathways", readout: `AdEx2Comp (g_c = 20 nS, alpha_soma_E = 0.5). Charge conservation: I_m,s + I_m,d = 0.` },
      { id: "FF", label: "Somatic FF (M->S)", readout: `Stage 1 PASS: Delta G_FF,gm = +${lp.stage1.primary_holm.Delta_G_FF_gm.mean.toFixed(4)} (4.98x ratio), Delta DAI_MS = +${lp.stage1.primary_holm.Delta_DAI_MS_gm.mean.toFixed(4)}, Holm p = ${lp.stage1.primary_holm.Delta_G_FF_gm.p_holm}.` },
      { id: "FB", label: "Dendritic FB (D->M)", readout: `Stage 2B: Flipping FB from dendrite (B0) to soma (Bsoma) attenuates alpha-beta gain Delta G_FB,ab = ${lp.stage2b.primary_holm.Delta_G_FB_ab.mean.toFixed(4)} (p = ${lp.stage2b.primary_holm.Delta_G_FB_ab.p_holm}); dipole sign preserved.` },
      { id: "SST", label: "Dendritic SST (C1)", readout: `Stage 2A NULL: +${lp.stage2a.chosen_i_som_s_pA.toFixed(0)} pA dendritic SST increases dendritic conductance (+${sstDg.toFixed(2)} nS) and reduces S/M/D rates, but shielding interaction I_log_G_FF = ${lp.stage2a.primary_holm.I_log_G_FF.mean.toFixed(4)} (p = 1.0).` },
    ];
    let active = "ALL";
    const bar = el("div", { class: "ctrl-bar" });
    const info = el("div", { class: "status-note" });
    const svgBox = el("div", { class: "svg-wrap" });
    host.replaceChildren(bar, info, svgBox);

    function render() {
      bar.replaceChildren(...pathways.map((pw) => {
        const b = el("button", { type: "button", class: `btn-opt${active === pw.id ? " active" : ""}` }, [pw.label]);
        b.addEventListener("click", () => { active = pw.id; render(); });
        return b;
      }));
      info.textContent = pathways.find((p) => p.id === active).readout;

      const w = 700, h = 250;
      const svg = makeSvg(w, h, "S/M/D two-compartment AdEx2Comp schematic");
      const units = [
        { name: "Superficial (S)", x: 70, rho: "rho=0.25 (f_pk~46 Hz)", color: COLORS.s },
        { name: "Middle (M)", x: 275, rho: "rho=1.00 (f_pk~34 Hz)", color: COLORS.m },
        { name: "Deep (D)", x: 480, rho: "rho=2.00 (f_pk~27 Hz)", color: COLORS.d },
      ];
      for (const u of units) {
        svg.appendChild(svgEl("rect", { x: u.x, y: 36, width: 150, height: 64, rx: 6, fill: "#161b22", stroke: u.color, "stroke-width": 1.8 }));
        const dt = svgEl("text", { x: u.x + 75, y: 60, fill: COLORS.text, "font-size": 12, "text-anchor": "middle", "font-weight": "bold" });
        dt.textContent = `${u.name} Dendrite (V_d)`;
        svg.appendChild(dt);
        const rt = svgEl("text", { x: u.x + 75, y: 80, fill: COLORS.muted, "font-size": 10, "text-anchor": "middle" });
        rt.textContent = u.rho;
        svg.appendChild(rt);

        svg.appendChild(svgEl("line", { x1: u.x + 75, y1: 100, x2: u.x + 75, y2: 140, stroke: COLORS.text, "stroke-width": 2 }));
        const ax = svgEl("text", { x: u.x + 84, y: 124, fill: COLORS.muted, "font-size": 10 });
        ax.textContent = "g_c=20 nS";
        svg.appendChild(ax);

        svg.appendChild(svgEl("rect", { x: u.x, y: 140, width: 150, height: 58, rx: 6, fill: "#161b22", stroke: u.color, "stroke-width": 1.8 }));
        const st = svgEl("text", { x: u.x + 75, y: 173, fill: COLORS.text, "font-size": 12, "text-anchor": "middle", "font-weight": "bold" });
        st.textContent = `${u.name} Soma (V_s)`;
        svg.appendChild(st);
      }
      // FF M -> S soma
      const ffOp = active === "ALL" || active === "FF" ? 1.0 : 0.2;
      svg.appendChild(svgEl("line", { x1: 275, y1: 169, x2: 224, y2: 169, stroke: COLORS.ab, "stroke-width": 3, opacity: ffOp }));
      const fft = svgEl("text", { x: 248, y: 160, fill: COLORS.ab, "font-size": 10, "text-anchor": "middle", opacity: ffOp });
      fft.textContent = "FF (M->S)";
      svg.appendChild(fft);

      // FB D -> M dendrite
      const fbOp = active === "ALL" || active === "FB" ? 1.0 : 0.2;
      svg.appendChild(svgEl("line", { x1: 480, y1: 68, x2: 429, y2: 68, stroke: COLORS.gm, "stroke-width": 3, opacity: fbOp }));
      const fbt = svgEl("text", { x: 454, y: 58, fill: COLORS.gm, "font-size": 10, "text-anchor": "middle", opacity: fbOp });
      fbt.textContent = "FB (D->M)";
      svg.appendChild(fbt);

      // SST -> Dendrite
      const sstOp = active === "ALL" || active === "SST" ? 1.0 : 0.2;
      const stNote = svgEl("text", { x: 350, y: 225, fill: COLORS.sst, "font-size": 11, "text-anchor": "middle", opacity: sstOp });
      stNote.textContent = `Dendritic SST targets V_d (Stage 2A: +${lp.stage2a.chosen_i_som_s_pA.toFixed(0)} pA -> +${sstDg.toFixed(2)} nS)`;
      svg.appendChild(stNote);

      svgBox.replaceChildren(svg);
    }
    render();
  }

  /* ---- Section 4A: 1D Point-Dipole Explorer ---- */
  function mountDipoleExplorer(host, bundle) {
    const z = bundle.lansa_profiles.z_mm;
    const protoAb = bundle.lansa_profiles.empirical.proto_ab;
    const dc = bundle.dipole_and_admittance.dipole_model_constants;
    const t4a = bundle.dipole_and_admittance.h_cl1_t4_spatial_currents.theorem_t4_a_population_ratio_invariance;
    let maxSignedBound = 0;
    for (const refMap of Object.values(t4a.by_reference_and_arm || {})) {
      for (const armRec of Object.values(refMap || {})) {
        if (armRec.unconstrained_signed_subspace_r > maxSignedBound) {
          maxSignedBound = armRec.unconstrained_signed_subspace_r;
        }
      }
    }

    const sSrc = el("input", { type: "range", min: "-0.20", max: "0.35", step: "0.05", value: "0.05" });
    const sSnk = el("input", { type: "range", min: "0.10", max: "0.50", step: "0.05", value: "0.35" });
    const sGam = el("input", { type: "range", min: "0.0", max: "2.5", step: "0.1", value: "0.2" });
    const sCoh = el("input", { type: "range", min: "-1.0", max: "1.0", step: "0.1", value: "0.0" });

    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["z_src (mm): ", sSrc, el("span", { id: "dp-src-v" })]),
      el("label", {}, ["z_snk (mm): ", sSnk, el("span", { id: "dp-snk-v" })]),
      el("label", {}, ["gamma (S:D): ", sGam, el("span", { id: "dp-gam-v" })]),
      el("label", {}, ["Coherence cos(phi): ", sCoh, el("span", { id: "dp-coh-v" })]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const svgBox = el("div", { class: "svg-wrap" });
    host.replaceChildren(ctrl, kpis, svgBox);

    function render() {
      const zSrc = parseFloat(sSrc.value);
      const zSnk = Math.max(zSrc + 0.05, parseFloat(sSnk.value));
      const gamma = parseFloat(sGam.value);
      const coh = parseFloat(sCoh.value);
      document.getElementById("dp-src-v").textContent = zSrc.toFixed(2);
      document.getElementById("dp-snk-v").textContent = zSnk.toFixed(2);
      document.getElementById("dp-gam-v").textContent = gamma.toFixed(1);
      document.getElementById("dp-coh-v").textContent = coh.toFixed(1);

      const r0 = dc.r0_mm;
      const zRef = dc.z_ref_gt200_mm;
      const vRef = 1 / Math.sqrt(r0 * r0 + (zRef - zSrc) ** 2) - 1 / Math.sqrt(r0 * r0 + (zRef - zSnk) ** 2);
      const vDip = z.map((zc) => (1 / Math.sqrt(r0 * r0 + (zc - zSrc) ** 2) - 1 / Math.sqrt(r0 * r0 + (zc - zSnk) ** 2)) - vRef);
      const pDip = normMax(vDip.map((v) => v * v));
      const pS = dc.pS_norm_A0_B0_C0_gt200;
      const pComb = z.map((_, i) => gamma * pS[i] + pDip[i] + 2 * coh * Math.sqrt(Math.max(0, gamma * pS[i] * pDip[i])));
      const pNorm = normMax(pComb);
      const rAb = pearson(pComb, protoAb);
      let pkIdx = 0;
      for (let i = 1; i < pNorm.length; i++) if (pNorm[i] > pNorm[pkIdx]) pkIdx = i;

      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Live r_ab vs PROTO_ab"]), el("div", { class: "kpi-val" }, [rAb.toFixed(4)])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Model peak z_pk"]), el("div", { class: "kpi-val" }, [`${z[pkIdx] >= 0 ? "+" : ""}${z[pkIdx].toFixed(2)} mm`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["T4-A Cone vs Signed Bound"]), el("div", { class: "kpi-val" }, [`${t4a.global_max_r_ab_across_all_arms_and_refs.toFixed(4)} / ${maxSignedBound.toFixed(4)}`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Threshold r_ab >= 0.60"]), el("div", { class: "kpi-val" }, [rAb >= 0.60 ? "PASS" : "BELOW"])])
      );

      const w = 720, h = 310;
      const svg = makeSvg(w, h, "1D point-dipole LFP profile vs empirical PROTO_ab");
      const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, -0.6, 0.4, 0, 1.05, "Cortical depth z relative to L4 (mm)", "Normalized alpha-beta power", "Fig. A4a — 1D Dipole Geometry Explorer (DERIVED / PROSPECTIVE)");
      drawPolyline(svg, z, protoAb, sx, sy, COLORS.ab, null, 2.5);
      drawPolyline(svg, z, pNorm, sx, sy, COLORS.model, null, 2.5);
      drawPolyline(svg, z, pDip, sx, sy, COLORS.d, "4,3", 1.5);
      const leg = drawLegend([["Empirical PROTO_ab", COLORS.ab], ["Combined S+D", COLORS.model], ["Deep Dipole Only", COLORS.d]]);
      svgBox.replaceChildren(svg, leg);
    }
    [sSrc, sSnk, sGam, sCoh].forEach((s) => s.addEventListener("input", render));
    render();
  }

  /* ---- Section 4B: Dendritic Capacitive Shunting Admittance ---- */
  function mountAdmittanceExplorer(host, bundle) {
    const nomDg = bundle.dipole_and_admittance.sst_capacitive_admittance.delta_g_sst_nS;
    const sDg = el("input", { type: "range", min: "0.0", max: "30.0", step: "0.5", value: nomDg.toFixed(3) });
    const sCd = el("input", { type: "range", min: "20.0", max: "250.0", step: "5.0", value: "100.0" });
    const sG0 = el("input", { type: "range", min: "2.0", max: "30.0", step: "0.5", value: "10.0" });

    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["delta_g_sst (nS): ", sDg, el("span", { id: "ad-dg-v" })]),
      el("label", {}, ["C_d (pF): ", sCd, el("span", { id: "ad-cd-v" })]),
      el("label", {}, ["g_eff0 (nS): ", sG0, el("span", { id: "ad-g0-v" })]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const svgBox = el("div", { class: "svg-wrap" });
    host.replaceChildren(ctrl, kpis, svgBox);

    function shuntingFrac(fHz, dg, cdPf, g0) {
      const omCd = 2 * Math.PI * fHz * cdPf * 1e-3; // nS
      const y0 = Math.hypot(g0, omCd);
      const y1 = Math.hypot(g0 + dg, omCd);
      return 1 - y0 / y1;
    }

    function render() {
      const dg = parseFloat(sDg.value);
      const cd = parseFloat(sCd.value);
      const g0 = parseFloat(sG0.value);
      document.getElementById("ad-dg-v").textContent = dg.toFixed(1);
      document.getElementById("ad-cd-v").textContent = cd.toFixed(0);
      document.getElementById("ad-g0-v").textContent = g0.toFixed(1);

      const freqs = [];
      const vals = [];
      for (let f = 10; f <= 100; f += 2) {
        freqs.push(f);
        vals.push(shuntingFrac(f, dg, cd, g0) * 100);
      }
      const r20 = shuntingFrac(20, dg, cd, g0) * 100;
      const r80 = shuntingFrac(80, dg, cd, g0) * 100;
      const ratio = r80 > 1e-6 ? r20 / r80 : 0;

      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["20 Hz Shunting"]), el("div", { class: "kpi-val" }, [`${r20.toFixed(2)}%`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["80 Hz Shunting"]), el("div", { class: "kpi-val" }, [`${r80.toFixed(2)}%`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["20 Hz / 80 Hz Ratio"]), el("div", { class: "kpi-val" }, [`${ratio.toFixed(2)}x`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Corner f_c = g_0/(2pi C_d)"]), el("div", { class: "kpi-val" }, [`${((g0 / (2 * Math.PI * cd * 1e-3))).toFixed(1)} Hz`])])
      );

      const w = 720, h = 290;
      const svg = makeSvg(w, h, "Dendritic capacitive shunting attenuation vs frequency");
      const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, 10, 100, 0, Math.max(50, Math.ceil(vals[0] / 10) * 10), "Frequency (Hz)", "Fractional attenuation (%)", "Fig. A4b — Dendritic Capacitive Shunting Attenuation");
      drawPolyline(svg, freqs, vals, sx, sy, COLORS.ab, null, 2.5);
      svg.appendChild(svgEl("circle", { cx: sx(20), cy: sy(r20), r: 4.5, fill: COLORS.gm }));
      svg.appendChild(svgEl("circle", { cx: sx(80), cy: sy(r80), r: 4.5, fill: COLORS.model }));
      svgBox.replaceChildren(svg);
    }
    [sDg, sCd, sG0].forEach((s) => s.addEventListener("input", render));
    render();
  }

  /* ---- Section 5A: Fixation Closed-Loop Trajectory Simulator ---- */
  function mountFixationSim(host, bundle) {
    const fxStab = bundle.fixation_dynamics.stability;
    const modeSel = el("select", { id: "fx-mode" }, [
      el("option", { value: "case2_pd" }, ["Case 2 Signed PD (kp=1.5, kd=1.2)"]),
      el("option", { value: "case3_probe" }, ["Case 3 Active Probe (isotropic r)"]),
      el("option", { value: "zero" }, ["Zero Action (open-loop drift)"]),
      el("option", { value: "shuffled" }, ["Shuffled Case 2 (adversarial)"]),
    ]);
    const kSel = el("select", { id: "fx-k" }, [
      el("option", { value: "0.0" }, ["k = 0.0 (zero restoring force)"]),
      el("option", { value: "0.5" }, ["k = 0.5 (harmonic restoring force)"]),
    ]);
    const sDelay = el("input", { type: "range", min: "0.0", max: "1.0", step: "0.02", value: "0.06" });
    const sX0 = el("input", { type: "range", min: "-6.0", max: "6.0", step: "0.5", value: "4.0" });

    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["Controller: ", modeSel]),
      el("label", {}, ["Restoring k: ", kSel]),
      el("label", {}, ["Delay tau_d (s): ", sDelay, el("span", { id: "fx-tau-v" })]),
      el("label", {}, ["Init x_0 (rad): ", sX0, el("span", { id: "fx-x0-v" })]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const svgBox = el("div", { class: "svg-wrap" });
    host.replaceChildren(ctrl, kpis, svgBox);

    function render() {
      const mode = modeSel.value;
      const k = parseFloat(kSel.value);
      const tau = parseFloat(sDelay.value);
      const x0 = parseFloat(sX0.value);
      document.getElementById("fx-tau-v").textContent = tau.toFixed(2);
      document.getElementById("fx-x0-v").textContent = x0.toFixed(1);

      const dt = 0.02, beta = 0.5, bound = 10.0;
      const steps = 200; // 4.0 s
      const dSteps = Math.round(tau / dt);
      const ts = [], xs = [], vs = [];
      let x = x0, y = 2.0, vx = 0.0, vy = 0.0;
      const histX = [], histY = [], histVx = [], histVy = [];

      let prevR = Math.hypot(x, y), prevPsi = 0;
      for (let i = 0; i <= steps; i++) {
        ts.push(i * dt);
        xs.push(x);
        vs.push(vx);
        histX.push(x); histY.push(y); histVx.push(vx); histVy.push(vy);
        const j = Math.max(0, i - dSteps);
        const ox = histX[j], oy = histY[j], ovx = histVx[j], ovy = histVy[j];
        let ax = 0, ay = 0;
        if (mode === "case2_pd") {
          ax = -1.5 * ox - 1.2 * ovx;
          ay = -1.5 * oy - 1.2 * ovy;
        } else if (mode === "shuffled") {
          ax = 1.5 * oy + 0.75 * ox;
          ay = -1.5 * ox + 0.75 * oy;
        } else if (mode === "case3_probe") {
          // Strictly isotropic active probing: depends ONLY on scalar radius r(t)
          const rNow = Math.hypot(ox, oy);
          const dr = rNow - prevR;
          if (dr > 0.002) prevPsi += 1.9;
          prevR = rNow;
          const gain = rNow > 1.0 ? 1.6 : 0.2 * rNow;
          ax = gain * Math.cos(prevPsi) - 0.6 * ovx;
          ay = gain * Math.sin(prevPsi) - 0.6 * ovy;
        }
        const vxNext = vx + dt * (-beta * vx - k * x + ax);
        const vyNext = vy + dt * (-beta * vy - k * y + ay);
        x = Math.max(-bound, Math.min(bound, x + 0.5 * dt * (vx + vxNext)));
        y = Math.max(-bound, Math.min(bound, y + 0.5 * dt * (vy + vyNext)));
        vx = (x <= -bound && vxNext < 0) || (x >= bound && vxNext > 0) ? 0 : vxNext;
        vy = (y <= -bound && vyNext < 0) || (y >= bound && vyNext > 0) ? 0 : vyNext;
      }

      const finalR = Math.hypot(x, y);
      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Final radius r(4s)"]), el("div", { class: "kpi-val" }, [`${finalR.toFixed(3)} rad`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Target |r| <= 1.0 rad"]), el("div", { class: "kpi-val" }, [finalR <= 1.0 ? "ACQUIRED" : "OUTSIDE"])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Nominal tau_max"]), el("div", { class: "kpi-val" }, [`${fxStab.nominal_critical_delay_s.toFixed(4)} s`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Seed 2026 in these analyses"]), el("div", { class: "kpi-val" }, [bundle.fixation_dynamics.held_out_seed_2026_touched ? "USED" : "NOT USED"])])
      );

      const w = 720, h = 300;
      const svg = makeSvg(w, h, "Fixation Boat closed-loop trajectory");
      const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, 0, 4.0, -10, 10, "Time t (s)", "Position x (rad) / Velocity v (rad/s)", `Fig. A5a — Fixation Closed-Loop Plant (${mode}, k=${k}, tau_d=${tau.toFixed(2)} s)`);
      svg.appendChild(svgEl("rect", { x: sx(0), y: sy(1), width: sx(4) - sx(0), height: sy(-1) - sy(1), fill: COLORS.model, opacity: 0.1 }));
      drawPolyline(svg, ts, xs, sx, sy, COLORS.ab, null, 2.5);
      drawPolyline(svg, ts, vs, sx, sy, COLORS.gm, "4,3", 1.8);
      const leg = drawLegend([["x(t) [rad]", COLORS.ab], ["v(t) [rad/s]", COLORS.gm], ["Target |x|<=1.0 rad", COLORS.model]]);
      svgBox.replaceChildren(svg, leg);
    }
    [modeSel, kSel].forEach((x) => x.addEventListener("change", render));
    [sDelay, sX0].forEach((x) => x.addEventListener("input", render));
    render();
  }

  /* ---- Section 5B: Stability Boundary & Eligibility Lag-Matching ---- */
  function mountFixationTheory(host, bundle) {
    const fx = bundle.fixation_dynamics;
    const grid = fx.stability.stability_grid;
    const elig = fx.eligibility_credit_assignment;
    const stat = fx.statistical_qualification;

    const kpVals = [...new Set(grid.map((g) => g.kp))].sort((a, b) => a - b);
    const kpSel = el("select", { id: "fxt-kp" }, kpVals.map((kp) => el("option", { value: String(kp) }, [`K_p = ${kp}`])));
    kpSel.value = String(fx.stability.nominal_kp);
    const viewSel = el("select", { id: "fxt-view" }, [
      el("option", { value: "stability" }, ["Stability Delay Margin tau_max(K_d)"]),
      el("option", { value: "eligibility" }, ["Eligibility Credit Efficiency vs tau_e"]),
      el("option", { value: "power" }, ["Statistical Power Curve (seed 2025)"]),
    ]);
    const ctrl = el("div", { class: "ctrl-bar" }, [
      el("label", {}, ["Theory view: ", viewSel]),
      el("label", {}, ["Proportional gain: ", kpSel]),
    ]);
    const kpis = el("div", { class: "kpi-strip" });
    const svgBox = el("div", { class: "svg-wrap" });
    host.replaceChildren(ctrl, kpis, svgBox);

    function render() {
      const kp = parseFloat(kpSel.value);
      const vw = viewSel.value;
      const sub = grid.filter((g) => g.kp === kp).sort((a, b) => a.kd - b.kd);
      kpis.replaceChildren(
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Nominal tau_max"]), el("div", { class: "kpi-val" }, [`${fx.stability.nominal_critical_delay_s.toFixed(4)} s`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Optimal tau_e*"]), el("div", { class: "kpi-val" }, [`${elig.optimal_tau_e_s.toFixed(4)} s`])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["MDE (80% power)"]), el("div", { class: "kpi-val" }, [stat.mde_80pct_power.toFixed(3)])]),
        el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Small-n FWER (seed 2025)"]), el("div", { class: "kpi-val" }, [stat.empirical_fwer_under_global_null.toFixed(3)])])
      );

      const w = 720, h = 290;
      const svg = makeSvg(w, h, "Fixation Boat stability, eligibility, and statistical qualification");
      if (vw === "eligibility") {
        const c = elig.curve;
        const xs = c.map((r) => Math.log10(r.tau_e_s));
        const ys = c.map((r) => r.credit_efficiency);
        const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, Math.min(...xs), Math.max(...xs), 0, 1.0, "log10(tau_e [s])", "Credit assignment efficiency", `Fig. A5b — Eligibility Lag-Matching (tau_e* = ${elig.optimal_tau_e_s.toFixed(3)} s)`);
        drawPolyline(svg, xs, ys, sx, sy, COLORS.ab, null, 2.5);
        svg.appendChild(svgEl("line", { x1: sx(Math.log10(elig.optimal_tau_e_s)), y1: sy(0), x2: sx(Math.log10(elig.optimal_tau_e_s)), y2: sy(1), stroke: COLORS.gm, "stroke-dasharray": "4,3" }));
      } else if (vw === "power") {
        const pc = stat.power_curve;
        const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, 0, 0.32, 0, 1.05, "Effect size delta", "Statistical power", `Fig. A5b — Seed-2025 Power Curve (MDE_80 = ${stat.mde_80pct_power.toFixed(3)})`);
        drawPolyline(svg, pc.map((r) => r.delta), pc.map((r) => r.power), sx, sy, COLORS.model, null, 2.5);
        svg.appendChild(svgEl("line", { x1: sx(0), y1: sy(0.8), x2: sx(0.32), y2: sy(0.8), stroke: COLORS.gm, "stroke-dasharray": "4,3" }));
      } else {
        const { sx, sy } = drawAxes(svg, w, h, { l: 54, r: 20, t: 36, b: 42 }, 0, 2.6, 0, 2.0, "Derivative gain K_d (s)", "Critical delay tau_max (s)", `Fig. A5b — Stability Delay Margin tau_max(K_d) at K_p = ${kp}`);
        drawPolyline(svg, sub.map((g) => g.kd), sub.map((g) => g.critical_delay_s), sx, sy, COLORS.model, null, 2.5);
        for (const g of sub) {
          svg.appendChild(svgEl("circle", { cx: sx(g.kd), cy: sy(g.critical_delay_s), r: 4, fill: COLORS.ab }));
        }
      }
      svgBox.replaceChildren(svg);
    }
    kpSel.addEventListener("change", render);
    viewSel.addEventListener("change", render);
    render();
  }

  /* ---- Ecosystem Architecture: OCMA-Research -> JaxFNE -> JaxFNE-Research ---- */
  function mountEcosystemArchitecture(host, bundle) {
    const eco = bundle.ecosystem_architecture;
    if (!eco) { host.textContent = "Ecosystem architecture data unavailable."; return; }
    const flow = el("div", { class: "arch-flow" });
    eco.layers.forEach((lyr, i) => {
      if (i > 0) flow.appendChild(el("div", { class: "arch-arrow", "aria-hidden": "true" }, ["\u2192"]));
      flow.appendChild(el("div", { class: "arch-node" }, [
        el("span", { class: "arch-role", text: lyr.layer }),
        el("strong", {}, [el("a", { href: lyr.url, target: "_blank", rel: "noopener noreferrer", text: lyr.name })]),
        el("code", { text: `${lyr.repo} \u00b7 ${lyr.version}` }),
        el("span", { class: "muted", text: lyr.ref }),
        el("span", { class: "small-note", text: lyr.role }),
      ]));
    });
    const tierGrid = el("div", { class: "tier-grid" }, eco.epistemic_tiers.map((t) =>
      el("div", { class: "tier-card" }, [
        el("h4", { text: t.tier }),
        el("p", { class: "small-note" }, [el("strong", { text: "Establishes: " }), t.establishes]),
        el("p", { class: "small-note muted" }, [el("strong", { text: "Does not establish: " }), t.does_not_establish]),
      ])
    ));
    const progRows = eco.programmes.map((p) =>
      el("tr", {}, [
        el("td", {}, [el("strong", { text: p.name })]),
        el("td", {}, [el("span", { class: `gate-${p.state.split(" ")[0]}`, text: p.state })]),
        el("td", {}, [el("code", { text: p.sha })]),
        el("td", { text: p.tier_note }),
      ])
    );
    const progTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Programme" }),
          el("th", { text: "Status" }),
          el("th", { text: "SHA" }),
          el("th", { text: "Verification & Scope Summary" }),
        ])]),
        el("tbody", {}, progRows),
      ]),
    ]);
    host.replaceChildren(flow, el("h4", { text: "Three-Tier Epistemic Separation" }), tierGrid, progTbl);
  }

  /* ---- Multiscale Propofol Overview ---- */
  function mountPropofolOverview(host, bundle) {
    const pv = bundle.propofol_v8;
    if (!pv) { host.textContent = "Propofol summary bundle unavailable."; return; }
    const prov = pv.provenance;
    const b1 = pv.block1_endog_bandpass;
    const b2 = pv.block2_cross_animal;
    const b3 = pv.block3_robust_oed;
    const ex = pv.exact_checks_v7_block4;
    const m5a = b1.models.M5a_endog_tc_openloop;
    const m5b = b1.models.M5b_endog_tc_closedloop;
    const a50 = b2.allometric_ablation_causal_anchored["exp_0.50"];
    const p7b = b3.protocols_cross_ridge.P7b_dopt_6seg;
    const deg = b1.primary_contrasts_m3_holm.M5b_minus_M5a;

    const kpis = el("div", { class: "kpi-strip" }, [
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label", text: "M5a / M5b RMSE" }), el("div", { class: "kpi-val", text: `${m5a.inband_rmse_seedavg.toFixed(4)} / ${m5b.inband_rmse_seedavg.toFixed(4)}` })]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label", text: "R_bp (M5a / emp)" }), el("div", { class: "kpi-val", text: `${m5a.bandpass_prominence_ratio.toFixed(3)} / ${b1.empirical_heldout.bandpass_prominence_ratio.toFixed(3)}` })]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label", text: "Allometry b=0.50" }), el("div", { class: "kpi-val", text: `${a50.mary_to_mrjones.toFixed(3)} / ${a50.mrjones_to_mary.toFixed(3)}` })]),
      el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label", text: "P7b log det(F)" }), el("div", { class: "kpi-val", text: `${p7b.ke0_0p05_logdet.toFixed(2)} / ${p7b.ke0_0p456_logdet.toFixed(2)}` })]),
    ]);

    const tiers = el("div", { class: "tier-grid" }, [
      el("div", { class: "tier-card" }, [
        el("h4", { text: "Computational Verification" }),
        el("p", { class: "small-note", text: `Augmented PK mass balance: ${ex.pk_mass_balance_dt_30s.toExponential(2)} (30 s). M5b paired-Brownian SDE mean: ${b1.exact_controls_M5b.paired_brownian_sde_abs_mean_diff.toExponential(2)}. Matched-PRNG zero-drive null: ${b1.exact_controls_M5b.matched_prng_zero_drive_null_max_abs_dcoh.toExponential(2)}.` }),
      ]),
      el("div", { class: "tier-card" }, [
        el("h4", { text: "Empirical Correspondence" }),
        el("p", { class: "small-note", text: `Public Bastos et al. (2021) eLife (${prov.n_sua_sessions} SUA + ${prov.n_coherence_sessions} coherence sessions, n=${prov.n_animals} animals, ${prov.n_recovery_observations} recovery). Train-only F_local=${pv.v7_observation.train_fano_local_combined.toFixed(3)} + NB loss=${pv.v7_observation.cells_5.fano_local_train__nb.strict_oos_loss_mean.toFixed(3)}.` }),
      ]),
      el("div", { class: "tier-card" }, [
        el("h4", { text: "Mechanistic Identification" }),
        el("p", { class: "small-note", text: `Endogenous TC-RE rebound (M5a/M5b) separates sharply from cortical-only M4 (RMSE ${b1.models.M4_endog_cort_exc_adapt.inband_rmse_seedavg.toFixed(4)}). However, M5b vs M5a remains degenerate on cortical-only coherence (diff +${deg.mean_diff_seedavg.toFixed(4)}, p_sf=${deg.exact_sign_flip_p.toFixed(5)}).` }),
      ]),
    ]);

    const provLine = el("p", { class: "muted" }, [
      `Provenance: latest @ `, el("code", { text: prov.v8_commit }),
      ` \u00b7 prior @ `, el("code", { text: prov.v7_commit }),
      ` \u00b7 spec @ `, el("code", { text: prov.v8_spec_commit }),
      ` \u00b7 source class: `, el("code", { text: prov.data_source_class }),
      ` \u00b7 schedule: `, el("code", { text: prov.dosing_schedule_provenance }),
      ` \u00b7 manuscript: `, el("code", { text: prov.manuscript_status }),
    ]);

    host.replaceChildren(kpis, tiers, provLine);
  }

  /* ---- Multiscale Propofol Bandpass Ladder & Eigenvalue Audit ---- */
  function mountPropofolBandpass(host, bundle) {
    const b1 = bundle.propofol_v8.block1_endog_bandpass;
    const emp = b1.empirical_heldout;
    const order = ["M0_indep", "M4_endog_cort_exc_adapt", "M1c_exog_res", "M5a_endog_tc_openloop", "M5b_endog_tc_closedloop"];
    const mRows = order.map((id) => {
      const m = b1.models[id];
      return el("tr", {}, [
        el("td", {}, [el("code", { text: id })]),
        el("td", { text: m.inband_rmse_seedavg.toFixed(4) }),
        el("td", { text: `[${m.inband_rmse_session_ci95[0].toFixed(4)}, ${m.inband_rmse_session_ci95[1].toFixed(4)}]` }),
        el("td", { text: m.delta_slow_mean.toFixed(4) }),
        el("td", { text: m.r_pair_slow.toFixed(3) }),
        el("td", { text: m.peak_freq_hz !== null ? `${m.peak_freq_hz.toFixed(2)} Hz` : "-" }),
        el("td", { text: m.bandpass_prominence_ratio !== null ? m.bandpass_prominence_ratio.toFixed(3) : "-" }),
      ]);
    });
    mRows.push(el("tr", { class: "emp-row" }, [
      el("td", {}, [el("strong", { text: "Held-out empirical (n=6)" })]),
      el("td", { text: "-" }),
      el("td", { text: "-" }),
      el("td", { text: emp.delta_slow.toFixed(4) }),
      el("td", { text: "-" }),
      el("td", { text: `${emp.peak_freq_hz.toFixed(2)} Hz` }),
      el("td", { text: emp.bandpass_prominence_ratio.toFixed(3) }),
    ]));

    const modelTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Model" }),
          el("th", { text: "In-band RMSE" }),
          el("th", { text: "Session 95% CI" }),
          el("th", { text: "Delta SW" }),
          el("th", { text: "r_pair" }),
          el("th", { text: "f_pk" }),
          el("th", { text: "R_bp" }),
        ])]),
        el("tbody", {}, mRows),
      ]),
    ]);

    const cRows = Object.entries(b1.primary_contrasts_m3_holm).map(([k, c]) =>
      el("tr", {}, [
        el("td", {}, [el("code", { text: k })]),
        el("td", { text: c.mean_diff_seedavg.toFixed(5) }),
        el("td", { text: `[${c.paired_t_ci95[0].toFixed(5)}, ${c.paired_t_ci95[1].toFixed(5)}]` }),
        el("td", { text: c.exact_sign_flip_p.toFixed(5) }),
        el("td", { text: c.p_holm_m3.toFixed(5) }),
      ])
    );
    const sec = b1.secondary_contrast_M5b_minus_M1c;
    cRows.push(el("tr", {}, [
      el("td", {}, [el("code", { text: "M5b_minus_M1c (sec)" })]),
      el("td", { text: sec.mean_diff_seedavg.toFixed(5) }),
      el("td", { text: `[${sec.paired_t_ci95[0].toFixed(5)}, ${sec.paired_t_ci95[1].toFixed(5)}]` }),
      el("td", { text: sec.exact_sign_flip_p.toFixed(5) }),
      el("td", { text: "-" }),
    ]));

    const conTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Contrast (m=3 Holm)" }),
          el("th", { text: "Mean Diff" }),
          el("th", { text: "Paired t 95% CI" }),
          el("th", { text: "Exact p_sf" }),
          el("th", { text: "p_Holm" }),
        ])]),
        el("tbody", {}, cRows),
      ]),
    ]);

    const eigRows = Object.entries(b1.eigenvalue_audit).map(([k, e]) =>
      el("tr", {}, [
        el("td", {}, [el("code", { text: k })]),
        el("td", { text: `${e.f0_hz.toFixed(3)} Hz` }),
        el("td", { text: `${e.fd_hz.toFixed(3)} Hz` }),
        el("td", { text: e.Q_factor.toFixed(3) }),
        el("td", { text: e.alpha_t_occ !== null ? e.alpha_t_occ.toFixed(3) : "-" }),
      ])
    );
    const eigTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "System Mode" }),
          el("th", { text: "f0" }),
          el("th", { text: "f_d" }),
          el("th", { text: "Q factor" }),
          el("th", { text: "alpha_T*occ" }),
        ])]),
        el("tbody", {}, eigRows),
      ]),
    ]);

    host.replaceChildren(
      el("h4", { text: `Model Comparison (${b1.n_eval_seeds} unseen seeds, ${b1.smoothing_fwhm_hz.toFixed(1)} Hz FWHM)` }),
      modelTbl,
      el("h4", { text: "Primary & Secondary Paired Contrasts" }),
      conTbl,
      el("h4", { text: "Analytical 2x2 Jacobian Eigenvalue Audit (Peak Threshold Q > 0.707)" }),
      eigTbl
    );
  }

  /* ---- Multiscale Propofol Cross-Animal Transfer & D-Optimal OED ---- */
  function mountPropofolXAnimalOed(host, bundle) {
    const b2 = bundle.propofol_v8.block2_cross_animal;
    const b3 = bundle.propofol_v8.block3_robust_oed;

    const xRows = [
      el("tr", {}, [
        el("td", { text: "Global h_base baseline" }),
        el("td", { text: b2.v7_global_hb_baseline.mary_to_mrjones.toFixed(3) }),
        el("td", { text: b2.v7_global_hb_baseline.mrjones_to_mary.toFixed(3) }),
        el("td", { text: "-" }),
      ]),
      ...Object.entries(b2.allometric_ablation_causal_anchored).map(([, a]) =>
        el("tr", {}, [
          el("td", { text: `Causal awake + allometry b=${a.allometric_exp.toFixed(2)}` }),
          el("td", { text: a.mary_to_mrjones.toFixed(3) }),
          el("td", { text: a.mrjones_to_mary.toFixed(3) }),
          el("td", { text: `${a.ec50_mary.toFixed(2)} / ${a.ec50_mrjones.toFixed(2)} (${a.ec50_ratio_m_over_j.toFixed(2)}x)` }),
        ])
      ),
      el("tr", {}, [
        el("td", { text: "Causal b=0.50 + 1-scalar target EC50" }),
        el("td", { text: b2.one_scalar_ec50_transfer.mary_to_mrjones_ec50_only.oos_loss_mean.toFixed(3) }),
        el("td", { text: b2.one_scalar_ec50_transfer.mrjones_to_mary_ec50_only.oos_loss_mean.toFixed(3) }),
        el("td", { text: `${b2.one_scalar_ec50_transfer.mary_to_mrjones_ec50_only.ec50_target.toFixed(2)} / ${b2.one_scalar_ec50_transfer.mrjones_to_mary_ec50_only.ec50_target.toFixed(2)}` }),
      ]),
    ];

    const xTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Transfer Configuration" }),
          el("th", { text: "Mary -> MrJones" }),
          el("th", { text: "MrJones -> Mary" }),
          el("th", { text: "EC50 (M / J, ug/mL)" }),
        ])]),
        el("tbody", {}, xRows),
      ]),
    ]);

    const pRows = Object.entries(b3.protocols_cross_ridge).map(([pid, p]) =>
      el("tr", {}, [
        el("td", {}, [el("code", { text: pid })]),
        el("td", { text: `${p.ke0_0p05_logdet.toFixed(2)} (${p.ke0_0p05_regime})` }),
        el("td", { text: `${p.ke0_0p456_logdet.toFixed(2)} (${p.ke0_0p456_regime})` }),
        el("td", { text: p.mean_logdet.toFixed(2) }),
        el("td", { text: p.interp_both ? "YES" : "NO" }),
      ])
    );

    const pTbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Protocol" }),
          el("th", { text: "k_e0 = 0.05 min^-1" }),
          el("th", { text: "k_e0 = 0.456 min^-1" }),
          el("th", { text: "Mean log det(F)" }),
          el("th", { text: "Interp Both?" }),
        ])]),
        el("tbody", {}, pRows),
      ]),
    ]);

    const segText = el("p", { class: "muted" }, [
      `P7b_dopt_6seg (6 x 10 min mg/kg/min): `,
      el("code", { text: `[${b3.p7b_segments_mg_kg_min.map((x) => x.toFixed(3)).join(", ")}]` }),
      ` \u00b7 B=30 suppression 95% CI: `,
      el("code", { text: `[${b3.p7b_suppression_dB_boot_ci95_b30[0].toFixed(2)}, ${b3.p7b_suppression_dB_boot_ci95_b30[1].toFixed(2)}] dB` }),
      ` \u00b7 training peak C_e p95: `,
      el("code", { text: `${b3.train_ce_p95_ug_ml.toFixed(2)} ug/mL` }),
    ]);

    host.replaceChildren(
      el("h4", { text: "Cross-Animal Transfer Decomposition (Strict Held-Out OOS Loss)" }),
      xTbl,
      el("h4", { text: "Cross-Ridge 4-Parameter FIM D-Optimality (P1-P7b)" }),
      pTbl,
      segText
    );
  }

  /* ---- Multiscale Propofol Computational Verification Invariants ---- */
  function mountPropofolExactChecks(host, bundle) {
    const ex = bundle.propofol_v8.exact_checks_v7_block4;
    const m5b = bundle.propofol_v8.block1_endog_bandpass.exact_controls_M5b;
    const rows = [
      ["Augmented PK mass balance (dt = 1 s)", ex.pk_mass_balance_dt_1s.toExponential(2), "PASS (< 1e-12)"],
      ["Augmented PK mass balance (dt = 30 s)", ex.pk_mass_balance_dt_30s.toExponential(2), "PASS (< 1e-12)"],
      ["M3 paired-Brownian SDE (0.5 vs 0.25 ms, mean / max)", `${ex.sde_m3_abs_mean_diff.toExponential(2)} / ${ex.sde_m3_max_abs_diff.toExponential(2)}`, "PASS"],
      ["M3 matched-PRNG zero-drive null (occ=0, sigma=0)", ex.matched_prng_zero_drive_null_m3.toExponential(2), "PASS (exact 0)"],
      ["M3 pure tonic conductance shift (sigma=0)", ex.tonic_only_max_abs_dcoh.toFixed(4), "DIAGNOSTIC"],
      ["M2 adapt-only ablation (no shared OU, dSW)", ex.m2_adapt_only_no_shared_dsw.toFixed(4), "NEGATIVE PRESERVED"],
      ["M5b paired-Brownian SDE (0.5 vs 0.25 ms, mean / max)", `${m5b.paired_brownian_sde_abs_mean_diff.toExponential(2)} / ${m5b.paired_brownian_sde_max_abs_diff.toExponential(2)}`, "PASS"],
      ["M5b matched-PRNG zero-drive null (occ=0, sigma=0)", m5b.matched_prng_zero_drive_null_max_abs_dcoh.toExponential(2), "PASS (exact 0)"],
    ];
    const tbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", { text: "Check" }),
          el("th", { text: "Measured Residual / Value" }),
          el("th", { text: "Disposition" }),
        ])]),
        el("tbody", {}, rows.map(([k, v, d]) =>
          el("tr", {}, [el("td", { text: k }), el("td", {}, [el("code", { text: v })]), el("td", { text: d })])
        )),
      ]),
    ]);
    host.replaceChildren(tbl);
  }

  /* ---- Portfolio Dashboard: KPIs & Quick Launch ---- */
  function mountPortfolioKpis(host, bundle) {
    const pd = bundle.portfolio_dashboard;
    if (!pd || !pd.repo_stats) {
      host.textContent = "Portfolio stats unavailable in bundle.";
      return;
    }
    const rs = pd.repo_stats;
    const inv = rs.jaxfne_0519_invariants || {};
    const kpis = el("div", { class: "kpi-strip" }, [
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["Series / Pillars"]),
        el("div", { class: "kpi-val" }, [`${rs.n_series} / ${rs.n_pillars}`]),
      ]),
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["Execution Authority"]),
        el("div", { class: "kpi-val" }, [`jaxfne ${rs.jaxfne_authority}`]),
      ]),
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["NWB + DANDI Freeze"]),
        el("div", { class: "kpi-val" }, [`${rs.n_works_nwb_certified}/${rs.n_works_nwb_total} (jnwb ${rs.jnwb_version})`]),
      ]),
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["Lean 4 Theorems"]),
        el("div", { class: "kpi-val" }, [String(rs.lean_theorems.total)]),
      ]),
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["Sealed Artifacts"]),
        el("div", { class: "kpi-val" }, [String(rs.n_sealed_artifacts)]),
      ]),
      el("div", { class: "kpi-box" }, [
        el("div", { class: "kpi-label" }, ["TODOs (Live / Done)"]),
        el("div", { class: "kpi-val" }, [`${rs.todo_live_count} / ${rs.todo_done_count}`]),
      ]),
    ]);
    const quick = el("div", { class: "quick-links" }, [
      el("a", { class: "btn-filter active", href: "portfolio.html" }, ["Portfolio Results & Stats"]),
      el("a", { class: "btn-filter", href: "dashboard/index.html" }, ["Tabular Project Dashboard"]),
      el("a", { class: "btn-filter", href: "jaxfne_fixation_boat/index.html" }, ["Fixation Boat Interactive"]),
      el("a", { class: "btn-filter", href: "dashboard.html" }, ["Raster & Atlas Mirror"]),
      el("a", { class: "btn-filter", href: "manuscripts.html" }, ["Manuscripts & Artifacts"]),
    ]);
    const meta = el("p", { class: "muted small-note" }, [
      `0.5.19 invariants: ${inv.verdict || "-"} · `,
      `PK closed mass-balance err: ${inv.pk_closed_mass_balance_err != null ? inv.pk_closed_mass_balance_err.toExponential(2) : "-"} · `,
      `Radial MEG nullity: ${inv.radial_meg_nullity_passed ? "PASS" : "CHECK"} · `,
      `Reference modules: ${inv.reference_py_files ?? "-"} · `,
      `Empirical omission data accessed: ${String(rs.empirical_omission_data_accessed)}.`,
    ]);
    host.replaceChildren(kpis, quick, meta);
  }

  /* ---- Portfolio Dashboard: Filterable All-8-Series Directory ---- */
  function _statusPillClass(status) {
    const s = String(status || "").toLowerCase();
    if (s.includes("frozen") || s.includes("qualified")) return "status-pill status-ok";
    if (s.includes("firewall") || s.includes("blocked")) return "status-pill status-warn";
    return "status-pill status-active";
  }

  function mountPortfolioProjects(host, bundle) {
    const pd = bundle.portfolio_dashboard;
    const sc = bundle.series_catalog;
    if (!pd || !pd.series_details || !sc) {
      host.textContent = "Series directory unavailable.";
      return;
    }
    let activePillar = "all";
    let query = "";

    const search = el("input", {
      type: "search",
      placeholder: "Filter by id, name, or status...",
      class: "search-input",
      "aria-label": "Filter research series",
    });
    const btnsWrap = el("div", { class: "filter-group" });
    const grid = el("div", { class: "project-card-grid" });

    const pillarChoices = [{ id: "all", name: "All Series" }, ...(sc.pillars || [])];

    function render() {
      btnsWrap.replaceChildren(
        ...pillarChoices.map((p) => {
          const b = el(
            "button",
            { type: "button", class: `btn-filter${activePillar === p.id ? " active" : ""}` },
            [p.name]
          );
          b.addEventListener("click", () => {
            activePillar = p.id;
            render();
          });
          return b;
        })
      );

      const q = query.trim().toLowerCase();
      const filtered = pd.series_details.filter((s) => {
        if (activePillar !== "all" && s.pillar !== activePillar) return false;
        if (!q) return true;
        return `${s.id} ${s.name} ${s.short_name} ${s.status} ${s.summary}`.toLowerCase().includes(q);
      });

      if (!filtered.length) {
        grid.replaceChildren(el("p", { class: "muted" }, ["No series match the current filter."]));
        return;
      }

      grid.replaceChildren(
        ...filtered.map((s) => {
          const badges = [
            el("span", { class: _statusPillClass(s.status) }, [s.status.replace(/_/g, " ")]),
          ];
          if (s.nwb_total_count > 0) {
            badges.push(el("span", { class: "status-pill status-ok" }, [`NWB ${s.nwb_certified_count}/${s.nwb_total_count}`]));
          }
          if (s.lean_theorems > 0) {
            badges.push(el("span", { class: "status-pill status-active" }, [`${s.lean_theorems} Lean`]));
          }
          const links = (s.atlas_pages || []).map((pg) =>
            el("a", { href: pg, class: "card-link" }, [pg.replace(".html", "")])
          );
          if (!links.length) {
            links.push(el("a", { href: "portfolio.html", class: "card-link" }, ["View stats in portfolio"]));
          }
          return el("div", { class: "atlas-card project-card" }, [
            el("div", { class: "project-card-head" }, [
              el("code", { class: "series-id", text: s.id }),
              el("h4", {}, [s.name]),
            ]),
            el("div", { class: "pill-row" }, badges),
            el("p", { class: "small-note" }, [s.summary]),
            el("div", { class: "muted small-note" }, [
              `${s.n_code_paths} code paths · ${s.n_doc_paths} key docs · ${s.has_manuscript ? "manuscript PDF" : "no standalone PDF"}`,
            ]),
            el("div", { class: "card-links" }, links),
          ]);
        })
      );
    }

    search.addEventListener("input", () => {
      query = search.value;
      render();
    });
    const ctrl = el("div", { class: "ctrl-bar" }, [btnsWrap, search]);
    host.replaceChildren(ctrl, grid);
    render();
  }

  /* ---- Portfolio Page: jaxfne==0.5.19 10-Seed Reproducibility Charts ---- */
  function mountPortfolioReproCharts(host, bundle) {
    const pd = bundle.portfolio_dashboard;
    const sets = (pd && pd.reproducibility_0519) || [];
    if (!sets.length) {
      host.textContent = "No 0.5.19 10-seed reproducibility series available.";
      return;
    }
    const sel = el(
      "select",
      { id: "repro-metric-sel", "aria-label": "Select reproducibility metric" },
      sets.map((s) => el("option", { value: s.id }, [`${s.label} (${s.n} seeds, ${s.backend})`]))
    );
    const kpiHost = el("div");
    const chartHost = el("div", { class: "svg-wrap" });
    const compHost = el("div", { class: "svg-wrap" });

    function renderSelected() {
      const ds = sets.find((x) => x.id === sel.value) || sets[0];
      kpiHost.replaceChildren(
        el("div", { class: "kpi-strip" }, [
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Mean"]), el("div", { class: "kpi-val" }, [ds.mean.toFixed(4)])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["SD"]), el("div", { class: "kpi-val" }, [ds.sd.toFixed(4)])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Min"]), el("div", { class: "kpi-val" }, [ds.min.toFixed(4)])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Max"]), el("div", { class: "kpi-val" }, [ds.max.toFixed(4)])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Backend"]), el("div", { class: "kpi-val" }, [ds.backend])]),
        ])
      );

      const w = 760, h = 250;
      const pad = { l: 68, r: 22, t: 28, b: 42 };
      const vals = ds.values;
      const lo = Math.min(...vals, ds.mean - ds.sd);
      const hi = Math.max(...vals, ds.mean + ds.sd);
      const span = hi - lo || 1;
      const yMin = lo - 0.15 * span;
      const yMax = hi + 0.15 * span;
      const svg = makeSvg(w, h, ds.label);
      const { sx, sy } = drawAxes(
        svg, w, h, pad, 0, ds.n - 1, yMin, yMax,
        "Seed index (10-seed sweep)", ds.unit, ds.label, { xTicks: Math.min(ds.n - 1, 9), yTicks: 5 }
      );
      // Mean +/- SD band
      const yBandTop = sy(ds.mean + ds.sd);
      const yBandBot = sy(ds.mean - ds.sd);
      svg.appendChild(svgEl("rect", {
        x: pad.l, y: yBandTop, width: w - pad.l - pad.r, height: Math.max(1, yBandBot - yBandTop),
        fill: "#38bdf8", "fill-opacity": "0.14",
      }));
      // Mean line
      svg.appendChild(svgEl("line", {
        x1: pad.l, y1: sy(ds.mean), x2: w - pad.r, y2: sy(ds.mean),
        stroke: "#38bdf8", "stroke-width": 1.8, "stroke-dasharray": "5 4",
      }));
      // Seed bars/points
      vals.forEach((v, i) => {
        svg.appendChild(svgEl("line", {
          x1: sx(i), y1: sy(ds.mean), x2: sx(i), y2: sy(v),
          stroke: "#4ade80", "stroke-width": 2, "stroke-opacity": "0.6",
        }));
        const dot = svgEl("circle", { cx: sx(i), cy: sy(v), r: 5, fill: "#4ade80", stroke: "#0d1117", "stroke-width": 1.2 });
        dot.appendChild(svgEl("title"));
        dot.firstChild.textContent = `seed ${ds.seeds[i]}: ${v}`;
        svg.appendChild(dot);
      });
      chartHost.replaceChildren(
        svg,
        drawLegend([
          ["Per-seed value", "#4ade80"],
          ["Mean +/- 1 SD band", "#38bdf8"],
        ])
      );
    }

    function renderComposition() {
      const details = pd.series_details || [];
      const w = 760, h = 230;
      const pad = { l: 56, r: 18, t: 28, b: 44 };
      const maxVal = Math.max(1, ...details.map((d) => Math.max(d.n_code_paths, d.n_doc_paths, d.lean_theorems)));
      const svg = makeSvg(w, h, "Portfolio composition across S1-S8");
      const { sx, sy } = drawAxes(svg, w, h, pad, -0.5, details.length - 0.5, 0, maxVal * 1.12, "Series", "Count", "Lean 4 theorems, key docs, and code paths per series", { hideXTicks: true });
      const bw = 12;
      details.forEach((d, idx) => {
        const cx = sx(idx);
        const bars = [
          { val: d.n_code_paths, dx: -bw - 1, color: "#38bdf8", name: "code paths" },
          { val: d.n_doc_paths, dx: -0.5, color: "#4ade80", name: "key docs" },
          { val: d.lean_theorems, dx: bw + 1, color: "#c084fc", name: "Lean theorems" },
        ];
        bars.forEach((b) => {
          const yTop = sy(b.val);
          const bh = Math.max(0, sy(0) - yTop);
          const r = svgEl("rect", { x: cx + b.dx - bw / 2, y: yTop, width: bw - 1, height: bh, fill: b.color, rx: 1.5 });
          r.appendChild(svgEl("title"));
          r.firstChild.textContent = `${d.id} ${b.name}: ${b.val}`;
          svg.appendChild(r);
        });
        const lbl = svgEl("text", { x: cx, y: h - 22, "text-anchor": "middle", fill: "#c9d1d9", "font-size": 10 });
        lbl.textContent = d.id;
        svg.appendChild(lbl);
      });
      compHost.replaceChildren(
        svg,
        drawLegend([
          ["Code paths", "#38bdf8"],
          ["Key docs", "#4ade80"],
          ["Lean 4 theorems", "#c084fc"],
        ])
      );
    }

    sel.addEventListener("change", renderSelected);
    host.replaceChildren(
      el("div", { class: "ctrl-bar" }, [el("label", {}, ["Metric: ", sel])]),
      kpiHost,
      chartHost,
      el("h3", { style: "margin-top:16px;" }, ["Portfolio Composition (S1–S8)"]),
      compHost
    );
    renderSelected();
    renderComposition();
  }

  /* ---- Portfolio Page: NWB + DANDI Freeze Table ---- */
  function mountPortfolioNwbDandi(host, bundle) {
    const rows = (bundle.portfolio_dashboard && bundle.portfolio_dashboard.nwb_dandi_freeze) || [];
    if (!rows.length) {
      host.textContent = "NWB/DANDI freeze data unavailable.";
      return;
    }
    const tbl = el("div", { class: "table-wrap" }, [
      el("table", { class: "data" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Work" }),
            el("th", { text: "Series" }),
            el("th", { text: "Seed" }),
            el("th", { text: "Units" }),
            el("th", { text: "Size vs 512 KiB budget" }),
            el("th", { text: "Layers" }),
            el("th", { text: "DANDI" }),
            el("th", { text: "SHA-256 (12)" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          rows.map((r) => {
            const pct = Math.min(100, (100 * r.nwb_bytes) / (r.max_nwb_bytes || 524288));
            const bar = el("div", { class: "size-bar-wrap" }, [
              el("div", { class: "size-bar-track" }, [
                el("div", { class: "size-bar-fill", style: `width:${pct.toFixed(1)}%` }),
              ]),
              el("span", { class: "small-note" }, [`${(r.nwb_bytes / 1024).toFixed(1)} KiB`]),
            ]);
            return el("tr", {}, [
              el("td", {}, [el("code", { text: r.work })]),
              el("td", { text: r.series }),
              el("td", { text: String(r.seed) }),
              el("td", { text: String(r.n_units) }),
              el("td", {}, [bar]),
              el("td", { text: `${r.n_layers_passed}/6` }),
              el("td", {}, [el("span", { class: r.dandi_ready ? "status-pill status-ok" : "status-pill status-warn" }, [r.dandi_ready ? "READY" : "NO"])]),
              el("td", {}, [el("code", { text: r.nwb_sha12 })]),
            ]);
          })
        ),
      ]),
    ]);
    host.replaceChildren(tbl);
  }

  /* ---- Portfolio Page: Cross-Series Quantitative Inspector (S2, S6, S7, S8) ---- */
  function mountPortfolioCrossSeries(host, bundle) {
    const cs = bundle.portfolio_dashboard && bundle.portfolio_dashboard.cross_series_highlights;
    if (!cs) {
      host.textContent = "Cross-series highlights unavailable.";
      return;
    }
    const tabs = [
      { id: "s2", label: "S2 LANSA-SCZ" },
      { id: "s6", label: "S6 Biophys-OED" },
      { id: "s7", label: "S7 AGSDR" },
      { id: "s8", label: "S8 Integrated & JDNA Learn" },
    ];
    let active = "s2";
    const tabBar = el("div", { class: "ctrl-bar subtab-bar" });
    const body = el("div");

    function renderBarSvg(title, items, ylabel) {
      const w = 720, h = 220;
      const pad = { l: 64, r: 18, t: 28, b: 64 };
      const vals = items.map((x) => x.value);
      const yMin = Math.min(0, ...vals);
      const yMax = Math.max(0.01, ...vals) * 1.15;
      const svg = makeSvg(w, h, title);
      const { sx, sy } = drawAxes(svg, w, h, pad, -0.5, items.length - 0.5, yMin, yMax, "", ylabel, title, { hideXTicks: true });
      const bw = Math.min(44, Math.max(18, (w - pad.l - pad.r) / (items.length * 1.7)));
      items.forEach((it, i) => {
        const cx = sx(i);
        const y0 = sy(0);
        const y1 = sy(it.value);
        const rect = svgEl("rect", {
          x: cx - bw / 2,
          y: Math.min(y0, y1),
          width: bw,
          height: Math.max(1, Math.abs(y1 - y0)),
          fill: it.color || "#38bdf8",
          rx: 2,
        });
        rect.appendChild(svgEl("title"));
        rect.firstChild.textContent = `${it.label}: ${it.value}`;
        svg.appendChild(rect);
        const t = svgEl("text", { x: cx, y: h - 38, "text-anchor": "middle", fill: "#c9d1d9", "font-size": 10 });
        t.textContent = it.short || it.label;
        svg.appendChild(t);
      });
      return el("div", { class: "svg-wrap" }, [svg]);
    }

    function renderBody() {
      tabBar.replaceChildren(
        ...tabs.map((t) => {
          const b = el("button", { type: "button", class: `btn-filter${active === t.id ? " active" : ""}` }, [t.label]);
          b.addEventListener("click", () => {
            active = t.id;
            renderBody();
          });
          return b;
        })
      );

      if (active === "s2") {
        const d = cs.s2_lansa_scz;
        const kpis = el("div", { class: "kpi-strip" }, [
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["M1–M4 Verdict"]), el("div", { class: "kpi-val" }, [d.m1_m4_verdict])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["M2b Dual AMPA/NMDA"]), el("div", { class: "kpi-val" }, [d.m2b_verdict])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["PV − SST Gamma Ratio"]), el("div", { class: "kpi-val" }, [`+${d.pv_minus_sst_gamma_ratio_mean} (d=${d.pv_minus_sst_cohen_dz})`])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["M3b Kirchhoff Err"]), el("div", { class: "kpi-val" }, [d.m3b_kirchhoff_err.toExponential(2)])]),
        ]);
        const svg = renderBarSvg(
          "LANSA-SCZ M1–M4 Spontaneous Sup/Deep Gamma Ratio",
          (d.m1_m4_spont_arms || []).map((a) => ({
            label: a.arm,
            short: a.arm.replace(/_/g, " ").slice(0, 12),
            value: a.sup_deep_gamma_ratio,
            color: "#38bdf8",
          })),
          "Sup/Deep gamma"
        );
        body.replaceChildren(kpis, svg, el("p", { class: "muted small-note" }, [`M3b verdict: ${d.m3b_verdict} · M1–M4 parity max abs err: ${d.m3b_parity_max_err}.`]));
      } else if (active === "s6") {
        const d = cs.s6_biophys_oed;
        if (d.available === false) {
          body.replaceChildren(el("p", { class: "muted small-note" }, ["S6 Biophys-OED 10-seed summary receipt is currently staged on dev and not yet promoted to this branch."]));
          return;
        }
        const kpis = el("div", { class: "kpi-strip" }, [
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["0.5.19 10-Seed Status"]), el("div", { class: "kpi-val" }, [d.passed ? "PASS" : "CHECK"])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["SNR"]), el("div", { class: "kpi-val" }, [`${d.snr_db} dB`])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Perm Nullity ΔMEG / ΔEEG"]), el("div", { class: "kpi-val" }, [`${d.max_abs_delta_meg_T} / ${d.max_abs_delta_eeg_V}`])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Spike Disagreement"]), el("div", { class: "kpi-val" }, [`${(100 * d.unit_spike_disagreement_frac).toFixed(2)}%`])]),
        ]);
        const svg = renderBarSvg(
          "Biophys-OED 10-Seed LM E-rate R² by Domain",
          (d.domains || []).filter((x) => x.lm_e_r2_mean != null).map((x) => ({
            label: x.domain,
            short: x.domain,
            value: x.lm_e_r2_mean,
            color: x.lm_e_r2_mean >= 0 ? "#4ade80" : "#f43f5e",
          })),
          "R²"
        );
        body.replaceChildren(kpis, svg);
      } else if (active === "s7") {
        const d = cs.s7_agsdr;
        const kpis = el("div", { class: "kpi-strip" }, [
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Analytical α* / MSE Red."]), el("div", { class: "kpi-val" }, [`${d.alpha_mse_opt} / ${(100 * d.mse_reduction_frac).toFixed(1)}%`])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["P5e Title Gating"]), el("div", { class: "kpi-val" }, [d.p5e_title_gating_passed ? "PASS" : `FAIL (${d.p5e_passing_candidates}/5)`])]),
          el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Planted Harm B1 Check"]), el("div", { class: "kpi-val" }, [d.p5e_v3_planted_harm_failed_as_required ? "CAUGHT" : "MISS"])]),
        ]);
        const svg = renderBarSvg(
          "AGSDR P5e Track 1 MLP Final Accuracy (mean)",
          (d.p5e_mlp_arms || []).map((a) => ({
            label: a.arm,
            short: a.arm.split("-").slice(0, 2).join("-"),
            value: a.acc_mean,
            color: "#c084fc",
          })),
          "Accuracy"
        );
        body.replaceChildren(kpis, svg, el("p", { class: "muted small-note" }, ["Negative/null P5e Beat-All outcome (0/5 passing candidates) is preserved explicitly without retuning."]));
      } else {
        const d = cs.s8_integrated_jdna;
        if (d.available === false && d.jdna_5c4_available === false) {
          body.replaceChildren(el("p", { class: "muted small-note" }, ["S8 Integrated 10-seed and JDNA Learn 5C-4 summary receipts are currently staged on dev and not yet promoted to this branch."]));
          return;
        }
        const parts = [];
        if (d.available !== false) {
          parts.push(el("div", { class: "kpi-strip" }, [
            el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Max Kirchhoff Err"]), el("div", { class: "kpi-val" }, [`${d.max_kirchhoff_error_nA} nA`])]),
            el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Radial MEG Nullity"]), el("div", { class: "kpi-val" }, [d.radial_meg_nullity_passed ? "PASS" : "CHECK"])]),
            el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["Baseline E / PV Hz"]), el("div", { class: "kpi-val" }, [`${d.baseline_e_hz_mean} / ${d.baseline_pv_hz_mean}`])]),
            ...(d.jdna_5c4_available !== false ? [el("div", { class: "kpi-box" }, [el("div", { class: "kpi-label" }, ["JDNA 5C-4 Peak VRAM"]), el("div", { class: "kpi-val" }, [`${d.jdna_5c4_peak_vram_gb} GiB`])])] : []),
          ]));
        }
        if (d.jdna_5c4_available !== false) {
          parts.push(el("div", { class: "table-wrap" }, [
            el("table", { class: "data" }, [
              el("thead", {}, [el("tr", {}, [el("th", { text: "JDNA Learn 5C-4 Metric" }), el("th", { text: "Value" })])]),
              el("tbody", {}, [
                el("tr", {}, [el("td", { text: "Model ID" }), el("td", {}, [el("code", { text: d.jdna_5c4_model_id })])]),
                el("tr", {}, [el("td", { text: "Benign perplexity (B0 bare)" }), el("td", { text: String(d.jdna_5c4_b0_ppl) })]),
                el("tr", {}, [el("td", { text: "Benign perplexity (N_ctx hook)" }), el("td", { text: String(d.jdna_5c4_n_ctx_ppl) })]),
                el("tr", {}, [el("td", { text: "Relative perplexity shift" }), el("td", { text: `${d.jdna_5c4_rel_change_pct}%` })]),
              ]),
            ]),
          ]));
        }
        body.replaceChildren(...parts);
      }
    }

    host.replaceChildren(tabBar, body);
    renderBody();
  }

  /* ---- Portfolio Page: Ongoing & Completed Work Tracker ---- */
  function mountPortfolioWorkTracker(host, bundle) {
    const pd = bundle.portfolio_dashboard;
    if (!pd || !pd.repo_stats) {
      host.textContent = "Work tracker unavailable.";
      return;
    }
    const counts = pd.repo_stats.todo_status_counts || {};
    const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const total = entries.reduce((acc, [, v]) => acc + v, 0) || 1;
    const palette = { DONE: "#4ade80", OPEN: "#38bdf8", RETIRED: "#8b949e", BLOCKED: "#fb923c", LOCKED: "#c084fc" };

    const barRow = el("div", { class: "stacked-bar" }, entries.map(([k, v]) => {
      const seg = el("div", {
        class: "stacked-seg",
        style: `width:${((100 * v) / total).toFixed(2)}%;background:${palette[k] || "#64748b"}`,
        title: `${k}: ${v}`,
      });
      return seg;
    }));
    const legend = drawLegend(entries.map(([k, v]) => [`${k} (${v})`, palette[k] || "#64748b"]));

    const openRows = pd.open_items_screened || [];
    const filter = el("input", {
      type: "search",
      placeholder: "Filter open items (firewall-screened)...",
      class: "search-input",
      "aria-label": "Filter open items",
    });
    const tbody = el("tbody");

    function renderRows() {
      const q = filter.value.trim().toLowerCase();
      const filtered = openRows.filter((r) => !q || `${r.id} ${r.kind} ${r.summary} ${r.owner}`.toLowerCase().includes(q));
      tbody.replaceChildren(
        ...filtered.map((r) =>
          el("tr", {}, [
            el("td", {}, [el("code", { text: r.id })]),
            el("td", { text: r.kind }),
            el("td", { text: r.summary }),
            el("td", { text: r.owner }),
          ])
        )
      );
    }

    filter.addEventListener("input", renderRows);
    renderRows();

    host.replaceChildren(
      el("p", { class: "small-note" }, [`Total tracked TODO items: ${total} (${pd.repo_stats.todo_live_count} live, ${pd.repo_stats.todo_done_count} closed/retired) · ${openRows.length} open rows in docs/OPEN.md.`]),
      barRow,
      legend,
      el("div", { class: "ctrl-bar", style: "margin-top:12px;" }, [filter]),
      el("div", { class: "table-wrap" }, [
        el("table", { class: "data" }, [
          el("thead", {}, [el("tr", {}, [el("th", { text: "ID" }), el("th", { text: "Kind" }), el("th", { text: "Summary (firewall-screened)" }), el("th", { text: "Owner" })])]),
          tbody,
        ]),
      ])
    );
  }

  const REGISTRY = {
    portfolio_kpis: mountPortfolioKpis,
    portfolio_projects: mountPortfolioProjects,
    portfolio_repro_charts: mountPortfolioReproCharts,
    portfolio_nwb_dandi: mountPortfolioNwbDandi,
    portfolio_cross_series: mountPortfolioCrossSeries,
    portfolio_work_tracker: mountPortfolioWorkTracker,
    dashboard_overview: mountDashboardOverview,
    ecosystem_architecture: mountEcosystemArchitecture,
    propofol_overview: mountPropofolOverview,
    propofol_bandpass: mountPropofolBandpass,
    propofol_xanimal_oed: mountPropofolXAnimalOed,
    propofol_exact_checks: mountPropofolExactChecks,
    lansa_profiles: mountLansaProfiles,
    chen2023_anatomy: mountChen2023,
    network_architecture: mountNetworkArchitecture,
    dipole_explorer: mountDipoleExplorer,
    admittance_explorer: mountAdmittanceExplorer,
    fixation_simulator: mountFixationSim,
    fixation_theory: mountFixationTheory,
  };

  async function initAtlas() {
    setupChrome();
    const widgets = document.querySelectorAll(".atlas-widget[data-widget]");
    if (!widgets.length) return;
    try {
      const resp = await fetch("data/atlas/atlas_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const bundle = await resp.json();
      for (const w of widgets) {
        const key = w.getAttribute("data-widget");
        const fn = REGISTRY[key];
        if (fn) fn(w, bundle);
        else w.textContent = `Unknown widget: ${key}`;
      }
    } catch (err) {
      for (const w of widgets) {
        w.textContent = `Failed to load atlas bundle (${err.message}).`;
      }
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAtlas);
  } else {
    initAtlas();
  }
})();
