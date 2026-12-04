"""
Build the HTML report for the USD/IDR determinants BVAR from saved run outputs.

Reads the run folders that replicate.py writes under ``outputs/`` (baseline v2,
comparison v1, sensitivities A and B, robustness runs), the session research
log, and ``narrative.md`` (the written interpretation, kept next to this
script). Writes ``outputs/report.html`` and ``outputs/research_log.md``.
Runs that are missing are skipped with a note in the report.

Run from the repository root (after replicate.py):
    .venv/bin/python scripts/applications/idr_usd_determinants_bvar/report.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path.insert(0, str(HERE.parent.parent))

import lib  # noqa: E402
from lib.report import VARReport  # noqa: E402

PANEL_LABELS = {
    "us2y": "US 2y yield (pp)", "vix": "VIX (%)", "usd": "Broad USD index (%)",
    "ctot": "Commodity ToT (%)", "gdp": "Real GDP (%)", "cpi": "CPI (%)",
    "bi_rate": "BI rate (pp)", "bond_flow": "Bond inflows (% of GDP)",
    "eq_flow": "Equity inflows (% of GDP)", "cds": "Sovereign CDS (%)",
    "idr": "USD/IDR (%, up = weaker rupiah)", "reserves": "FX reserves (%)",
}
FOREIGN_SHOCKS = ["us_rate", "global_risk", "usd", "commodity_tot",
                  "us_tightening", "us_growth_news"]
# historical-decomposition groups: (label, shocks, colour slot of the validated palette)
HD_GROUPS = [
    ("Broad US dollar", ["usd"], "#257de0"),
    ("Global risk-off", ["global_risk"], "#f47230"),
    ("US 2y yield", ["us_rate"], "#00b894"),
    ("Commodity terms of trade", ["commodity_tot"], "#f2a600"),
    ("Portfolio outflow", ["portfolio_outflow"], "#ee7fac"),
    ("BI policy (rate and FX sales)", ["bi_tightening", "fx_sales"], "#008a17"),
    ("Other domestic", ["domestic_demand", "domestic_supply", "other_domestic_1",
                        "other_domestic_2", "other_domestic_3"], "#6a4ce2"),
]
SHORT = {"bi_tightening": "BI rate", "portfolio_outflow": "Outflow", "domestic_demand": "Demand",
         "domestic_supply": "Supply", "fx_sales": "FX sales", "other_domestic_1": "Other 1",
         "other_domestic_2": "Other 2", "other_domestic_3": "Other 3", "us_rate": "US 2y yield",
         "global_risk": "Risk-off", "usd": "USD", "commodity_tot": "Commodity ToT",
         "us_tightening": "Fed tightening", "us_growth_news": "US growth news",
         "bond_outflow": "Bond outflow", "equity_outflow": "Equity outflow"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

RUNS = {  # key: (folder, label)
    "baseline": ("v2", "Baseline (v2, with CDS)"),
    "v1": ("v1", "v1: no CDS (11 variables)"),
    "sens_a": ("v2_sens_bi_timing", "Fix A: BI shock with a one-quarter lag on GDP and CPI"),
    "sens_b_matched": ("v2_sens_foreign_signs_matched", "Fix B: sign-identified global block (joint posterior, matched draws)"),
    "sens_b": ("v2_sens_foreign_signs", "Fix B, direct joint run (comparison)"),
    "sens_b_fast": ("v2_sens_foreign_signs_globalonly", "Fix B, global block sampled alone (comparison)"),
    "rob_lambda1_0.1": ("v2_rob_lambda1_0.1", "Tighter prior (lambda_1 = 0.1)"),
    "rob_precovid": ("v2_rob_precovid", "Pre-COVID sample (2006Q1-2019Q4)"),
    "rob_lags1": ("v2_rob_lags1", "1 lag"),
    "rob_lags3": ("v2_rob_lags3", "3 lags"),
    "rob_vix_first": ("v2_rob_vix_first", "VIX ordered first in the global block"),
    "rob_split_flows": ("v2_rob_split_flows", "Bond and equity outflow shocks split"),
    "rob_reversed_domestic": ("v2_rob_reversed_domestic", "Domestic shocks in reverse order"),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(folder: str) -> dict | None:
    d = OUT / folder
    if not (d / "irf_bands.json").exists():
        return None
    run = {"dir": d, "irf": lib.IRFContainer.load_snapshot(d / "irf_bands.json")}
    if (d / "research_log.json").exists():
        run["log"] = json.loads((d / "research_log.json").read_text())
    if (d / "irf_draws.npz").exists():
        z = np.load(d / "irf_draws.npz")
        run["draws"] = z["bands"].astype(float)
    for h in (1, 4, 8, 20):
        if (d / f"fevd_draws_h{h}.csv").exists():
            run.setdefault("fevd_draws", {})[h] = pd.read_csv(d / f"fevd_draws_h{h}.csv")
        if (d / f"fevd_h{h}.csv").exists():
            run.setdefault("fevd_mt", {})[h] = pd.read_csv(d / f"fevd_h{h}.csv", index_col=0)
    return run


def cell(irf, var, shock, h) -> str:
    """'median [p16, p84]' for one response, or n/a."""
    if shock not in irf.shock_names or var not in irf.variable_names:
        return "n/a"
    i, j = irf.variable_names.index(var), irf.shock_names.index(shock)
    return f"{irf.median[h, i, j]:+.2f} [{irf.lower_68[h, i, j]:+.2f}, {irf.upper_68[h, i, j]:+.2f}]"


def global_share_draws(draws: np.ndarray, names: list[str], shocks: list[str], var: str, h: int) -> np.ndarray:
    """Per-draw share (%) of var's h-step forecast-error variance due to the global shocks.

    draws: (n_draws, H+1, n_vars, n_shocks) structural IRFs; Lutkepohl convention (h-step error uses IRFs 0..h-1).
    """
    i = names.index(var)
    cum = np.cumsum(draws[:, :h, i, :] ** 2, axis=1)[:, -1, :]
    fi = [shocks.index(s) for s in shocks if s in FOREIGN_SHOCKS]
    return 100 * cum[:, fi].sum(axis=1) / cum.sum(axis=1)


def table_html(header: list[str], rows: list[list[str]], note: str | None = None) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    n = f'<p style="font-size:0.8rem;color:var(--muted);margin-top:0.5rem">{note}</p>' if note else ""
    return f"<table><tr>{th}</tr>{body}</table>{n}"


# ---------------------------------------------------------------------------
# Per-draw policy calculations
# ---------------------------------------------------------------------------

def quantiles(x: np.ndarray) -> np.ndarray:
    return np.percentile(x, [16, 50, 84], axis=0)


def scaled_response(draws, names, shocks, shock, scale_fn) -> np.ndarray:
    """Responses to ``shock`` rescaled per draw: scale_fn(draw_irf) -> factor."""
    j = shocks.index(shock)
    resp = draws[:, :, :, j]
    f = np.array([scale_fn(r, names) for r in resp])
    return resp * f[:, None, None]


def rate_path_scenario(draws, names, shocks, shock="bi_tightening", rise=0.25, quarters=4):
    """BI rate held ``rise`` pp above baseline for ``quarters`` quarters by a sequence
    of BI policy shocks (one per quarter, solved per draw); returns deviations from
    the no-shock path and the shock sizes in standard deviations."""
    j, r = shocks.index(shock), names.index("bi_rate")
    D, H1, n = draws.shape[0], draws.shape[1], draws.shape[2]
    out = np.zeros((D, H1, n))
    sizes = np.zeros((D, quarters))
    for d in range(D):
        R = draws[d, :, r, j]
        e = np.zeros(quarters)
        for t in range(quarters):                       # triangular solve
            e[t] = (rise - sum(R[t - k] * e[k] for k in range(t))) / R[0]
        sizes[d] = e
        for k in range(quarters):
            out[d, k:] += draws[d, : H1 - k, :, j] * e[k]
    return out, sizes


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _layout(fig, title_y: str, height=420):
    fig.update_layout(
        template="none", height=height, margin=dict(l=60, r=20, t=30, b=40),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK),
        legend=dict(orientation="h", y=-0.15, font=dict(color=INK_2)),
        hovermode="x unified", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK_2))
    fig.update_yaxes(title_text=title_y, gridcolor=GRID, zerolinecolor="#999999",
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    return fig


def hd_chart(run_dir: Path) -> tuple[str, pd.DataFrame]:
    data = pd.read_csv(run_dir / "model_data.csv", index_col=0, parse_dates=True)
    det = pd.read_csv(run_dir / "hd_deterministic_plus_initial.csv", index_col=0, parse_dates=True)
    contrib = {}
    for label, shocks, _ in HD_GROUPS:
        parts = [pd.read_csv(run_dir / f"hd_{s}.csv", index_col=0, parse_dates=True)["idr"]
                 for s in shocks if (run_dir / f"hd_{s}.csv").exists()]
        contrib[label] = sum(parts)
    contrib = pd.DataFrame(contrib)
    actual = (data["idr"] - det["idr"]).loc[contrib.index]
    gap = float((contrib.sum(axis=1) - actual).abs().max())
    if gap > 1e-6:
        raise ValueError(f"historical decomposition does not add up (max gap {gap:.2e})")
    q = contrib.index.to_period("Q").astype(str)
    fig = go.Figure()
    for label, _, colour in HD_GROUPS:
        fig.add_trace(go.Bar(x=q, y=contrib[label], name=label, marker_color=colour,
                             marker_line=dict(color="#ffffff", width=1),
                             hovertemplate="%{y:+.1f}"))
    fig.add_trace(go.Scatter(x=q, y=actual, name="USD/IDR vs. its no-shock path", mode="lines",
                             line=dict(color=INK, width=2), hovertemplate="%{y:+.1f}"))
    fig.update_layout(barmode="relative", bargap=0.15)
    _layout(fig, "Percent (100 x log), up = weaker rupiah", height=480)
    out = contrib.copy()
    out["USD/IDR vs. its no-shock path"] = actual
    out.index = q
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True}), out.round(2)


def band_chart(series: dict[str, np.ndarray], title_y: str) -> str:
    """Small multiples: one panel per series (median line, 68% band), each on its own y-scale.

    series maps label -> (3, H+1) quantiles [p16, p50, p84]. One series per panel, so the
    panel title names it and no legend is needed; bands never overlap.
    """
    from plotly.subplots import make_subplots

    colours = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    n = len(series)
    fig = make_subplots(rows=1, cols=n, subplot_titles=list(series), horizontal_spacing=0.07)
    for k, ((label, q), c) in enumerate(zip(series.items(), colours), start=1):
        h = np.arange(q.shape[1])
        rgb = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(go.Scatter(x=np.r_[h, h[::-1]], y=np.r_[q[2], q[0][::-1]], fill="toself",
                                 fillcolor=f"rgba{rgb + (0.18,)}", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=1, col=k)
        fig.add_trace(go.Scatter(
            x=h, y=q[1], name=label, line=dict(color=c, width=2), showlegend=False,
            customdata=np.c_[q[0], q[2]],
            hovertemplate="quarter %{x}: %{y:+.2f} [%{customdata[0]:+.2f}, %{customdata[1]:+.2f}]<extra></extra>"),
            row=1, col=k)
    _layout(fig, "", height=320)
    fig.update_layout(hovermode="closest", margin=dict(l=50, r=20, t=40, b=50))
    fig.update_yaxes(title_text=None, zeroline=True, zerolinewidth=1, rangemode="tozero")
    fig.update_yaxes(title_text=title_y, row=1, col=1)
    fig.update_xaxes(title_text="Quarters after the shock", title_font=dict(color=INK_2, size=11))
    for a in fig.layout.annotations:   # panel titles in text ink, not series colour
        a.font = dict(color=INK, size=13)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    labels = cfg["identification"]["shock_labels"]
    runs = {k: load_run(folder) for k, (folder, _) in RUNS.items()}
    missing = [RUNS[k][1] for k, r in runs.items() if r is None]
    base = runs["baseline"]
    if base is None:
        raise SystemExit("baseline run outputs/v2 not found: run replicate.py first")
    irf = base["irf"]
    V, S = irf.variable_names, irf.shock_names
    H = irf.median.shape[0] - 1
    session = json.loads((OUT / "session_research_log.json").read_text())

    rep = VARReport(cfg["application"]["title"], cfg["application"]["subtitle"], config=cfg)

    # --- specification
    pc = cfg["model"]["prior"]
    rep.add_specification({
        "Model": f"Minnesota BVAR in log-levels, {cfg['model']['lags']} lags, quarterly",
        "Sample": f"2006Q1-2026Q2 (T = {base['log']['T']}, effective {base['log']['T'] - cfg['model']['lags']})",
        "Variables": ", ".join(PANEL_LABELS[v] for v in V),
        "Global block": "US 2y yield, VIX, broad USD index, commodity terms of trade: exogenous to Indonesia (block exogeneity)",
        "Prior": f"lambda_1 = {pc['lambda_1']} (marginal-likelihood optimum), lambda_2 = {pc['lambda_2']}, "
                 f"lambda_3 = {pc['lambda_3']}, sum-of-coefficients and initial-observation priors (mu = delta = 1)",
        "Identification": "Zero and sign restrictions (Arias, Rubio-Ramirez and Waggoner 2018), signs on impact and one quarter; "
                          "domestic shocks have no impact effect on the global block; global block recursive "
                          "(US 2y yield, VIX, USD, commodity ToT)",
        "Draws": f"{base['log']['identification_bands']['n_accepted']} accepted draws with parameter uncertainty "
                 f"(acceptance {100 * base['log']['identification_bands']['acceptance_rate']:.2f}%)",
        "CDS data": "User-supplied quarterly series 2000Q1-2013Q4 spliced with Bank Indonesia's monthly 5-year CDS from 2014-01; "
                    "2026Q2 averages April-May",
    })

    # --- narrative
    narrative = (HERE / "narrative.md")
    rep.add_narrative(narrative.read_text(encoding="utf-8") if narrative.exists()
                      else "Narrative not written yet.")

    # --- key table: rupiah responses
    rows = []
    for s in S:
        rows.append([labels.get(s, s)] + [cell(irf, "idr", s, h) for h in (0, 1, 4, 8, 20)])
    rep.sections.append(("What moves the rupiah: USD/IDR response to each shock (%)", table_html(
        ["Shock (one standard deviation)", "Impact", "1 quarter", "4 quarters", "8 quarters", "20 quarters"], rows,
        "Median and 68% band across accepted draws. Positive = weaker rupiah. Global-shock impact bands have zero width "
        "because the model holds the error covariance fixed when drawing parameters, so impact uncertainty for those "
        "shocks is understated.")))

    # --- variance decomposition from draws
    F = base["fevd_draws"]
    rows = []
    for v in ["idr", "cds", "bond_flow", "bi_rate", "reserves"]:
        for h in (1, 4, 20):
            g = F[h][F[h].variable == v].set_index("shock")
            tot = global_share_draws(base["draws"], V, S, v, h)
            foreign = (f"{np.median(tot):.0f} <span style='color:var(--muted)'>"
                       f"[{np.percentile(tot, 16):.0f}-{np.percentile(tot, 84):.0f}]</span>")
            rows.append([PANEL_LABELS[v] if h == 1 else "", str(h), foreign]
                        + [f"{g.loc[s, 'median']:.0f} <span style='color:var(--muted)'>[{g.loc[s, 'p16']:.0f}-{g.loc[s, 'p84']:.0f}]</span>"
                           for s in S])
    rep.sections.append(("How much each shock explains: forecast-error variance shares (%)", table_html(
        ["Variable", "Quarters", "All global"] + [SHORT.get(s, s) for s in S], rows,
        "Median [16th-84th percentile] across accepted draws; 'All global' is the total global share computed draw by draw "
        "(a sum of the individual medians would differ). The total for global shocks and each global shock's "
        "share are pinned down by the identification; how the domestic remainder splits across domestic shocks is "
        "not (each domestic share ranges from under 1% to 15-20%), and those medians mostly reflect the sampler's "
        "uniform prior over rotations.")))

    # --- IRFs
    pl = [PANEL_LABELS[v] for v in V]
    rep.add_irf(irf.median, irf.lower_68, irf.upper_68, irf.lower_90, irf.upper_90,
                pl, [labels.get(s, s) for s in S],
                section_title="Impulse responses, baseline (one-standard-deviation shocks; 68% and 90% bands)")

    # --- historical decomposition
    hd_html, hd_tab = hd_chart(base["dir"])
    rep.sections.append(("Historical decomposition of USD/IDR", hd_html
        + "<p style='font-size:0.8rem;color:var(--muted)'>Contribution of each shock group to USD/IDR relative to "
          "the path implied by initial conditions and the constant, at the median-target rotation. The global groups "
          "are pinned down by the identification; the split among domestic groups is one admissible rotation.</p>"
        + "<details><summary>Data table</summary>" + hd_tab.to_html(classes="hd", float_format=lambda x: f"{x:+.2f}") + "</details>"))

    # --- policy levers
    lever_html = ""
    for key, title in [("baseline", "Baseline identification"), ("sens_a", "Fix A: one-quarter lag on GDP and CPI")]:
        r = runs.get(key)
        if r is None or "draws" not in r:
            lever_html += f"<p><em>{title}: draws not available.</em></p>"
            continue
        names, shocks = r["irf"].variable_names, r["irf"].shock_names
        hike = scaled_response(r["draws"], names, shocks, "bi_tightening",
                               lambda x, nm: 0.25 / x[0, nm.index("bi_rate")])
        series = {PANEL_LABELS[v]: quantiles(hike[:, :, names.index(v)]) for v in ["idr", "gdp", "cpi"]}
        lever_html += f"<h3>A 25 bp BI rate surprise: {title}</h3>" + band_chart(series, "Percent")
        imp0 = r["draws"][:, 0, names.index("bi_rate"), shocks.index("bi_tightening")]
        lever_html += (f"<p style='font-size:0.8rem;color:var(--muted)'>Each draw rescaled so the policy rate rises 25 bp on impact. "
                       f"A one-standard-deviation BI shock moves the rate by {100 * np.median(imp0):.0f} bp at the median "
                       f"(16th-84th: {100 * np.percentile(imp0, 16):.0f}-{100 * np.percentile(imp0, 84):.0f} bp); draws with "
                       f"small impact effects produce the wide bands.</p>")
        path, sizes = rate_path_scenario(r["draws"], names, shocks)
        series = {PANEL_LABELS[v]: quantiles(path[:, :, names.index(v)]) for v in ["idr", "gdp", "cpi", "bi_rate"]}
        lever_html += f"<h3>BI rate held 25 bp higher for four quarters: {title}</h3>" + band_chart(series, "Deviation from no-change path")
        lever_html += (f"<p style='font-size:0.8rem;color:var(--muted)'>Delivered by a sequence of BI policy shocks; the "
                       f"first-quarter shock is {np.median(np.abs(sizes[:, 0])):.1f} standard deviations at the median. "
                       f"Paths needing shocks well above 2 standard deviations are not 'modest' policy interventions "
                       f"(Leeper and Zha 2003): private behaviour may then change in ways the model does not capture.</p>")
    r = runs["baseline"]
    if "draws" in r:
        names, shocks = r["irf"].variable_names, r["irf"].shock_names
        out = scaled_response(r["draws"], names, shocks, "portfolio_outflow",
                              lambda x, nm: 1.0 / -(x[0, nm.index("bond_flow")] + x[0, nm.index("eq_flow")]))
        series = {PANEL_LABELS[v]: quantiles(out[:, :, names.index(v)]) for v in ["idr", "reserves", "bi_rate"]}
        lever_html += "<h3>How BI leans against a portfolio outflow of 1% of quarterly GDP</h3>" + band_chart(series, "Percent / pp")
        fx = scaled_response(r["draws"], names, shocks, "fx_sales",
                             lambda x, nm: 1.0 / -x[0, nm.index("reserves")])
        series = {PANEL_LABELS[v]: quantiles(fx[:, :, names.index(v)]) for v in ["idr", "reserves"]}
        lever_html += ("<h3>BI FX sales of 1% of reserves (indicative: the rupiah's direction is imposed)</h3>"
                       + band_chart(series, "Percent"))
    rep.sections.append(("Policy levers", lever_html))

    # --- sensitivities A and B
    def overlay(base_run, base_shock, alt_run, alt_shock, legend, variables=None):
        b, a = base_run["irf"], alt_run["irf"]
        variables = variables or V
        vi = [b.variable_names.index(v) for v in variables]
        vj = [a.variable_names.index(v) for v in variables]
        bi = b.median[:, vi][:, :, [b.shock_names.index(base_shock)]]
        ai = a.median[:, vj][:, :, [a.shock_names.index(alt_shock)]]
        rep.add_robustness(bi, ai, legend, [PANEL_LABELS[v] for v in variables])
    if runs["sens_a"] is not None:
        # domestic variables only: block exogeneity keeps the global block at zero (up to 1e-5 noise)
        overlay(base, "bi_tightening", runs["sens_a"], "bi_tightening",
                ("Baseline BI tightening", "Fix A: no same-quarter effect on GDP and CPI"),
                [v for v in V if v not in ("us2y", "vix", "usd", "ctot")])
        rep.sections[-1] = ("Fix A: BI tightening with a one-quarter lag (median responses)", rep.sections[-1][1])
    bmatch = runs["sens_b_matched"]   # joint posterior, built from the baseline draws (run_fixb_matched)
    if bmatch is not None:
        for alt, txt in [("us_tightening", "Fed tightening"), ("us_growth_news", "US growth news")]:
            overlay(base, "us_rate", bmatch, alt, ("Baseline US 2y yield shock", f"Fix B: {txt}"))
            rep.sections[-1] = (f"Fix B: baseline US yield shock vs. {txt} (median responses)", rep.sections[-1][1])

    # --- robustness table
    rows = []
    for key, (folder, label) in RUNS.items():
        r = runs[key]
        if r is None:
            continue
        ir = r["irf"]
        outflow = "portfolio_outflow" if "portfolio_outflow" in ir.shock_names else "bond_outflow"
        fshare = []
        for h in (4, 20):
            fm = r.get("fevd_mt", {}).get(h)
            fshare.append(f"{100 * fm.loc['idr', [s for s in fm.columns if s in FOREIGN_SHOCKS]].sum():.0f}"
                          if fm is not None else "n/a")
        n_acc = (r.get("log", {}).get("identification_bands", {}).get("n_accepted")
                 or ir.metadata.get("n_accepted", "n/a"))
        dom = [cell(ir, "idr", outflow, 1), cell(ir, "idr", "bi_tightening", 4), cell(ir, "idr", "fx_sales", 1)]
        if key == "sens_b_fast":   # domestic shocks are not identified when the global block is sampled alone
            dom = ["not identified"] * 3
        rows.append([label, str(n_acc), cell(ir, "idr", "usd", 1), cell(ir, "idr", "global_risk", 1),
                     cell(ir, "idr", "commodity_tot", 1)] + dom + fshare)
    rep.sections.append(("Robustness: USD/IDR responses across specifications", table_html(
        ["Run", "Draws", "USD (1q)", "Global risk (1q)", "Commodity ToT (1q)", "Portfolio outflow (1q)",
         "BI tightening (4q)", "FX sales (1q)", "Global share 4q (%)", "Global share 20q (%)"], rows,
        "USD/IDR response in %, median [68% band], one-standard-deviation shocks. 'Portfolio outflow' is the bond "
        "outflow shock in the split-flows run. Global shares are at point parameters. In fix B there is no separate "
        "dollar shock and the global-risk shock is defined differently. The fix B row is built from the baseline's "
        "accepted draws, which keeps the joint posterior's weighting of parameter draws; the direct joint run (83 draws) "
        "and the global block sampled alone are shown for comparison. Robustness runs use 500 draws."
        + (f" Not available: {'; '.join(missing)}." if missing else ""))))

    # --- diagnostics and log
    rep.add_diagnostics(diagnostics_table_input(base["log"]["diagnostics"]), V)
    rep.add_research_log({"session": session, "baseline_run": base["log"]})
    rep.save(OUT / "report.html")
    write_research_log_md(session, OUT / "research_log.md")
    print(f"Wrote {(OUT / 'report.html').relative_to(HERE.parent.parent.parent)}"
          f"{' (missing runs: ' + ', '.join(missing) + ')' if missing else ''}")
    return 0


def diagnostics_table_input(d: dict) -> dict:
    """Map ``DiagnosticReport.to_log_dict()`` output to the {per_equation, system}
    layout ``VARReport.add_diagnostics`` reads (as lib.report's own adapter does
    for a live DiagnosticReport)."""
    per_eq = {}
    for v, r in d["residuals"].items():
        per_eq[v] = {
            "ljung_box": {lag: {"p_value": float(x["p_value"])} for lag, x in (r.get("ljung_box") or {}).items()},
            "jarque_bera": {"p_value": float(r["jarque_bera_pvalue"])},
            "arch_lm": {"p_value": float(r["arch_pvalue"])},
        }
    st = d["stability"]
    return {"per_equation": per_eq,
            "system": {"stability": {"max_eigenvalue_modulus": float(st["max_eigenvalue_modulus"]),
                                     "note": str(st.get("status", ""))}}}


def write_research_log_md(session: dict, path: Path) -> None:
    lines = ["# Research log: USD/IDR determinants BVAR", ""]
    lines += ["## Versions", ""]
    for v in session.get("version_history", []):
        lines.append(f"- **{v['version']}** ({v.get('created', '')}): {v.get('status', '')}"
                     + (f"; {v['change']}" if v.get("change") else ""))
    lines += ["", "## Decisions by stage", ""]
    for e in session["entries"]:
        lines.append(f"### {e['stage']} (iteration {e.get('iteration', 1)}, {e['timestamp']})")
        lines.append("")
        lines.append(f"- Inputs: {e.get('inputs', '')}")
        lines.append(f"- Outputs: {e.get('outputs', '')}")
        for d in e.get("decisions", []):
            ok = "confirmed by user" if d.get("human_confirmed") else "not separately confirmed"
            lines.append(f"- Decision: {d['description']} (source: {d.get('knowledge_source')}; {ok}). "
                         f"Rationale: {d.get('rationale', '')}")
        for f in e.get("flags", []):
            lines.append(f"- Flag: {f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
