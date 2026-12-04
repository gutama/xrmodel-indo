"""
Figures, tables and in-text numbers for the working paper (paper.tex).

Reads the saved runs in ../outputs/ (written by replicate.py and run_sensitivities.py)
and writes
  figures/*.pdf      vector figures
  tables/*.tex       booktabs table bodies, \\input by paper.tex
  numbers.tex        \\newcommand macros for numbers quoted in the text

Every number in the paper's text, tables and figures comes from here, so a rerun
of the model followed by this script and latexmk rebuilds the paper consistently.

Run from the repository root:
    python scripts/applications/idr_usd_determinants_bvar/paper/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ROOT = APP.parent.parent.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent.parent))
import lib  # noqa: E402
import report as R  # noqa: E402  (reuses the report's loaders and per-draw helpers)

OUT = APP / "outputs"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# validated categorical palette (fixed order), text inks and grid
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#555555", "#dddddd"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.bbox": "tight",
})
EPISODES = [("2008-07-01", "2009-03-31"), ("2013-04-01", "2013-12-31"), ("2020-01-01", "2020-06-30")]

NUM: dict[str, str] = {}   # macro name -> text


def num(name: str, value: float, fmt: str = "{:.1f}") -> str:
    """Register a number for numbers.tex as \\<name> (signed; minus typeset with
    \\textminus) and \\<name>Abs (magnitude, for prose that states the direction
    in words, e.g. "reserves fall by ...")."""
    s = fmt.format(value).replace("-", "\\textminus ")
    NUM[name] = s
    NUM[name + "Abs"] = fmt.format(abs(value))
    return s


def q(x: np.ndarray, axis=0) -> np.ndarray:
    """[p16, p50, p84] along axis 0 of the draws."""
    return np.percentile(x, [16, 50, 84], axis=axis)


def fmt_cell(med: float, lo: float, hi: float, d: int = 2) -> tuple[str, str]:
    f = f"{{:+.{d}f}}"
    m = lambda v: f.format(v).replace("-", "\\textminus ")  # noqa: E731
    return m(med), f"[{m(lo)}, {m(hi)}]"


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def band_axes(ax, h, qq, colour, label=None, lw=1.6, alpha=0.18):
    """Median line with a 68% band; qq = [p16, p50, p84] arrays over horizons."""
    ax.fill_between(h, qq[0], qq[2], color=colour, alpha=alpha, linewidth=0)
    ax.plot(h, qq[1], color=colour, lw=lw, label=label)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, h[-1])
    ax.set_xticks([0, 4, 8, 12, 16, 20])


# ---------------------------------------------------------------------------
# Load runs
# ---------------------------------------------------------------------------
runs = {k: R.load_run(folder) for k, (folder, _) in R.RUNS.items()}
# Fix B as reported: matched to the baseline's accepted draws (run_sensitivities.run_fixb_matched)
runs["sens_b_matched"] = R.load_run("v2_sens_foreign_signs_matched")
if runs["sens_b_matched"] is None:
    raise SystemExit("missing outputs/v2_sens_foreign_signs_matched: run run_sensitivities.py --only sens_foreign_signs_matched")
base = runs["baseline"]
irf = base["irf"]
V, S = list(irf.variable_names), list(irf.shock_names)
H = irf.median.shape[0] - 1
h = np.arange(H + 1)
D = base["draws"]                               # (n_draws, H+1, n_vars, n_shocks)
LAB = {"usd": "Broad US dollar", "global_risk": "Global risk-off", "us_rate": "US 2-year yield",
       "commodity_tot": "Commodity terms of trade", "portfolio_outflow": "Portfolio outflow",
       "fx_sales": "BI FX sales", "bi_tightening": "BI rate tightening", "domestic_demand": "Domestic demand",
       "domestic_supply": "Domestic supply", "other_domestic_1": "Other domestic 1",
       "other_domestic_2": "Other domestic 2", "other_domestic_3": "Other domestic 3",
       "us_tightening": "Fed tightening", "us_growth_news": "US growth news"}
I = {v: V.index(v) for v in V}
J = {s: S.index(s) for s in S}
NUM["NDraws"] = str(D.shape[0])
NUM["TObs"] = str(base["log"]["T"])
NUM["TEff"] = str(base["log"]["T"] - 2)
acc = base["log"]["identification_bands"]
num("AcceptPct", 100 * acc["n_accepted"] / acc["n_attempted"], "{:.2f}")

# ---------------------------------------------------------------------------
# Figure 1: data
# ---------------------------------------------------------------------------
panel = pd.read_csv(ROOT / "data" / "staging" / "idr" / "quarterly_panel.csv", index_col=0, parse_dates=True)
panel = panel.loc["2006-03-01":"2026-06-01"]
md = pd.read_csv(base["dir"] / "model_data.csv", index_col=0, parse_dates=True)
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2))
series = [
    ("(a) Rupiah per US dollar", [(panel["idr_usd"], PAL[0], None)]),
    ("(b) Broad dollar index (Jan 2006 = 100)", [(panel["usd_broad"], PAL[0], None)]),
    ("(c) VIX", [(panel["vix"], PAL[0], None)]),
    ("(d) Portfolio inflows (% of quarterly GDP)", [(md["bond_flow"], PAL[0], "Debt"), (md["eq_flow"], PAL[1], "Equity")]),
    ("(e) BI policy rate, spliced (%)", [(md["bi_rate"], PAL[0], None)]),
    ("(f) FX reserves (US$ billion)", [(panel["reserves"] / 1e3, PAL[0], None)]),
]
for ax, (title, lines) in zip(axs.flat, series):
    for a, b in EPISODES:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#000000", alpha=0.07, lw=0)
    for s, c, lab in lines:
        ax.plot(s.index, s.values, color=c, lw=1.2, label=lab)
    ax.set_title(title, loc="left")
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
axs[1, 0].axhline(0, color=INK2, lw=0.6)
axs[1, 0].legend(frameon=False, loc="lower left", ncol=2)
fig.tight_layout()
save(fig, "fig1_data")

# ---------------------------------------------------------------------------
# Figure 2: rupiah responses to each shock (baseline)
# ---------------------------------------------------------------------------
fig_shocks = ["usd", "global_risk", "us_rate", "commodity_tot",
              "portfolio_outflow", "fx_sales", "bi_tightening", "domestic_demand"]
fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
i = I["idr"]
for ax, s in zip(axs.flat, fig_shocks):
    j = J[s]
    ax.fill_between(h, irf.lower_90[:, i, j], irf.upper_90[:, i, j], color=PAL[0], alpha=0.12, lw=0)
    ax.fill_between(h, irf.lower_68[:, i, j], irf.upper_68[:, i, j], color=PAL[0], alpha=0.25, lw=0)
    ax.plot(h, irf.median[:, i, j], color=PAL[0])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, H)
    ax.set_xticks([0, 4, 8, 12, 16, 20])
    ax.set_title(LAB[s] + (" (indicative)" if s == "fx_sales" else ""), loc="left")
for ax in axs[:, 0]:
    ax.set_ylabel("USD/IDR, %")
for ax in axs[1]:
    ax.set_xlabel("Quarters after the shock")
fig.tight_layout()
save(fig, "fig2_irf_idr")

# ---------------------------------------------------------------------------
# Table: rupiah responses (baseline), median and 68% band
# ---------------------------------------------------------------------------
order = ["usd", "global_risk", "us_rate", "commodity_tot", "portfolio_outflow", "fx_sales",
         "bi_tightening", "domestic_demand", "domestic_supply"]
rows = []
for s in order:
    j = J[s]
    cells = [fmt_cell(irf.median[k, i, j], irf.lower_68[k, i, j], irf.upper_68[k, i, j]) for k in (0, 1, 4, 8, 20)]
    rows.append(f"{LAB[s]} & " + " & ".join(c[0] for c in cells) + r" \\")
    rows.append(r"\footnotesize & " + " & ".join(r"\footnotesize " + c[1] for c in cells) + r" \\[2pt]")
    if s == "commodity_tot":
        rows.append(r"\midrule")
(TAB / "tab_irf_idr.tex").write_text("\n".join(rows) + "\n")

# impact sizes of the global shocks on their own variables (one s.d.)
num("UsdShockSize", irf.median[0, I["usd"], J["usd"]])
num("VixShockSize", irf.median[0, I["vix"], J["global_risk"]], "{:.0f}")
num("UstShockSize", 100 * irf.median[0, I["us2y"], J["us_rate"]], "{:.0f}")
num("IdrUsdImpact", irf.median[0, i, J["usd"]], "{:.2f}")
num("IdrUsdOne", irf.median[1, i, J["usd"]], "{:.2f}")
num("IdrUsdTwenty", irf.median[20, i, J["usd"]], "{:.2f}")
num("IdrRiskImpact", irf.median[0, i, J["global_risk"]], "{:.2f}")
num("IdrRiskOne", irf.median[1, i, J["global_risk"]], "{:.2f}")
num("IdrRiskFour", irf.median[4, i, J["global_risk"]], "{:.2f}")
num("IdrCtotOne", irf.median[1, i, J["commodity_tot"]], "{:.2f}")
num("IdrUstImpact", irf.median[0, i, J["us_rate"]], "{:.2f}")
num("GdpUstImpact", irf.median[0, I["gdp"], J["us_rate"]], "{:.2f}")
num("CdsUstImpact", irf.median[0, I["cds"], J["us_rate"]], "{:.1f}")
num("BondRiskImpact", irf.median[0, I["bond_flow"], J["global_risk"]], "{:.2f}")
num("CdsRiskImpact", irf.median[0, I["cds"], J["global_risk"]], "{:.0f}")
num("ResRiskImpact", irf.median[0, I["reserves"], J["global_risk"]], "{:.1f}")
num("ResRiskOne", irf.median[1, I["reserves"], J["global_risk"]], "{:.1f}")
num("ResUsdOne", irf.median[1, I["reserves"], J["usd"]], "{:.1f}")
num("ResCtotOne", irf.median[1, I["reserves"], J["commodity_tot"]], "{:.1f}")
num("CdsUsdImpact", irf.median[0, I["cds"], J["usd"]], "{:.0f}")
num("IdrOutImpact", irf.median[0, i, J["portfolio_outflow"]], "{:.2f}")
num("IdrOutOne", irf.median[1, i, J["portfolio_outflow"]], "{:.2f}")
num("IdrFxsImpact", irf.median[0, i, J["fx_sales"]], "{:.2f}")
num("BiShockSize", 100 * irf.median[0, I["bi_rate"], J["bi_tightening"]], "{:.0f}")
num("GdpBiImpact", irf.median[0, I["gdp"], J["bi_tightening"]], "{:.2f}")
num("CpiBiImpact", irf.median[0, I["cpi"], J["bi_tightening"]], "{:.2f}")

# ---------------------------------------------------------------------------
# Variance decomposition from the draws (rupiah and CDS)
# ---------------------------------------------------------------------------
cum = np.cumsum(D ** 2, axis=1)
share = {hh: 100 * cum[:, hh - 1] / cum[:, hh - 1].sum(axis=2, keepdims=True) for hh in (1, 4, 8, 20)}
GLOBAL = ["usd", "global_risk", "us_rate", "commodity_tot"]
OTHER = ["other_domestic_1", "other_domestic_2", "other_domestic_3"]


def fevd_rows(var: str, groups: list[tuple[str, list[str]]]) -> list[str]:
    out = []
    for label, shocks in groups:
        if label == "rule":
            out.append(r"\midrule")
            continue
        vals = [share[hh][:, I[var], [J[s] for s in shocks]].sum(axis=1) for hh in (1, 4, 8, 20)]
        cells = [f"{np.median(x):.0f} \\,[{np.percentile(x, 16):.0f}, {np.percentile(x, 84):.0f}]" for x in vals]
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    return out


groups = [(r"\textit{All global shocks}", GLOBAL)] + [(r"\quad " + LAB[s], [s]) for s in GLOBAL] + [("rule", [])] + \
    [(LAB[s], [s]) for s in ["portfolio_outflow", "bi_tightening", "fx_sales", "domestic_demand", "domestic_supply"]] + \
    [("Other domestic (three shocks)", OTHER)]
rows = [r"\multicolumn{5}{l}{\textit{Panel A. USD/IDR}} \\"] + fevd_rows("idr", groups)
rows += [r"\midrule", r"\multicolumn{5}{l}{\textit{Panel B. Sovereign CDS spread}} \\"]
rows += fevd_rows("cds", [(r"\textit{All global shocks}", GLOBAL)] + [(r"\quad " + LAB[s], [s]) for s in GLOBAL]
                  + [("Portfolio outflow", ["portfolio_outflow"])])
(TAB / "tab_fevd.tex").write_text("\n".join(rows) + "\n")
g = {hh: share[hh][:, i, [J[s] for s in GLOBAL]].sum(axis=1) for hh in (1, 4, 8, 20)}
for hh, name in [(1, "One"), (4, "Four"), (20, "Twenty")]:
    num(f"GlobalShare{name}", np.median(g[hh]), "{:.0f}")
    num(f"UsdShare{name}", np.median(share[hh][:, i, J["usd"]]), "{:.0f}")
    num(f"RiskShare{name}", np.median(share[hh][:, i, J["global_risk"]]), "{:.0f}")
    num(f"OutShare{name}", np.median(share[hh][:, i, J["portfolio_outflow"]]), "{:.0f}")
    num(f"CdsGlobalShare{name}", np.median(share[hh][:, I["cds"], [J[s] for s in GLOBAL]].sum(axis=1)), "{:.0f}")
    num(f"CdsRiskShare{name}", np.median(share[hh][:, I["cds"], J["global_risk"]]), "{:.0f}")
num("GlobalShareTwentyLo", np.percentile(g[20], 16), "{:.0f}")
num("GlobalShareTwentyHi", np.percentile(g[20], 84), "{:.0f}")
dom_hi = max(np.percentile(share[hh][:, i, J[s]], 84) for hh in (1, 4, 8, 20)
             for s in ["portfolio_outflow", "bi_tightening", "fx_sales", "domestic_demand", "domestic_supply"] + OTHER)
num("DomShareMaxHi", dom_hi, "{:.0f}")

# ---------------------------------------------------------------------------
# Figure 4: historical decomposition of USD/IDR
# ---------------------------------------------------------------------------
data = pd.read_csv(base["dir"] / "model_data.csv", index_col=0, parse_dates=True)
det = pd.read_csv(base["dir"] / "hd_deterministic_plus_initial.csv", index_col=0, parse_dates=True)
contrib = {}
for label, shocks, _ in R.HD_GROUPS:
    contrib[label] = sum(pd.read_csv(base["dir"] / f"hd_{s}.csv", index_col=0, parse_dates=True)["idr"] for s in shocks)
cdf = pd.DataFrame(contrib)
actual = (data["idr"] - det["idr"]).reindex(cdf.index)
assert np.allclose(cdf.sum(axis=1), actual, atol=1e-6), "HD contributions do not add up"
fig, ax = plt.subplots(figsize=(7.0, 3.3))
x = np.arange(len(cdf))
pos = np.zeros(len(cdf)); neg = np.zeros(len(cdf))
for (label, _, colour) in R.HD_GROUPS:
    v = cdf[label].values
    bottom = np.where(v >= 0, pos, neg)
    ax.bar(x, v, bottom=bottom, width=0.8, color=colour, label=label, linewidth=0)
    pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
ax.plot(x, actual.values, color=INK, lw=1.4, label="USD/IDR relative to its no-shock path")
ax.axhline(0, color=INK2, lw=0.6)
years = [k for k, d in enumerate(cdf.index) if d.month == 3 and d.year % 2 == 0]
ax.set_xticks(years, [cdf.index[k].year for k in years])
ax.set_xlim(-1, len(cdf))
ax.set_ylabel("100 × log points (up = weaker rupiah)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
fig.tight_layout()
save(fig, "fig4_hd")


def episode(a: str, b: str) -> dict[str, float]:
    ta, tb = pd.Timestamp(a), pd.Timestamp(b)
    out = {lab: cdf.loc[tb, lab] - cdf.loc[ta, lab] for lab in cdf}
    out["explained"] = actual[tb] - actual[ta]
    out["total"] = data.loc[tb, "idr"] - data.loc[ta, "idr"]
    return out


EP = {"Gfc": ("2008-06-01", "2008-12-01"), "Taper": ("2013-03-01", "2013-12-01"),
      "Slide": ("2014-12-01", "2015-09-01"), "Covid": ("2019-12-01", "2020-06-01"),
      "Late": ("2025-06-01", "2026-06-01")}
for key, (a, b) in EP.items():
    e = episode(a, b)
    num(f"Ep{key}Total", e["total"])
    num(f"Ep{key}Explained", e["explained"])
    num(f"Ep{key}Usd", e["Broad US dollar"])
    num(f"Ep{key}Risk", e["Global risk-off"])
    num(f"Ep{key}Ust", e["US 2y yield"])
    num(f"Ep{key}Ctot", e["Commodity terms of trade"])
    num(f"Ep{key}Out", e["Portfolio outflow"])
    num(f"Ep{key}Bi", e["BI policy (rate and FX sales)"])
    num(f"Ep{key}Oth", e["Other domestic"])

# ---------------------------------------------------------------------------
# Policy levers, per draw (baseline and fix A)
# ---------------------------------------------------------------------------
lever = {}
for key in ("baseline", "sens_a"):
    r = runs[key]
    names, shocks = list(r["irf"].variable_names), list(r["irf"].shock_names)
    hike = R.scaled_response(r["draws"], names, shocks, "bi_tightening",
                             lambda x, nm: 0.25 / x[0, nm.index("bi_rate")])
    imp = 100 * r["draws"][:, 0, names.index("bi_rate"), shocks.index("bi_tightening")]
    path, sizes = R.rate_path_scenario(r["draws"], names, shocks)
    lever[key] = dict(names=names, hike=hike, imp=imp, path=path, sizes=sizes)

fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True, sharey="col")
for row, (key, title) in enumerate([("baseline", "Baseline"), ("sens_a", "Fix A")]):
    L = lever[key]
    for col, (v, vl) in enumerate([("idr", "USD/IDR, %"), ("gdp", "Real GDP, %"), ("cpi", "CPI, %")]):
        ax = axs[row, col]
        band_axes(ax, h, q(L["hike"][:, :, L["names"].index(v)]), PAL[0])
        ax.set_title(f"{title}: {vl}", loc="left")
for ax in axs[1]:
    ax.set_xlabel("Quarters after the hike")
fig.tight_layout()
save(fig, "fig5_bi_hike")

rows = []
for key, title in [("baseline", "Baseline identification"), ("sens_a", "Fix A: no same-quarter effect on GDP and CPI")]:
    L = lever[key]; nm = L["names"]
    gdp_trough = L["hike"][:, :, nm.index("gdp")].min(axis=1)
    cpi4 = L["hike"][:, 4, nm.index("cpi")]
    idr1 = L["hike"][:, 1, nm.index("idr")]
    idr4 = L["hike"][:, 4, nm.index("idr")]
    size0 = np.abs(L["sizes"][:, 0])
    cells = [
        f"{np.median(L['imp']):.0f} \\,[{np.percentile(L['imp'], 16):.0f}, {np.percentile(L['imp'], 84):.0f}]",
        *[" ".join(fmt_cell(np.median(x), np.percentile(x, 16), np.percentile(x, 84))) for x in (gdp_trough, cpi4, idr1, idr4)],
        f"{np.median(size0):.1f} \\,[{np.percentile(size0, 16):.1f}, {np.percentile(size0, 84):.1f}]",
    ]
    rows.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{title}}}}} \\\\")
    labels = ["BI rate response to a one-s.d. shock (bp)", "Real GDP, trough (\\%)", "CPI after four quarters (\\%)",
              "USD/IDR after one quarter (\\%)", "USD/IDR after four quarters (\\%)",
              "First-quarter shock needed to hold the rate 25 bp higher for a year (s.d.)"]
    rows += [f"\\quad {lab} & {c} \\\\" for lab, c in zip(labels, cells)]
    tag = "Base" if key == "baseline" else "FixA"
    num(f"BiImp{tag}", np.median(L["imp"]), "{:.0f}")
    num(f"GdpTrough{tag}", np.median(gdp_trough), "{:.2f}")
    num(f"GdpTrough{tag}Lo", np.percentile(gdp_trough, 16), "{:.2f}")
    num(f"GdpTrough{tag}Hi", np.percentile(gdp_trough, 84), "{:.2f}")
    num(f"CpiFour{tag}", np.median(cpi4), "{:.2f}")
    num(f"IdrHikeOne{tag}", np.median(idr1), "{:.2f}")
    num(f"IdrHikeFour{tag}", np.median(idr4), "{:.2f}")
    num(f"IdrHikeOne{tag}Lo", np.percentile(idr1, 16), "{:.1f}")
    num(f"IdrHikeOne{tag}Hi", np.percentile(idr1, 84), "{:.1f}")
    num(f"Modest{tag}", np.median(size0), "{:.1f}")
    num(f"Modest{tag}Hi", np.percentile(size0, 84), "{:.1f}")
    if key == "baseline":
        rows.append(r"\midrule")
(TAB / "tab_bi_hike.tex").write_text("\n".join(rows) + "\n")
num("GdpPerHundredBase", 4 * float(NUM["GdpTroughBase"].replace("\\textminus ", "-")), "{:.1f}")

# outflow of 1% of GDP and FX sales of 1% of reserves (baseline draws)
names = V
out = R.scaled_response(D, names, S, "portfolio_outflow",
                        lambda x, nm: 1.0 / -(x[0, nm.index("bond_flow")] + x[0, nm.index("eq_flow")]))
fx = R.scaled_response(D, names, S, "fx_sales", lambda x, nm: 1.0 / -x[0, nm.index("reserves")])
fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True)
for col, (v, vl) in enumerate([("idr", "USD/IDR, %"), ("reserves", "FX reserves, %"), ("bi_rate", "BI rate, pp")]):
    band_axes(axs[0, col], h, q(out[:, :, I[v]]), PAL[0])
    axs[0, col].set_title(vl, loc="left")
    band_axes(axs[1, col], h, q(fx[:, :, I[v]]), PAL[1])
    axs[1, col].set_title(vl, loc="left")
for ax in axs[1]:
    ax.set_xlabel("Quarters after the shock")
axs[0, 0].set_ylabel("Outflow of 1% of GDP")
axs[1, 0].set_ylabel("FX sales of 1% of reserves")
fig.tight_layout()
save(fig, "fig6_outflow_fx")
for name, x in [("OutIdrImpact", out[:, 0, i]), ("OutIdrOne", out[:, 1, i]), ("OutResOne", out[:, 1, I["reserves"]]),
                ("OutResFour", out[:, 4, I["reserves"]]), ("OutBiOne", 100 * out[:, 1, I["bi_rate"]]),
                ("FxIdrImpact", fx[:, 0, i]), ("FxIdrOne", fx[:, 1, i])]:
    f = "{:.0f}" if name.startswith("OutBi") else "{:.2f}"   # basis points as integers
    num(name, np.median(x), f)
    num(name + "Lo", np.percentile(x, 16), f)
    num(name + "Hi", np.percentile(x, 84), f)
num("OutBondShare", 100 * np.median(-D[:, 0, I["bond_flow"], J["portfolio_outflow"]]
                                  / -(D[:, 0, I["bond_flow"], J["portfolio_outflow"]] + D[:, 0, I["eq_flow"], J["portfolio_outflow"]])), "{:.0f}")

# ---------------------------------------------------------------------------
# Figure 3: fix B, Fed tightening vs US growth news (joint posterior, matched draws)
# ---------------------------------------------------------------------------
b = runs["sens_b_matched"]["irf"]
bV, bS = list(b.variable_names), list(b.shock_names)
fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True)
panels = [("idr", "USD/IDR, %"), ("gdp", "Real GDP, %"), ("cds", "Sovereign CDS, %"),
          ("bond_flow", "Bond inflows, % of GDP"), ("bi_rate", "BI rate, pp"), ("reserves", "FX reserves, %")]
for ax, (v, vl) in zip(axs.flat, panels):
    for s, c in [("us_tightening", PAL[0]), ("us_growth_news", PAL[1])]:
        jj, ii = bS.index(s), bV.index(v)
        band_axes(ax, h, np.array([b.lower_68[:, ii, jj], b.median[:, ii, jj], b.upper_68[:, ii, jj]]), c, LAB[s])
    ax.set_title(vl, loc="left")
for ax in axs[1]:
    ax.set_xlabel("Quarters after the shock")
axs[0, 0].legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig3_fixb")
ii = bV.index("idr")
for s, tag in [("us_tightening", "Fed"), ("us_growth_news", "News")]:
    jj = bS.index(s)
    num(f"{tag}Ust", 100 * b.median[0, bV.index("us2y"), jj], "{:.0f}")
    num(f"{tag}Vix", b.median[0, bV.index("vix"), jj], "{:.0f}")
    num(f"{tag}Usd", b.median[0, bV.index("usd"), jj], "{:.1f}")
    num(f"{tag}IdrImpact", b.median[0, ii, jj], "{:.2f}")
    num(f"{tag}IdrOne", b.median[1, ii, jj], "{:.2f}")
    num(f"{tag}IdrOneLo", b.lower_68[1, ii, jj], "{:.2f}")
    num(f"{tag}IdrOneHi", b.upper_68[1, ii, jj], "{:.2f}")
    num(f"{tag}Gdp", b.median[1, bV.index("gdp"), jj], "{:.2f}")
    num(f"{tag}Cds", b.median[0, bV.index("cds"), jj], "{:.1f}")
    num(f"{tag}Bond", b.median[0, bV.index("bond_flow"), jj], "{:.2f}")
    num(f"{tag}Bi", 100 * b.median[1, bV.index("bi_rate"), jj], "{:.0f}")
NUM["FixBJointDraws"] = str(runs["sens_b"]["log"]["identification_bands"]["n_accepted"])
NUM["FixBMatchedDraws"] = f'{b.metadata["n_accepted"]:,}'.replace(",", "{,}")
NUM["FixBMatchedBase"] = str(b.metadata["n_baseline_draws"])
NUM["FixBMatchedRot"] = str(b.metadata["rotations_per_draw"])
num("FixBMatchedEff", b.metadata["effective_baseline_draws"], "{:.0f}")
num("FixBMatchedAccept", 100 * b.metadata["acceptance_rate"], "{:.1f}")
fast = runs["sens_b_fast"]["irf"]
NUM["FixBFastDraws"] = str(fast.metadata["n_accepted"])
num("FixBFastAccept", 100 * fast.metadata["acceptance_rate"], "{:.1f}")
# The two approximations the matched run replaces: global block alone, and the 83-draw joint run
for run, tag in [(fast, "Fast"), (runs["sens_b"]["irf"], "Joint")]:
    jj, ii = list(run.shock_names).index("us_tightening"), list(run.variable_names).index("idr")
    num(f"{tag}FedIdrOne", run.median[1, ii, jj], "{:.2f}")
    num(f"{tag}FedIdrOneLo", run.lower_68[1, ii, jj], "{:.2f}")
    num(f"{tag}FedIdrOneHi", run.upper_68[1, ii, jj], "{:.2f}")

# ---------------------------------------------------------------------------
# Robustness table
# ---------------------------------------------------------------------------
ROB = [("baseline", "Baseline"), ("v1", "Without the CDS (11 variables)"),
       ("sens_a", "Fix A: BI shock lagged on GDP and CPI"), ("sens_b_matched", "Fix B: sign-identified global block"),
       ("rob_lambda1_0.1", r"Tighter prior ($\lambda_1 = 0.1$)"), ("rob_precovid", "Sample ends 2019Q4"),
       ("rob_lags1", "One lag"), ("rob_lags3", "Three lags"), ("rob_vix_first", "VIX ordered first"),
       ("rob_split_flows", "Debt and equity outflows split"), ("rob_reversed_domestic", "Domestic shocks reversed")]
rows = []
gshare = {}
for key, label in ROB:
    r = runs[key]; ir = r["irf"]
    vv, ss = list(ir.variable_names), list(ir.shock_names)
    ii = vv.index("idr")

    def c(s, hh):
        if s not in ss:
            return "--"
        jj = ss.index(s)
        return fmt_cell(ir.median[hh, ii, jj], ir.lower_68[hh, ii, jj], ir.upper_68[hh, ii, jj])[0]
    outflow = "portfolio_outflow" if "portfolio_outflow" in ss else "bond_outflow"
    dom = [c(outflow, 1), c("bi_tightening", 4), c("fx_sales", 1)]
    shares = []
    for hh in (4, 20):
        fm = r.get("fevd_mt", {}).get(hh)
        shares.append(f"{100 * fm.loc['idr', [x for x in fm.columns if x in R.FOREIGN_SHOCKS]].sum():.0f}" if fm is not None else "--")
    gshare[key] = shares
    n_acc = (r.get("log", {}).get("identification_bands", {}).get("n_accepted") or ir.metadata.get("n_accepted"))
    usd_cell = c("usd", 1) if key != "sens_b_matched" else c("us_tightening", 1) + r"$^{a}$"
    rows.append(f"{label} & {n_acc} & {usd_cell} & {c('global_risk', 1)} & {c('commodity_tot', 1)} & "
                + " & ".join(dom) + " & " + " & ".join(shares) + r" \\")
    if key == "sens_b_matched":
        rows.append(r"\midrule")
(TAB / "tab_robust.tex").write_text("\n".join(rows) + "\n")
robkeys = [k for k, _ in ROB if k not in ("baseline", "sens_b_matched")]
num("GlobalPtFourLo", min(float(gshare[k][0]) for k in robkeys + ["baseline"]), "{:.0f}")
num("GlobalPtFourHi", max(float(gshare[k][0]) for k in robkeys + ["baseline"]), "{:.0f}")
num("GlobalPtTwentyLo", min(float(gshare[k][1]) for k in robkeys + ["baseline"]), "{:.0f}")
num("GlobalPtTwentyHi", max(float(gshare[k][1]) for k in robkeys + ["baseline"]), "{:.0f}")
NUM["GlobalPtFourBase"], NUM["GlobalPtTwentyBase"] = gshare["baseline"]
NUM["GlobalPtFourLagsThree"], NUM["GlobalPtTwentyLagsThree"] = gshare["rob_lags3"]


def rng(s: str, hh: int, keys: list[str]) -> tuple[float, float]:
    vals = []
    for k in keys:
        ir = runs[k]["irf"]; ss = list(ir.shock_names)
        s2 = s if s in ss else ("bond_outflow" if s == "portfolio_outflow" else None)
        if s2 in ss:
            vals.append(ir.median[hh, list(ir.variable_names).index("idr"), ss.index(s2)])
    return min(vals), max(vals)


rk = ["baseline"] + [k for k in robkeys if k != "sens_a"]
for s, hh, tag in [("usd", 1, "Usd"), ("global_risk", 1, "Risk"), ("portfolio_outflow", 1, "Out"), ("fx_sales", 1, "Fxs")]:
    lo, hi = rng(s, hh, rk)
    num(f"Rob{tag}Lo", lo, "{:.1f}"); num(f"Rob{tag}Hi", hi, "{:.1f}")

# robustness details quoted in the text
sp = runs["rob_split_flows"]["irf"]; spV, spS = list(sp.variable_names), list(sp.shock_names)
for s, tag in [("bond_outflow", "Bond"), ("equity_outflow", "Eq")]:
    jj = spS.index(s)
    num(f"Split{tag}IdrImpact", sp.median[0, spV.index("idr"), jj], "{:.2f}")
    num(f"Split{tag}IdrOne", sp.median[1, spV.index("idr"), jj], "{:.2f}")
    num(f"Split{tag}Own", -sp.median[0, spV.index("bond_flow" if tag == "Bond" else "eq_flow"), jj], "{:.2f}")
pc = runs["rob_precovid"]["irf"]
num("PreCovidGdpBi", pc.median[0, list(pc.variable_names).index("gdp"), list(pc.shock_names).index("bi_tightening")], "{:.2f}")
vf = runs["rob_vix_first"]["irf"]; vfV, vfS = list(vf.variable_names), list(vf.shock_names)
num("VixFirstIdrUst", vf.median[0, vfV.index("idr"), vfS.index("us_rate")], "{:.2f}")
num("VixFirstCdsUst", vf.median[0, vfV.index("cds"), vfS.index("us_rate")], "{:.1f}")
num("VixFirstGdpUst", vf.median[0, vfV.index("gdp"), vfS.index("us_rate")], "{:.2f}")


# ---------------------------------------------------------------------------
# Appendix table: residual diagnostics (baseline)
# ---------------------------------------------------------------------------
diag = R.diagnostics_table_input(base["log"]["diagnostics"])
pe = diag["per_equation"]
test_rows = [("Ljung--Box (8 lags)", "ljung_box"), ("Jarque--Bera", "jarque_bera"), ("ARCH-LM (4 lags)", "arch_lm")]
SHORTV = {"us2y": "US 2y", "vix": "VIX", "usd": "USD", "ctot": "CToT", "gdp": "GDP", "cpi": "CPI",
          "bi_rate": "BI rate", "bond_flow": "Debt", "eq_flow": "Equity", "cds": "CDS", "idr": "IDR", "reserves": "Res."}
hdr = "Test & " + " & ".join(SHORTV[v] for v in V) + r" \\"
rows = [hdr, r"\midrule"]
for lab, key in test_rows:
    cells = []
    for v in V:
        e = pe[v][key]
        if key == "ljung_box":   # keyed by lag; the paper reports 8 lags
            e = {int(k): x for k, x in e.items()}[8]
        p = e["p_value"]
        cells.append(f"\\textbf{{{p:.2f}}}" if p < 0.05 else f"{p:.2f}")
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
(TAB / "tab_diag.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------------------
# numbers.tex
# ---------------------------------------------------------------------------
lines = ["% generated by make_figures.py: do not edit"]
for k, v in NUM.items():
    assert k.isalpha(), k
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(list(FIG.glob('*.pdf')))} figures, {len(list(TAB.glob('*.tex')))} tables, {len(NUM)} numbers")
