"""Figures, tables and in-text numbers for paper.tex, from ../outputs/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C

FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True), TAB.mkdir(exist_ok=True)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#555555", "#dddddd"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.bbox": "tight"})
N: dict[str, str] = {}
rd = lambda f: pd.read_csv(C.OUT / f)
s = lambda x, d=1: f"{x:.{d}f}".replace("-", "$-$") if round(x, d) != 0 else f"{0:.{d}f}"
ci = lambda a, b, d=1: f"[{s(a, d)}, {s(b, d)}]"


def put(k, v, d=1):
    N[k] = v if isinstance(v, str) else (f"{v:,d}" if isinstance(v, (int, np.integer)) else s(v, d))


def write(name, rows):
    (TAB / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" if isinstance(r, list) else r for r in rows) + "\n")


CFG = C.CFG
day = lambda d: pd.Timestamp(d).strftime("%-d %b %Y")
A, Aalt, Ap, Ar, link = rd("a_split.csv").set_index("span"), rd("a_alt.csv"), rd("a_peers.csv").set_index("currency"), rd("d_regional.csv").set_index("span"), rd("a_link.csv")
diag, cd = json.load(open(C.OUT / "a_diag.json")), json.load(open(C.OUT / "c_diag.json"))
fx = np.exp(C.fx() / 100)

# ---- block A
write("split", [[k.replace("-", "--"), s(r.total), s(r.dollar), s(r.em), s(r.own), ci(r.own_lo, r.own_hi), s(Ar.loc[k, "pair"]), s(Ar.loc[k, "own"])] for k, r in A.iterrows()])
T = A.loc["2024-26"]
for k, v in {"Tot": T.total, "Dol": T.dollar, "Em": T.em, "Own": T.own, "OwnY": A.loc["2025"].own, "OwnZ": A.loc["2026"].own, "OwnX": A.loc["2024"].own,
             "DolY": A.loc["2025"].dollar, "OwnReg": Ar.loc["2024-26", "own"], "Pair": Ar.loc["2024-26", "pair"], "OwnSd": T.own_sd_iid,
             "OwnTrend": diag["beta"][0] * T.days, "OwnINR": Ap.own.INR, "OwnPHP": Ap.own.PHP, "OwnMXN": Ap.own.MXN, "OwnBRL": Ap.own.BRL}.items():
    put(k, float(v))
put("OwnRatio", (T.own - diag["beta"][0] * T.days) / T.own_sd_iid)
put("AltLo", float(Aalt.own.min())), put("AltHi", float(Aalt.own.max()))
put("BetaUsd", diag["beta"][1] + diag["beta"][3], 2), put("BetaEm", diag["beta"][2] + diag["beta"][4], 2), put("RsqA", diag["r2"], 2)
put("RateStart", f"{fx.IDR[:'2023-12-29'].iloc[-1]:,.0f}"), put("RateEnd", f"{fx.IDR.iloc[-1]:,.0f}")
put("DollarPrice", 100 * (np.exp(T.total / 100) - 1)), put("RupiahLoss", 100 * (1 - np.exp(-T.total / 100)))
L = link.set_index(["model", "var"])
for v, k in {"cds": "Cds", "gap": "Gap", "ctot": "Ctot", "brent": "Oil"}.items():
    put("Link" + k, L.loc[("all", v), "b"], 2), put("Link" + k + "Se", L.loc[("all", v), "se"], 2)
mon = lambda d: pd.Timestamp(d).strftime("%B %Y")
put("DataEnd", fx.index[-1].strftime("%-d %B %Y")), put("DataEndMonth", mon(fx.index[-1])), put("GapMonth", mon(cd["latest"])), put("CdsEnd", mon(L.loc[("all", "cds"), "last"]))
put("LinkR", L.loc[("all", "cds"), "r2"], 2), put("LinkN", int(L.loc[("all", "cds"), "n"]))

path = pd.read_csv(C.OUT / "a_path.csv", parse_dates=["date"], index_col=0)
pk = path.own.idxmax()
put("PeakDay", day(pk)), put("PeakOwn", path.own.max()), put("SincePeakOwn", path.own.iloc[-1] - path.own.max()), put("SincePeakTot", path.total.iloc[-1] - path.total[pk]), put("SincePeakDol", path.dollar.iloc[-1] - path.dollar[pk])
f, ax = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
for c, l, k in (("total", "Rupiah per dollar", INK), ("dollar", "Dollar-wide", PAL[0]), ("em", "Emerging-market", PAL[2]), ("own", "Rupiah's own", PAL[1])):
    ax[0].plot(path[c], color=k, label=l, lw=2 if c == "own" else 1.3)
for k, m in CFG["block_b"]["measures"].items():
    if m["date"] >= "2024":
        ax[0].axvline(pd.Timestamp(m["date"]), color=INK2, lw=.6, ls=":")
ax[0].axhline(0, color=INK2, lw=.6), ax[0].set_ylabel("cumulative change, 100 × log (up = weaker)"), ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("a. The rupiah since end-2023", loc="left"), ax[0].xaxis.set_major_locator(matplotlib.dates.MonthLocator((1, 7))), ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
o = Ap.own.sort_values()
ax[1].barh(o.index, o, color=[PAL[1] if c == "IDR" else "#b9c4d0" for c in o.index], height=.7)
ax[1].axvline(0, color=INK2, lw=.6), ax[1].set_title("b. Own part, 2024–26, by currency", loc="left"), ax[1].grid(axis="y", visible=False)
f.tight_layout(), f.savefig(FIG / "fig1_split.pdf"), plt.close(f)

# ---- block B
E, Po, Pk, Dk = rd("b_effects.csv"), rd("b_pooled.csv"), rd("b_packages.csv"), rd("d_packages.csv")
M = CFG["block_b"]["measures"]
rows = []
for m in E.measure.unique():
    q = E[E.measure == m].set_index("h")
    r = [day(M[m]["date"]), M[m]["label"].replace("%", r"\%")]
    for h in (1, 5, 20, 60):
        r.append(s(q.effect[h]) + (f" ({q.p_app[h]:.2f})") if h in q.index else "--")
    z = q[q.headline].iloc[0]
    rows.append(r + [ci(z.lo, z.hi), s(z.anch), s(z.sc), f"{z.p_holm:.2f}"])
write("measures", rows)
gl = {"hikes": "Rate hikes", "retention": "Export retention", "all": "All measures"}
write("pooled", [[gl[r.group], str(r.h), str(r.n), s(r.effect), ci(r.lo, r.hi), f"{r.p_app:.2f}", f"{r.p_two:.2f}", f"{s(r.anch)} {ci(r.anch_lo, r.anch_hi)}"] for r in Po.itertuples()])
write("packages", [[CFG["block_b"]["packages"][r.package]["label"], str(r.after_last), s(r.raw_move), s(r.effect), ci(r.lo, r.hi), f"{r.p_app:.2f}", f"{r.p_two:.2f}", f"SC: {s(r.sc)}"] for r in Pk.itertuples()])
for g, n in {"hikes": "Hike", "retention": "Ret", "all": "All"}.items():
    for h, w in {5: "Five", 20: "Twenty"}.items():
        r = Po[(Po.group == g) & (Po.h == h)].iloc[0]
        put(f"{n}{w}", r.effect), put(f"{n}{w}Ci", ci(r.lo, r.hi)), put(f"{n}{w}P", r.p_app, 2), put(f"{n}{w}N", int(r.n)), put(f"{n}{w}An", r.anch), put(f"{n}{w}AnCi", ci(r.anch_lo, r.anch_hi)), put(f"{n}{w}Ptwo", r.p_two, 2)
g = lambda m, h, c: float(E[(E.measure == m) & (E.h == h)][c].iloc[0])
for n, m, h in (("OffOne", "hike_2026b", 1), ("OffFive", "hike_2026b", 5), ("NovFive", "hike_2026d", 5), ("NovTwenty", "hike_2026d", 20), ("DheSixty", "dhe_2025", 60), ("Srbi", "srbi_2023", 20), ("JuneSixty", "hike_2026c", 60), ("DheOne", "dhe_2023", 1)):
    put(n, g(m, h, "effect")), put(n + "P", g(m, h, "p_app"), 2), put(n + "Ptwo", g(m, h, "p_two"), 2), put(n + "Raw", g(m, h, "raw_move")), put(n + "Ci", ci(g(m, h, "lo"), g(m, h, "hi"))), put(n + "Sc", g(m, h, "sc")), put(n + "An", g(m, h, "anch")), put(n + "AnP", g(m, h, "p_anch"), 2)
put("NEst", len(E)), put("NMeas", int(E.measure.nunique())), put("NLow", int((E.p_app <= .05).sum())), put("NLowExp", .05 * len(E)), put("HolmMin", E.p_holm.min(), 2)
q = E[(E.h == 20)]
put("CritLo", q.critical.min()), put("CritHi", q.critical.max()), put("MdeLo", q.mde80.min()), put("MdeHi", q.mde80.max())
R = rd("d_retention.csv").set_index(["dating", "h"])
for k, n in {"plan public": "RdPlan", "enacted": "RdEnact", "in force": "RdForce"}.items():
    r = R.loc[(k, 20)]
    put(n, r.effect), put(n + "Ci", ci(r.lo, r.hi)), put(n + "P", r.p_app, 2), put(n + "Holm", r.p_holm, 2), put(n + "Raw", r.raw_move)
r = R.loc[("first run, PP 21", 5)]
put("RdFirst", r.pooled5), put("RdFirstCi", ci(r.pooled5_lo, r.pooled5_hi))
cor = json.load(open(C.OUT / "b_corr.json"))
put("CorSdid", max(v["sdid"] for v in cor.values()), 2), put("CorAnch", cor["5"]["anch"], 2)
put("PlacPk", int(Dk.n.min())), put("NPlac", len(rd("b_placebos.csv")))
put("MatchLo", int(E.n_matched.min())), put("PkMatch", int(Pk[Pk.package == "package_2026"].n_matched.iloc[0]))

H = E[E.headline].reset_index(drop=True)
f, ax = plt.subplots(1, 2, figsize=(6.7, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
col = {"hike": PAL[0], "retention": PAL[1], "srbi": PAL[2]}
for i, r in H.iterrows():
    ax[0].plot([r.lo, r.hi], [i, i], color=col[r.kind], lw=1.6), ax[0].plot(r.effect, i, "o", color=col[r.kind], ms=5)
ax[0].set_yticks(range(len(H)), [f"{day(r.date)}, day {r.h}" for r in H.itertuples()]), ax[0].invert_yaxis(), ax[0].axvline(0, color=INK2, lw=.8)
ax[0].set_xlabel("effect, 100 × log (left = stronger rupiah)"), ax[0].set_title("a. Each measure, longest window up to 20 days", loc="left")
for k, l in (("hike", "BI rate hike"), ("retention", "Export retention"), ("srbi", "SRBI")):
    ax[0].plot([], [], "o-", color=col[k], label=l, ms=4)
W = rd("b_paths.csv").set_index("day")
for m in W:
    end = E[E.measure == m].h.max()
    z = W[m].loc[-20:end]
    ax[1].plot(z, color=col[M[m]["kind"]], lw=.8, alpha=.75)
ax[1].axvline(0, color=INK2, lw=.8), ax[1].axhline(0, color=INK2, lw=.6), ax[1].set_xlabel("trading days from baseline"), ax[1].set_title("b. Rupiah minus weighted peers", loc="left")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.05)), f.tight_layout(), f.savefig(FIG / "fig2_measures.pdf"), plt.close(f)

# ---- block C
Co, I, G = rd("c_coef.csv").set_index("var"), rd("c_indonesia.csv"), rd("d_gap.csv")
SC = {"ctot": 2, "prod": 10, "nfa_l1": 10, "debt_l1": -10, "open_l1": 10}   # terms-of-trade step reduced after review (see log)
nm = {"ctot": ("Commodity terms of trade", "+2 points"), "prod": ("Relative productivity", r"+10\%"), "nfa_l1": ("Net foreign assets", "+10\\% of GDP"),
      "debt_l1": ("Government debt", "$-$10\\% of GDP"), "open_l1": ("Trade openness", "+10\\% of GDP")}
rows = []
for v, r in Co.iterrows():
    e, a, b = r.dols * SC[v], *sorted((r.lo * SC[v], r.hi * SC[v]))
    rows.append([nm[v][0], f"{s(r.dols, 2)} ({r.se:.2f})", ci(r.lo, r.hi, 2), f"{s(r.pmg, 2)} ({r.pmg_se:.2f})", "+" if r.expected > 0 else "$-$", nm[v][1], s(e), ci(a, b)])
    k = {"ctot": "Ctot", "prod": "Prod", "nfa_l1": "Nfa", "debt_l1": "Debt", "open_l1": "Open"}[v]
    put("Eff" + k, e), put("Eff" + k + "Ci", ci(a, b)), put("Pmg" + k, r.pmg * SC[v]), put("Bd" + k, r.dols, 2), put("Bd" + k + "Se", r.se, 2)
write("coef", rows)
ren = {"baseline": "Baseline", "no fundamentals": "No fundamentals", "pooled mean group": "Pooled mean group", "from 2008": "Sample from 2008", "without TUR, RUS, CHN": "Without Turkey, Russia, China", "Asia only": "Seven Asian countries",
       "drop ctot": "Without terms of trade", "drop prod": "Without productivity", "drop nfa_l1": "Without net foreign assets", "drop debt_l1": "Without debt", "drop open_l1": "Without openness", "1998-99 in differences": "Differences from 1998--1999"}
write("gap", [[ren[r.variant], s(r.gap_2025), s(r.gap_latest), s(r.sd_idn), f"{r.rank} of {r.n_years}"] for r in G.itertuples()])
for k, v in {"GapY": "gap_2025", "GapYLo": "gap_2025_lo", "GapYHi": "gap_2025_hi", "GapNow": "gap_latest", "GapNowLo": "gap_latest_lo", "GapNowHi": "gap_latest_hi", "GapSd": "gap_sd_idn", "GapPmg": "gap_pmg_2025", "ReerCh": "reer_change_latest", "ReerRel": "reer_change_rel"}.items():
    put(k, cd[v])
for k, g0 in (("GapY", cd["gap_2025"]), ("GapNow", cd["gap_latest"])):
    put(k + "WideLo", g0 - cd["wide"]), put(k + "WideHi", g0 + cd["wide"])
put("PeerCh", cd["reer_change_latest"] - cd["reer_change_rel"]), put("NVar", len(G)), put("PhiTur", cd["phi"]["TUR"], 2), put("PhiIdn", cd["phi"]["IDN"], 2)
de = rd("d_dols_early.csv").set_index("var")
put("CtotEarly", de.b.ctot, 2), put("NEarly", int(de.n.iloc[0]))
put("GapMin", G.gap_2025.min()), put("GapMax", G.gap_2025.max()), put("GapNoF", float(G.gap_2025[1])), put("NowMin", G.gap_latest.min()), put("NowMax", G.gap_latest.max()), put("GapRatio", -cd["gap_2025"] / cd["gap_sd_idn"])
put("PCoint", cd["p_coint"], 2), put("NDols", cd["n_dols"]), put("NPanel", cd["n_panel"]), put("PhiMean", cd["phi_mean"], 2), put("HalfLife", float(np.log(.5) / np.log(1 + cd["phi_mean"]))), put("RsqC", cd["r2_within"], 2)
put("CtotSd", json.load(open(C.OUT / "d_diag.json"))["ctot_annual_sd"])
f, ax = plt.subplots(figsize=(6.5, 2.7))
ax.fill_between(I.year, I.lo, I.hi, color=PAL[0], alpha=.18, lw=0), ax.plot(I.year, I.gap, color=PAL[0], label="Panel DOLS, 90% band for the coefficients"), ax.plot(I.year, I.gap_pmg, color=PAL[1], ls="--", lw=1.2, label="Pooled mean group")
ax.errorbar([2026.9], [cd["gap_latest"]], yerr=[[cd["gap_latest"] - cd["gap_latest_lo"]], [cd["gap_latest_hi"] - cd["gap_latest"]]], fmt="o", color=PAL[0], ms=5, capsize=3, label=N["GapMonth"] + ", fundamentals held at 2025")
ax.axhline(0, color=INK2, lw=.7), ax.set_ylabel("gap, 100 × log (up = overvalued)"), ax.legend(frameon=False, loc="lower left"), ax.set_xticks(range(2002, 2027, 4))
f.tight_layout(), f.savefig(FIG / "fig3_gap.pdf"), plt.close(f)

Cu = rd("d_cuts_pooled.csv").set_index("h")
for h, w in {5: "Five", 20: "Twenty"}.items():
    put("Cut" + w, Cu.effect[h]), put("Cut" + w + "Ci", ci(Cu.lo[h], Cu.hi[h])), put("Cut" + w + "P", Cu.p_weaker[h], 2)
for k in ("GapY", "GapYLo", "GapYHi", "GapNow", "OffOne", "OffOneRaw", "ReerCh", "ReerRel", "SincePeakOwn", "GapYWideLo", "GapYWideHi", "RdForce"):   # magnitudes for prose
    N["Abs" + k] = N[k].replace("$-$", "")
(HERE / "numbers.tex").write_text("% generated by make_figures.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
print(len(N), "macros")
