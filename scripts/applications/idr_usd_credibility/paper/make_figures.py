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
import base as Z

FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True), TAB.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#555555", "#dddddd"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.bbox": "tight"})
N: dict[str, str] = {}
rd = lambda f: pd.read_csv(Z.OUT / f)
js = lambda f: json.load(open(Z.OUT / f))
s = lambda x, d=1: f"{x:.{d}f}".replace("-", "$-$") if round(x, d) != 0 else f"{0:.{d}f}"
ci = lambda a, b, d=1: f"[{s(a, d)}, {s(b, d)}]"
pv = lambda p: "$<$0.001" if p < .001 else "$<$0.01" if p < .005 else f"{p:.2f}"


def put(k, v, d=1):
    N[k] = v if isinstance(v, str) else (f"{v:,d}" if isinstance(v, (int, np.integer)) else s(v, d))


def write(name, rows):
    (TAB / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" if isinstance(r, list) else r for r in rows) + "\n")


pw, H1 = js("power.json"), Z.CFG["block_1"]["primary"]["h"]
# ---- block 1
M, V, Lo = rd("b1_main.csv"), rd("b1_variants.csv"), rd("b1_loo.csv")
row = lambda r, a: [a, f"{s(r.hike_steady)} ({r.hike_steady_se:.1f})", f"{s(r.hike_rising)} ({r.hike_rising_se:.1f})", s(r.theta), ci(r.lo, r.hi), f"{r.p:.2f}", f"{r.n_rising} / {r.n_steady}"]
R = [r"\multicolumn{7}{l}{\textit{All rate increases}}\\"] + [row(r, f"{r.h} month" + "s" * (r.h > 1)) for r in M[M.scope == "all"].itertuples()]
R += [r"\addlinespace \multicolumn{7}{l}{\textit{Increases under pressure only}}\\"] + [row(r, f"{r.h} month" + "s" * (r.h > 1)) for r in M[M.scope == "pressure"].itertuples()]
nm = {"rising_0": "Any rise in claims", "rising_05": r"Claims up over 0.5\% of GDP", "pressure_15": "Stricter pressure definition", "base_money": "Base money growth above median",
      "no_TUR_RUS": "Without Turkey and Russia", "from_2010": "From 2010", "by_size": "Per point of rate increase"}
R += [r"\addlinespace \multicolumn{7}{l}{\textit{Other versions, all increases, 6 months}}\\"] + [row(r, nm[r.variant]) for r in V.itertuples()]
write("mix", R)
m = M[(M.scope == "all") & (M.h == H1)].iloc[0]
q = M[(M.scope == "pressure") & (M.h == H1)].iloc[0]
for k, v in {"MixT": m.theta, "MixR": m.hike_rising, "MixS": m.hike_steady, "MixP": f"{m.p:.2f}", "MixCi": ci(m.lo, m.hi), "MixPrT": q.theta, "MixPrCi": ci(q.lo, q.hi), "MixVarLo": V.theta.min(), "MixVarHi": V.theta.max(),
             "MixLooLo": Lo.theta.min(), "MixLooHi": Lo.theta.max(), "MixVarP": f"{V.p.min():.2f}", "MixMde": pw["block_1"]["mde80"], "MixMdePr": pw["block_1"]["mde80_pressure_only"],
             "MixPShift": f"{js('b1_shift.json')['p_shift']:.2f}"}.items():
    put(k, v)
put("MixN", int(m.n)), put("MixG", int(m.clusters)), put("NRise", int(m.n_rising)), put("NSteady", int(m.n_steady)), put("CRise", int(m.c_rising)), put("NRisePr", int(q.n_rising))
ep = rd("b1_episodes.csv")
put("NBra", int(((ep.iso == "BRA") & (ep.R == 1) & ep[f"y{H1}"].notna()).sum()))
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
a = M[M.scope == "all"]
for c, l, col, dx in (("hike_steady", "Claims steady or falling", BLUE, -.12), ("hike_rising", "Claims rising", ORANGE, .12)):
    ax[0].errorbar(a.h + dx, a[c], yerr=1.74 * a[c + "_se"], color=col, marker="o", ms=4, lw=1.3, capsize=2, label=l)   # t(17), 90%
ax[0].legend(frameon=False, loc="lower left"), ax[0].set_title("a. After a rate increase", loc="left"), ax[0].set_ylabel("100 × log (up = weaker currency)")
ax[1].fill_between(a.h, a.lo, a.hi, color=INK2, alpha=.15, lw=0), ax[1].plot(a.h, a.theta, color=INK, marker="o", ms=4), ax[1].set_title("b. Rising minus steady", loc="left")
for z in ax:
    z.axhline(0, color=INK2, lw=.7), z.set_xticks(a.h), z.set_xlabel("months after"), z.set_ylim(-7, 5.2)
f.tight_layout(), f.savefig(FIG / "fig1_mix.pdf"), plt.close(f)

# ---- block 2
E, P, Q, X = rd("b2_effects.csv"), rd("b2_pooled.csv").set_index(["group", "h"]), rd("b2_equity.csv").set_index("event"), js("posthoc.json")
day = lambda d: pd.Timestamp(d).strftime("%-d %b %Y")
R = []
for g, t in ((E.kind != "neutral", "Adverse"), (E.kind == "neutral", "Neutral")):
    R.append((r"\addlinespace " if R else "") + rf"\multicolumn{{7}}{{l}}{{\textit{{{t}}}}}\\")
    for e in E[g].event.unique():
        o, v = (E[(E.event == e) & (E.h == h)].iloc[0] for h in (1, 5))
        R.append([day(o.date), o.label.replace("&", r"\&"), s(o.effect), pv(o.p), s(v.effect), pv(v.p), s(Q.ret[e]) if e in Q.index else "--"])
    a, b = P.loc[(t.lower(), 1)], P.loc[(t.lower(), 5)]
    R += [["", r"\textbf{Mean}", s(a["mean"], 2), pv(a.p), s(b["mean"], 2), pv(b.p), s(Q.ret.mean()) if t == "Adverse" else "--"],
          ["", r"90\% interval", rf"\multicolumn{{2}}{{l}}{{{ci(a.lo, a.hi, 2)}}}", rf"\multicolumn{{2}}{{l}}{{{ci(b.lo, b.hi, 2)}}}", ""]]
write("events", R)
gn = {"adverse, SDID": "Synthetic difference-in-differences", "exit": "Official exits (4)", "msci": "MSCI notices (3)", "rating": "Rating outlooks (2)"}
write("groups", [[t, s(P.loc[(g, 1), "mean"], 2), pv(P.loc[(g, 1), "p"]), s(P.loc[(g, 5), "mean"], 2), pv(P.loc[(g, 5), "p"])] for g, t in gn.items()])
for h, w in ((1, "One"), (5, "Five")):
    r, l = P.loc[("adverse", h)], P.xs(h, level="h")
    l = l[l.index.str.startswith("without")]
    put("News" + w, r["mean"], 2), put("News" + w + "Ci", ci(r.lo, r.hi, 2)), put("News" + w + "P", pv(r.p)), put("News" + w + "Sum", r["sum"]), put("News" + w + "SumCi", ci(9 * r.lo, 9 * r.hi))
    put("News" + w + "Mde", r.mde80, 1), put("News" + w + "LooLo", l["mean"].min(), 2), put("News" + w + "LooHi", l["mean"].max(), 2), put("News" + w + "LooP", pv(l.p.max())), put("News" + w + "LooPLo", f"{l.p.min():.2f}")
    put("Neut" + w, P.loc[("neutral", h), "mean"], 2), put("Neut" + w + "P", pv(P.loc[("neutral", h), "p"]))
    put("Other" + w, X[f"h{h}"]["mean_other_days"], 2), put("Exc" + w, X[f"h{h}"]["excess"], 2), put("Exc" + w + "P", pv(X[f"h{h}"]["p"])), put("Sd" + w, P.loc[("adverse, SDID", h), "mean"], 2), put("Sd" + w + "P", pv(P.loc[("adverse, SDID", h), "p"]))
put("ExitOne", P.loc[("exit", 1), "mean"], 2), put("NOther", X["n_days"]), put("DayBefore", X["day_before"], 2)
A1 = E[(E.kind != "neutral") & (E.h == 1)].set_index("event")
put("NPos", int((A1.effect > 0).sum()))
for k, e in {"Gov": "governor", "Fin": "finmin_2025", "MsciO": "msci_oct", "MsciJ": "msci_jan", "Moo": "moodys"}.items():
    put(k + "One", A1.effect[e]), put(k + "Eq", Q.ret[e])
put("GovFive", E[(E.event == "governor") & (E.h == 5)].effect.iloc[0])
pct = lambda e: f"{100 * (1 - np.exp(Q.ret[e] / 100)):.0f}"
put("MsciOEqPct", pct("msci_oct")), put("MsciJEqPct", pct("msci_jan"))
o = pd.concat([E[(E.kind != "neutral") & (E.h == 1)], E[(E.kind == "neutral") & (E.h == 1)]])
f, ax = plt.subplots(1, 2, figsize=(6.6, 4.3), sharey=True)
y = 17 - np.r_[np.arange(9), np.arange(9, 17) + 1]
for z, h, t in zip(ax, (1, 5), ("a. One trading day", "b. Five trading days")):
    for i, e in enumerate(o.event):
        r = E[(E.event == e) & (E.h == h)].iloc[0]
        c = ORANGE if r.kind != "neutral" else BLUE
        z.plot([r.lo, r.hi], [y[i]] * 2, color=c, lw=1.2), z.plot(r.effect, y[i], "o" if r.kind != "neutral" else "s", color=c, ms=4.5, label={0: "Adverse", 9: "Neutral"}.get(i))
    z.axvline(0, color=INK2, lw=.8), z.set_title(t, loc="left"), z.set_xlabel("100 × log (right = weaker rupiah)"), z.grid(axis="y", visible=False)
ax[0].set_yticks(y, [f"{l}, {pd.Timestamp(d):%b %Y}" for l, d in zip(o.label, o.date)])
f.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(.6, -.04))
f.tight_layout(), f.savefig(FIG / "fig2_news.pdf"), plt.close(f)

# ---- block 3
G = js("b3.json")
g = G["primary"]
vn = {"ctot": "Commodity terms of trade", "prod": "Productivity", "nfa_l1": "Net foreign assets", "debt_l1": "Government debt", "open_l1": "Trade openness", "claims_l1": "Central bank claims on government"}
write("coef", [[vn[v], f"{s(b, 2)} ({e:.2f})", ci(l, h, 2)] for v, b, e, l, h in zip(g["vars"], g["coef"], g["se"], g["coef_lo"], g["coef_hi"])])
kn = {"primary": r"\textbf{Central bank claims (main test)}", "no_TUR_RUS": "Claims, without Turkey and Russia", "ge_only_all_countries": "Government effectiveness", "ge_and_claims": "Government effectiveness, claims",
      "wgi_average": "Average of four governance scores, claims", "plus_fiscal": "Effectiveness, claims, revenue, balance"}
write("gap", [[t, str(G[k]["countries"]), s(G[k]["gap_base"]), s(G[k]["gap_aug"]), s(G[k]["change"])] for k, t in kn.items()])
c = g["vars"].index("claims_l1")
for k, v in {"GapB": g["gap_base"], "GapA": g["gap_aug"], "GapC": g["change"], "GapCi": ci(g["lo"], g["hi"]), "GapP": f"{g['p']:.2f}", "GapMde": pw["block_3"]["mde80"], "GapGov": G["ge_only_all_countries"]["gap_aug"],
             "GapGovB": G["ge_only_all_countries"]["gap_base"], "GapAugCi": ci(g["aug_lo"], g["aug_hi"]), "GapMin": min(v["gap_aug"] for v in G.values()), "GapMax": max(v["gap_aug"] for v in G.values())}.items():
    put(k, v)
put("AprN", int(E[(E.event == "msci_apr") & (E.h == 1)].n_matched.iloc[0])), put("ClB", g["coef"][c], 2), put("ClSe", g["se"][c], 2), put("ClCi", ci(g["coef_lo"][c], g["coef_hi"][c], 2)), put("GapN", g["n_panel"]), put("GapDols", g["n_dols"])
D = pd.read_csv(Z.ST / "annual_raw.csv").set_index(["iso", "year"])
cl = (100 * D.claims / D.ngdp)["IDN"]
put("ClA", cl[2001]), put("ClZ", cl[2019]), put("ClY", cl[2025]), put("GeA", D["ge"]["IDN"][2002], 2), put("GeY", D["ge"]["IDN"][2025], 2), put("GePk", D["ge"]["IDN"].max(), 2), put("GePkY", str(D["ge"]["IDN"].idxmax()))
mp = pd.read_csv(Z.ST / "monthly_panel.csv", parse_dates=["date"]).query("iso=='IDN' and date>='2025-12-01'").dropna(subset=["claims"])
put("ClRise", 100 * (mp.claims.iloc[-1] / mp.claims.iloc[0] - 1)), put("ClEnd", mp.date.iloc[-1].strftime("%B %Y"))
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].plot(g["years"], g["path_base"], color=BLUE, label="Five fundamentals"), ax[0].plot(g["years"], g["path_aug"], color=ORANGE, ls="--", label="With central bank claims")
ax[0].axhline(0, color=INK2, lw=.7), ax[0].legend(frameon=False, loc="upper right"), ax[0].set_ylabel("gap, 100 × log (up = overvalued)"), ax[0].set_title("a. The rupiah's real exchange rate gap", loc="left")
ax[1].plot(cl.index, cl, color=INK), ax[1].set_ylim(0), ax[1].set_xlim(2000, 2026), ax[1].set_title("b. BI claims on government", loc="left"), ax[1].set_ylabel("% of GDP, end of year")
f.tight_layout(), f.savefig(FIG / "fig3_gap.pdf"), plt.close(f)

ph = Z.holm(np.array([m.p, P.loc[("adverse", 5), "p"], g["p"]]))
for k, v in zip(("HolmA", "HolmB", "HolmC"), ph):
    put(k, f"{v:.2f}")
rel = lambda x: "<0.001" if "001" in x else "=" + x
N["NewsOnePrel"], N["ExcOnePrel"] = rel(N["NewsOneP"]), rel(N["ExcOneP"])
for k in ("GapB", "GapA", "GapGov", "GapGovB", "GapMin", "GapMax", "MixR", "MixS"):
    N["Abs" + k] = N[k].replace("$-$", "")
(HERE / "numbers.tex").write_text("% generated by make_figures.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
