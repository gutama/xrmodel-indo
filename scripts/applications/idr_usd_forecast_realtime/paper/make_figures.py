"""
Figures, tables and in-text numbers for the working paper (paper.tex).

Reads the block outputs in ../outputs/ (written by replicate.py), the
registered forecasts in ../register/ and the staged data, and writes
  figures/*.pdf      vector figures
  tables/*.tex       booktabs table bodies, \\tabinput by paper.tex
  numbers.tex        \\newcommand macros for numbers quoted in the text

Run from the repository root:
    .venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/paper/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path.insert(0, str(APP))
import common as C  # noqa: E402
from block_c_clocks import pairs  # noqa: E402
from block_e_register import read_verified  # noqa: E402

# Reproduce the archived tables only. Corrected runs have a separate report.
OUT = APP / "outputs"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# same validated palette and style as the companion papers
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
NUM: dict[str, str] = {}
WORDS = {"0": "Zero", "1": "One", "3": "Three", "5": "Five", "6": "Six", "12": "Twelve", "20": "Twenty",
         "24": "TwentyFour", "60": "Sixty", "120": "OneTwenty", "250": "TwoFifty"}


def mname(name: str) -> str:
    """LaTeX macro names cannot contain digits: spell horizons out."""
    import re
    return re.sub(r"\d+", lambda m: WORDS[m.group(0)], name)


def tex(v: float, fmt: str) -> str:
    s = fmt.format(v)
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("+-")
    return s.replace("-", "\\ensuremath{-}")


def num(name: str, value: float, fmt: str = "{:.2f}") -> str:
    """Register \\<name> (signed, minus typeset) and \\<name>Abs (magnitude)."""
    name = mname(name)
    NUM[name] = tex(value, fmt)
    NUM[name + "Abs"] = fmt.format(abs(value))
    return NUM[name]


def txt(name: str, s) -> None:
    NUM[mname(name)] = str(s)


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def jload(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def pfmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


cfg = C.cfg()
HZ = list(C.H)
CLOCKS = {"ecb": "ECB clock", "jisdor": "JISDOR"}
LABEL = {"rw": "Random walk", "drift": "Drift (250 days)", "ar1": "AR(1) in changes", "local_level": "Local level",
         "uip": "UIP", "ppp_pull": "PPP pull", "momentum": "Momentum", "carry_reg": "Carry regression",
         "ppp_reg": "PPP regression", "global_ridge": "Global factors (ridge)", "policy_reg": "BI policy",
         "fed_reg": "Fed shocks", "combination": "Equal-weight combination"}
METH_SHORT = {"gauss_ewma": "Gauss.\\ EWMA", "emp_ewma": "Emp.\\ recent", "emp_long": "Emp.\\ all",
              "garch_t": "GARCH-$t$", "drift_unc": "Gauss.\\ + drift"}
METH = {"gauss_ewma": "Gaussian, EWMA", "emp_ewma": "Empirical, recent errors", "emp_long": "Empirical, all errors",
        "garch_t": "GARCH(1,1)-$t$", "drift_unc": "Gaussian + drift uncertainty"}

A = pd.read_csv(OUT / "a_eval.csv")
AS = pd.read_csv(OUT / "a_eval_split.csv")
AM = pd.read_csv(OUT / "a_mcs.csv")
DA = jload("a_diag.json")
B = pd.read_csv(OUT / "b_density_eval.csv")
BS = pd.read_csv(OUT / "b_density_split.csv")
CS = pd.read_csv(OUT / "c_split.csv").set_index("group")
CP = pd.read_csv(OUT / "c_passthrough.csv")
CN = pd.read_csv(OUT / "c_nowcast_eval.csv")
CF = pd.read_csv(OUT / "c_fomc.csv")
DC = jload("c_diag.json")
D = pd.read_csv(OUT / "d_eval.csv")
DS = pd.read_csv(OUT / "d_eval_split.csv")
DD = jload("d_diag.json")
REGF = APP / "register" / "register_2026-12-13.csv"
R = read_verified(REGF)
RJ = json.loads(REGF.with_suffix(".json").read_text())


def a(clock, h, model, col="rel_mae"):
    r = A[(A.clock == clock) & (A.h == h) & (A.model == model)]
    return float(r[col].iloc[0])


def asp(clock, h, model, group, col="rel_mae"):
    r = AS[(AS.clock == clock) & (AS.h == h) & (AS.model == model) & (AS.group == group)]
    return float(r[col].iloc[0])


def b(clock, h, method, col, model="rw"):
    r = B[(B.clock == clock) & (B.h == h) & (B.method == method) & (B.model == model)]
    return float(r[col].iloc[0])


def cp(group, test, col="b"):
    r = CP[(CP.group == group) & (CP.test == test)]
    return float(r[col].iloc[0])


def cn(group, model, col):
    r = CN[(CN.group == group) & (CN.model == model)]
    return float(r[col].iloc[0])


def d(h, model, col="rel_mae"):
    r = D[(D.h == h) & (D.model == model)]
    return float(r[col].iloc[0])


# ---------------------------------------------------------------------------
# Data and samples
# ---------------------------------------------------------------------------
ecb = C.load_ecb()["IDR"]
jis = C.load_jisdor()
txt("EcbFirst", ecb.index[0].strftime("%-d %B %Y")); txt("EcbLast", ecb.index[-1].strftime("%-d %B %Y"))
txt("NEcb", f"{len(ecb):,}"); txt("NJisdor", f"{len(jis):,}")
txt("JisFirst", jis.index[0].strftime("%-d %B %Y")); txt("JisLast", jis.index[-1].strftime("%-d %B %Y"))
txt("NOrigEcb", f"{DA['ecb']['n_origins_scored_h1']:,}"); txt("NOrigJis", f"{DA['jisdor']['n_origins_scored_h1']:,}")
txt("NModels", "13"); txt("NChallengers", "12")
num("EcbLastLevel", ecb.iloc[-1], "{:,.0f}"); num("JisLastLevel", jis.iloc[-1], "{:,.0f}")
P = pairs()
gap = 100 * (P["e"] - P["j"])
txt("NPairs", f"{len(P):,}")
txt("NBigGap", str(int((gap.abs() > cfg["data"]["jisdor_gap_flag_pct"]).sum())))
txt("NBigGapTaper", str(int((gap.abs() > 2).loc["2013"].sum())))
num("GapMaxTaper", gap.loc["2013"].abs().max(), "{:.1f}")
num("GapSdEx", gap.loc["2014":].std(), "{:.2f}")

# ---------------------------------------------------------------------------
# Block A: point forecasts
# ---------------------------------------------------------------------------
for c, tag in (("ecb", "Ecb"), ("jisdor", "Jis")):
    for h in HZ:
        num(f"RwMae{tag}{h}", a(c, h, "rw", "mae"), "{:.2f}")
        num(f"RwBias{tag}{h}", a(c, h, "rw", "bias"), "{:.2f}")
    for m, mt in (("uip", "Uip"), ("fed_reg", "Fed"), ("combination", "Comb"), ("ppp_pull", "Ppp"),
                  ("ppp_reg", "PppReg"), ("global_ridge", "Ridge"), ("drift", "Drift"), ("momentum", "Mom"),
                  ("ar1", "Ar"), ("carry_reg", "Carry"), ("policy_reg", "Policy")):
        for h in (60, 250):
            num(f"{mt}{tag}{h}", a(c, h, m), "{:.3f}")
    txt(f"MinMcs{tag}", str(int(AM[AM.clock == c].groupby("h").in_mcs.sum().min())))
num("MomEcbSixty", a("ecb", 60, "momentum"), "{:.2f}")
num("CombJisHolm", a("jisdor", 250, "combination", "dm_p_one_holm"), "{:.2f}")
num("CombJisDm", a("jisdor", 250, "combination", "dm_p_one"), "{:.3f}")
num("UipEcbCw", a("ecb", 250, "uip", "cw_p_one"), "{:.2f}")
num("UipEcbDm", a("ecb", 250, "uip", "dm_p_one"), "{:.2f}")
num("UipJisOneDm", a("jisdor", 1, "uip", "dm_p_one"), "{:.3f}")
num("UipJisOneHolm", a("jisdor", 1, "uip", "dm_p_one_holm"), "{:.2f}")
num("CombJisFiveDm", a("jisdor", 5, "combination", "dm_p_one"), "{:.3f}")
num("CombJisFiveHolm", a("jisdor", 5, "combination", "dm_p_one_holm"), "{:.2f}")
num("FallbackJis", 100 * A[(A.clock == "jisdor") & (A.h == 250) & (A.model == "ppp_reg")].fallback_share.iloc[0], "{:.0f}")
txt("NSigRaw", str(int((A.dm_p_one < 0.05).sum())))
txt("NCells", str(int(A.dm_p_one.notna().sum())))
for c, tag in (("ecb", "Ecb"), ("jisdor", "Jis")):
    for m, mt in (("uip", "Uip"), ("ppp_pull", "Ppp"), ("fed_reg", "Fed"), ("combination", "Comb")):
        for g, gt in (("regime:stress", "Stress"), ("regime:calm", "Calm"), ("regime:trend", "Trend"),
                      ("regime:no_trend", "NoTrend"), ("period:recent", "Recent"), ("period:tightening", "Tight")):
            num(f"{mt}{tag}{gt}", asp(c, 250, m, g), "{:.2f}")
num("UipEcbPostGfc", asp("ecb", 250, "uip", "period:post_gfc"), "{:.2f}")
num("UipEcbTaper", asp("ecb", 250, "uip", "period:taper_commodity"), "{:.2f}")
num("UipEcbCovid", asp("ecb", 250, "uip", "period:covid"), "{:.2f}")
num("PppEcbPostGfc", asp("ecb", 250, "ppp_pull", "period:post_gfc"), "{:.2f}")
for m, mt in (("ar1", "Ar"), ("fed_reg", "Fed"), ("global_ridge", "Ridge")):
    num(f"{mt}EcbRecent", asp("ecb", 250, m, "period:recent"), "{:.2f}")
txt("NRecentEcb", str(int(asp("ecb", 250, "uip", "period:recent", "n"))))

# Table 1: relative MAE, two panels
sel = ["drift", "ar1", "local_level", "uip", "ppp_pull", "momentum", "carry_reg", "ppp_reg",
       "global_ridge", "policy_reg", "fed_reg", "combination"]
lines = []
for c in ("ecb", "jisdor"):
    lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{'A. ECB clock, origins ' + DA['ecb']['first_origin'][:4] + '--' + DA['ecb']['last_origin'][:4] if c == 'ecb' else 'B. JISDOR, origins ' + DA['jisdor']['first_origin'][:4] + '--' + DA['jisdor']['last_origin'][:4]}}}}}\\\\")
    lines.append("Random walk, MAE (\\%) & " + " & ".join(f"{a(c, h, 'rw', 'mae'):.2f}" for h in HZ) + " \\\\")
    lines.append("Random walk, bias (\\%) & " + " & ".join(tex(a(c, h, 'rw', 'bias'), '{:.2f}') for h in HZ) + " \\\\")
    lines.append("\\addlinespace")
    for m in sel:
        cells = []
        for h in HZ:
            v = a(c, h, m)
            star = "$^{*}$" if a(c, h, m, "dm_p_one") < 0.05 else ""
            dag = "$^{\\dagger}$" if a(c, h, m, "cw_p_one") < 0.05 else ""
            cell = f"{v:.3f}{star}{dag}"
            if round(v, 3) < 1:
                cell = f"\\textbf{{{v:.3f}}}{star}{dag}"
            cells.append(cell)
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
    lines.append("Models in the MCS (of 13) & " + " & ".join(
        str(int(AM[(AM.clock == c) & (AM.h == h)].in_mcs.sum())) for h in HZ) + " \\\\")
    if c == "ecb":
        lines.append("\\midrule")
(TAB / "tab_point.tex").write_text("\n".join(lines) + "\n")

# Table 2: splits at 250 days
groups = [("period:gfc", "2008--09 (GFC)"), ("period:post_gfc", "2010--12"), ("period:taper_commodity", "2013--15"),
          ("period:calm", "2016--19"), ("period:covid", "2020--21"), ("period:tightening", "2022--23"),
          ("period:recent", "2024--26"), ("regime:stress", "Stress (high VIX)"), ("regime:calm", "No stress"),
          ("regime:trend", "Trend (large 60-day move)"), ("regime:no_trend", "No trend")]
lines = []
for g, gl in groups:
    if g == "regime:stress":
        lines.append("\\addlinespace")
    cells = []
    for c in ("ecb", "jisdor"):
        r = AS[(AS.clock == c) & (AS.h == 250) & (AS.group == g)]
        if r.empty:
            cells += ["", "", "", "", ""]
            continue
        cells.append(str(int(r[r.model == "uip"].n.iloc[0])))
        for m in ("uip", "ppp_pull", "fed_reg", "combination"):
            cells.append(f"{float(r[r.model == m].rel_mae.iloc[0]):.2f}")
    lines.append(f"{gl} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_split.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block B: bands
# ---------------------------------------------------------------------------
for c, tag in (("ecb", "Ecb"), ("jisdor", "Jis")):
    for mth, mt in (("gauss_ewma", "Gauss"), ("emp_ewma", "EmpRecent"), ("emp_long", "EmpAll"),
                    ("garch_t", "Garch"), ("drift_unc", "DriftUnc")):
        for h in (20, 60, 120, 250):
            num(f"Cov{mt}{tag}{h}", b(c, h, mth, "cov95"), "{:.2f}")
        num(f"Crps{mt}{tag}", b(c, 250, mth, "rel_crps"), "{:.2f}")
        num(f"CrpsSixty{mt}{tag}", b(c, 60, mth, "rel_crps"), "{:.2f}")
    num(f"DmEmpRecent{tag}", b(c, 250, "emp_ewma", "dm_p"), "{:.3f}")
num("CovGaussEcbGfc", float(BS[(BS.clock == "ecb") & (BS.model == "rw") & (BS.h == 250) & (BS.method == "gauss_ewma")
                                & (BS.group == "period:gfc")].cov95.iloc[0]), "{:.2f}")
num("CovGaussEcbTaper", float(BS[(BS.clock == "ecb") & (BS.model == "rw") & (BS.h == 250) & (BS.method == "gauss_ewma")
                                  & (BS.group == "period:taper_commodity")].cov95.iloc[0]), "{:.2f}")
num("CovEmpRecentEcbTrend", float(BS[(BS.clock == "ecb") & (BS.model == "rw") & (BS.h == 250) & (BS.method == "emp_ewma")
                                      & (BS.group == "regime:trend")].cov95.iloc[0]), "{:.2f}")
lines = []
for mth in ("gauss_ewma", "emp_ewma", "emp_long", "garch_t", "drift_unc"):
    cells = []
    for c in ("ecb", "jisdor"):
        cells += [f"{b(c, h, mth, 'cov95'):.2f}" for h in (20, 60, 250)]
        cells += [f"{b(c, 250, mth, 'width95'):.1f}", f"{b(c, 250, mth, 'rel_crps'):.2f}"]
    lines.append(f"{METH[mth]} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_bands.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block C: two clocks
# ---------------------------------------------------------------------------
SUB = [("taper_2013", "May--Dec 2013"), ("pre_dndf_ex2013", "2014--Oct 2018"),
       ("dndf", "Nov 2018--Mar 2026"), ("new_window", "Apr--Nov 2026")]
for g, gt in (("taper_2013", "Taper"), ("pre_dndf_ex2013", "Pre"), ("dndf", "Dndf"), ("new_window", "New"), ("all", "All")):
    num(f"ShareU{gt}", CS.loc[g, "share_u"], "{:.2f}")
    num(f"SdU{gt}", CS.loc[g, "sd_u"], "{:.2f}")
    num(f"CorrUv{gt}", CS.loc[g, "corr_uv"], "{:.2f}")
    txt(f"NPairs{gt}", f"{int(CS.loc[g, 'n']):,}")
    for k in (1, 3, 5):
        num(f"Pt{gt}{k}", cp(g, f"jisdor_cum_{k}"), "{:.2f}")
        num(f"Pt{gt}{k}Se", cp(g, f"jisdor_cum_{k}", "se"), "{:.2f}")
    num(f"Rev{gt}", cp(g, "ecb_reversal"), "{:.2f}")
    num(f"Rev{gt}Se", cp(g, "ecb_reversal", "se"), "{:.2f}")
    num(f"AsymUp{gt}", cp(g, "asym_up_1"), "{:.2f}")
    num(f"AsymDown{gt}", cp(g, "asym_down_1"), "{:.2f}")
yrs = [str(y) for y in range(2014, 2027)]
num("ShareUMinYr", CS.loc[yrs, "share_u"].min(), "{:.2f}"); num("ShareUMaxYr", CS.loc[yrs, "share_u"].max(), "{:.2f}")
num("ShareUTwentyFour", CS.loc["2024", "share_u"], "{:.2f}")
lines = []
for g, gl in SUB + [("all", "All, May 2013--Nov 2026")]:
    lines.append(f"{gl} & {int(CS.loc[g, 'n']):,} & {CS.loc[g, 'sd_dj']:.2f} & {CS.loc[g, 'share_u']:.2f} & "
                 f"{CS.loc[g, 'corr_uv']:.2f} & {tex(cp(g, 'jisdor_cum_1'), '{:.2f}')} & ({cp(g, 'jisdor_cum_1', 'se'):.2f}) & "
                 f"{tex(cp(g, 'jisdor_cum_5'), '{:.2f}')} & ({cp(g, 'jisdor_cum_5', 'se'):.2f}) & "
                 f"{tex(cp(g, 'ecb_reversal'), '{:.2f}')} & ({cp(g, 'ecb_reversal', 'se'):.2f}) \\\\")
    if g == "new_window":
        lines.append("\\addlinespace")
(TAB / "tab_clocks.tex").write_text("\n".join(lines) + "\n")

# nowcast
for g, gt in (("all", "All"), ("pre_dndf", "Pre"), ("dndf", "Dndf"), ("new_window", "New")):
    for m, mt in (("raw_gap", "Raw"), ("gap_ols", "GapOls"), ("full", "Full")):
        num(f"Nc{mt}{gt}", cn(g, m, "rel_mae"), "{:.2f}")
        num(f"NcHit{mt}{gt}", 100 * cn(g, m, "direction_hit"), "{:.0f}")
    num(f"NcRwIdr{gt}", cn(g, "rw", "mae_idr"), "{:.0f}")
    num(f"NcFullIdr{gt}", cn(g, "full", "mae_idr"), "{:.0f}")
    txt(f"NcN{gt}", f"{int(cn(g, 'rw', 'n')):,}")
yr = CN[CN.group.str.fullmatch(r"\d{4}") & (CN.model == "full")]
num("NcFullYrMin", yr.rel_mae.min(), "{:.2f}"); num("NcFullYrMax", yr.rel_mae.max(), "{:.2f}")
yr_raw = CN[CN.group.str.fullmatch(r"\d{4}") & (CN.model == "raw_gap")]
num("NcRawYrMin", yr_raw.rel_mae.min(), "{:.2f}"); num("NcRawYrMax", yr_raw.rel_mae.max(), "{:.2f}")
num("NcHitYrMin", 100 * yr.direction_hit.min(), "{:.0f}"); num("NcHitYrMax", 100 * yr.direction_hit.max(), "{:.0f}")
num("NcDmMaxYr", max(yr.dm_p_one.max(), yr_raw.dm_p_one.max()), "{:.3f}")
txt("NcFirstYear", yr.group.min()); txt("NcLastYear", yr.group.max())
num("NcGapCoefLast", DC["nowcast_gap_coef_last"], "{:.2f}")
lines = []
for g, gl in (("pre_dndf", "Jun 2015--Oct 2018"), ("dndf", "Nov 2018--Mar 2026"), ("new_window", "Apr--Nov 2026"),
              ("all", "All")):
    cells = [f"{int(cn(g, 'rw', 'n')):,}", f"{cn(g, 'rw', 'mae_idr'):.1f}"]
    for m in ("raw_gap", "gap_ols", "full"):
        cells += [f"{cn(g, m, 'rel_mae'):.2f}", f"{100 * cn(g, m, 'direction_hit'):.0f}"]
    cells.append(pfmt(cn(g, "full", "dm_p_one")))
    if g == "all":
        lines.append("\\addlinespace")
    lines.append(f"{gl} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_nowcast.tex").write_text("\n".join(lines) + "\n")

# FOMC
txt("NFomc", str(DC["n_fomc"]))
num("FomcSdBp", DC["fomc_sd_bp"]["mp"], "{:.1f}")
num("FomcCbiSdBp", DC["fomc_sd_bp"]["cbi"], "{:.1f}")
txt("FomcFirst", pd.Timestamp(DC["fomc_first"]).strftime("%B %Y")); txt("FomcLast", pd.Timestamp(DC["fomc_last"]).strftime("%B %Y"))
for s, st in (("jisdor", "Jis"), ("ecb", "Ecb"), ("jisdor_minus_ecb", "Diff")):
    for k in (0, 1, 3):
        r = CF[(CF.series == s) & (CF.fixings_after == k)].iloc[0]
        num(f"Fomc{st}{k}", r.b_mp, "{:.2f}"); num(f"Fomc{st}{k}Se", r.se_mp, "{:.2f}")
        num(f"FomcCbi{st}{k}", r.b_cbi, "{:.2f}"); num(f"FomcCbi{st}{k}Se", r.se_cbi, "{:.2f}")

# ---------------------------------------------------------------------------
# Block D: monthly BVAR
# ---------------------------------------------------------------------------
HM = cfg["monthly_bvar"]["horizons_months"]
for h in HM:
    for m, mt in (("bvar7", "Bvar"), ("bvar7_uncond", "Uncond"), ("bvar5_market", "Market"), ("rw_eom", "Eom")):
        num(f"{mt}{h}", d(h, m), "{:.2f}")
        num(f"{mt}{h}P", d(h, m, "dm_p_one"), "{:.2f}")
    num(f"MonthlyRwMae{h}", d(h, "rw", "mae"), "{:.2f}")
txt("NBvarOrigins", str(DD["n_origins"])); txt("BvarUnstable", str(DD["unstable_fits"]))
num("BvarMaxMod", DD["max_modulus_quantiles"][-1], "{:.4f}")
num("EomOneP", d(1, "rw_eom", "dm_p_one"), "{:.3f}")
for g, gt in (("post_gfc", "PostGfc"), ("tightening", "Tight"), ("recent", "Recent")):
    for h in (12, 24):
        r = DS[(DS.model == "bvar7") & (DS.period == g) & (DS.h == h)]
        num(f"Bvar{gt}{h}", float(r.rel_mae.iloc[0]), "{:.2f}")
lines = []
for h in HM:
    cells = [str(int(d(h, "rw", "n"))), f"{d(h, 'rw', 'mae'):.2f}"]
    for m in ("bvar7", "bvar7_uncond", "bvar5_market", "rw_eom"):
        cells += [f"{d(h, m):.2f}", pfmt(d(h, m, "dm_p_one"))]
    lines.append(f"{h} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_bvar.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block E: register
# ---------------------------------------------------------------------------
txt("RegCreated", RJ["created_utc"].replace("T", " ").replace("Z", " UTC"))
txt("RegFile", RJ["file"].replace("_", "\\_"))
txt("RegShaShort", RJ["sha256"][:16])
txt("RegEcbOrigin", pd.Timestamp(RJ["information_set"]["ecb"]).strftime("%-d %B %Y"))
txt("RegJisOrigin", pd.Timestamp(RJ["information_set"]["jisdor"]).strftime("%-d %B %Y"))
rw_reg = R[(R.model == "rw") & R.registered]
for c, tag in (("ecb", "Ecb"), ("jisdor", "Jis")):
    r = rw_reg[(rw_reg.clock == c) & (rw_reg.h == 250)].iloc[0]
    num(f"Reg{tag}Point", r.point, "{:,.0f}")
    num(f"Reg{tag}Lo", r.q025, "{:,.0f}"); num(f"Reg{tag}Hi", r.q975, "{:,.0f}")
    num(f"Reg{tag}LoEighty", r.q100, "{:,.0f}"); num(f"Reg{tag}HiEighty", r.q900, "{:,.0f}")
    num(f"Reg{tag}Med", r.q500, "{:,.0f}")
    txt(f"Reg{tag}Target", pd.Timestamp(r.indicative_target).strftime("%B %Y"))
    txt(f"Reg{tag}Method", METH[r.band_method].replace("$", "\\$") if False else METH[r.band_method])
    cb = R[(R.clock == c) & (R.h == 250) & (R.model == "combination")].iloc[0]
    num(f"Reg{tag}Comb", cb.point, "{:,.0f}")
lines = []
for c in ("ecb", "jisdor"):
    x = R[(R.clock == c) & R.registered]
    first = True
    for h in sorted(x.h.unique()):
        r = x[(x.h == h) & (x.model == "rw")].iloc[0]
        cb = x[(x.h == h) & (x.model == "combination")].iloc[0]
        lab = (CLOCKS[c] + ", " + pd.Timestamp(r.origin).strftime("%-d %b %Y")) if first else ""
        first = False
        lines.append(f"{lab} & {h} & {pd.Timestamp(r.indicative_target).strftime('%-d %b %Y')} & {r.point:,.0f} & "
                     f"{r.q100:,.0f}--{r.q900:,.0f} & {r.q025:,.0f}--{r.q975:,.0f} & {METH_SHORT[r.band_method]} & {cb.point:,.0f} \\\\")
    if c == "ecb":
        lines.append("\\addlinespace")
(TAB / "tab_register.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
# Figure 1: data
fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.6), gridspec_kw={"height_ratios": [1.4, 1]}, sharex=True)
ax[0].plot(ecb.index, ecb.values, color=PAL[0], lw=1.0, label="ECB clock (BIS daily, 14:15 CET)")
ax[0].plot(jis.index, jis.values, color=PAL[1], lw=1.0, label="JISDOR (Bank Indonesia, Jakarta)")
ax[0].set_ylabel("Rupiah per US dollar")
ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("(a) USD/IDR on two clocks", loc="left")
ax[1].plot(gap.index, gap.values, color=PAL[0], lw=0.7)
ax[1].axhline(0, color=INK2, lw=0.6)
for dt, lab in (("2018-11-01", "DNDF"), ("2026-04-01", "New window")):
    ax[1].axvline(pd.Timestamp(dt), color=INK2, lw=0.7, ls=":")
    ax[1].text(pd.Timestamp(dt), ax[1].get_ylim()[1] * 0.85, lab + " ", fontsize=7, color=INK2, ha="right")
ax[1].set_ylabel("Percent")
ax[1].set_title("(b) ECB-time rate minus same-day JISDOR", loc="left")
save(fig, "fig1_data")

# Figure 2: relative MAE by horizon
show = ["uip", "ppp_pull", "momentum", "drift", "global_ridge", "fed_reg", "combination"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for i, c in enumerate(("ecb", "jisdor")):
    for j, m in enumerate(show):
        y = [a(c, h, m) for h in HZ]
        ax[i].plot(range(len(HZ)), y, color=PAL[j], marker="o", ms=3.5, lw=1.3, label=LABEL[m])
    ax[i].axhline(1, color=INK, lw=0.8)
    ax[i].set_xticks(range(len(HZ)), [str(h) for h in HZ])
    ax[i].set_xlabel("Horizon (fixings)")
    ax[i].set_title(f"({'ab'[i]}) {CLOCKS[c]}", loc="left")
ax[0].set_ylabel("MAE relative to the random walk")
ax[0].set_ylim(0.8, 1.65)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
save(fig, "fig2_point")

# Figure 3: 95% coverage of random-walk bands
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for i, c in enumerate(("ecb", "jisdor")):
    for j, mth in enumerate(("gauss_ewma", "emp_ewma", "emp_long", "garch_t", "drift_unc")):
        y = [b(c, h, mth, "cov95") for h in HZ]
        ax[i].plot(range(len(HZ)), y, color=PAL[j], marker="o", ms=3.5, lw=1.3, label=METH[mth])
    ax[i].axhline(0.95, color=INK, lw=0.8, ls="--")
    ax[i].set_xticks(range(len(HZ)), [str(h) for h in HZ])
    ax[i].set_xlabel("Horizon (fixings)")
    ax[i].set_title(f"({'ab'[i]}) {CLOCKS[c]}", loc="left")
ax[0].set_ylabel("Coverage of the 95% band")
ax[0].set_ylim(0.45, 1.02)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
save(fig, "fig3_bands")

# Figure 4: pass-through and nowcast by year
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
for j, (g, gl) in enumerate(SUB):
    ks = cfg["clocks"]["passthrough_horizons"]
    y = np.array([cp(g, f"jisdor_cum_{k}") for k in ks])
    s = np.array([cp(g, f"jisdor_cum_{k}", "se") for k in ks])
    off = (j - 1.5) * 0.08
    ax[0].errorbar(np.array(ks) + off, y, yerr=1.645 * s, color=PAL[j], marker="o", ms=3.5, lw=1.2,
                   capsize=0, elinewidth=0.8, label=gl)
ax[0].axhline(1, color=INK, lw=0.8)
ax[0].axhline(0, color=INK2, lw=0.6)
ax[0].set_xlabel("JISDOR fixings after the gap")
ax[0].set_ylabel("Cumulative pass-through")
ax[0].set_title("(a) Pass-through of the ECB-time gap", loc="left")
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
yrs_ = [int(y) for y in yr.group]
for j, (m, lab) in enumerate((("raw_gap", "Raw gap"), ("full", "Rolling regression"))):
    z = CN[CN.group.str.fullmatch(r"\d{4}") & (CN.model == m)]
    ax[1].plot([int(y) for y in z.group], z.rel_mae, color=PAL[j], marker="o", ms=3.5, lw=1.2, label=lab)
ax[1].axhline(1, color=INK, lw=0.8)
ax[1].set_ylim(0.5, 1.05)
ax[1].set_xticks(yrs_[::2])
ax[1].set_ylabel("MAE relative to the random walk")
ax[1].set_title("(b) 08:30 WIB nowcast of JISDOR, by year", loc="left")
ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
ax[1].set_xlabel("Year of the fixing")
fig.tight_layout()
save(fig, "fig4_clocks")

# Figure 5: FOMC on two clocks
fig, ax = plt.subplots(figsize=(4.2, 2.8))
for j, (s, lab) in enumerate((("jisdor", "JISDOR"), ("ecb", "ECB clock"))):
    z = CF[CF.series == s].sort_values("fixings_after")
    x = z.fixings_after.to_numpy() + (j - 0.5) * 0.12
    ax.errorbar(x, z.b_mp, yerr=1.645 * z.se_mp, color=PAL[j], marker="o", ms=4, lw=1.2, capsize=0,
                elinewidth=0.8, label=lab)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks([0, 1, 2, 3], ["First fixing\nafter", "+1", "+2", "+3"])
ax.set_ylabel("Percent per s.d. policy shock")
ax.legend(frameon=False, loc="lower right")
save(fig, "fig5_fomc")

# Figure 6: monthly BVAR
fig, ax = plt.subplots(figsize=(4.4, 2.9))
for j, (m, lab) in enumerate((("bvar7", "BVAR, ragged edge filled"), ("bvar7_uncond", "BVAR, ragged edge ignored"),
                              ("bvar5_market", "BVAR, market variables only"), ("rw_eom", "Random walk, end-of-month fixing"))):
    ax.plot(range(len(HM)), [d(h, m) for h in HM], color=PAL[j], marker="o", ms=3.5, lw=1.3, label=lab)
ax.axhline(1, color=INK, lw=0.8)
ax.set_xticks(range(len(HM)), [str(h) for h in HM])
ax.set_xlabel("Horizon (months)")
ax.set_ylabel("MAE relative to the monthly random walk")
ax.legend(frameon=False, fontsize=7, loc="upper right")
save(fig, "fig6_bvar")

# Figure 7: registered forecasts (ECB clock and JISDOR)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
for i, c in enumerate(("ecb", "jisdor")):
    s = ecb if c == "ecb" else jis
    hist = s.loc[s.index[-1] - pd.Timedelta(days=730):]
    ax[i].plot(hist.index, hist.values, color=INK2, lw=0.9, label="History")
    x = R[(R.clock == c) & R.registered & (R.model == "rw")].sort_values("h")
    t = pd.to_datetime(x.indicative_target)
    ax[i].vlines(t, x.q025, x.q975, color=PAL[0], lw=1.2, alpha=0.45, label="95% band")
    ax[i].vlines(t, x.q100, x.q900, color=PAL[0], lw=3.0, label="80% band")
    ax[i].plot(t, x.point, "o", color=PAL[0], ms=3.5, label="Random walk (official)")
    cb = R[(R.clock == c) & R.registered & (R.model == "combination")].sort_values("h")
    ax[i].plot(pd.to_datetime(cb.indicative_target), cb.point, "D", color=PAL[1], ms=3.5,
               label="Combination (shadow)")
    ax[i].set_title(f"({'ab'[i]}) {CLOCKS[c]}, origin {pd.Timestamp(x.origin.iloc[0]).strftime('%-d %b %Y')}", loc="left")
    ax[i].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax[i].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax[0].set_ylabel("Rupiah per US dollar")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=7)
save(fig, "fig7_register")

# percentage gains quoted in words
num("UipEcbGainPct", 100 * (1 - a("ecb", 250, "uip")), "{:.0f}")
num("CovEmpRecentEcbTwoFiftyPct", 100 * b("ecb", 250, "emp_ewma", "cov95"), "{:.0f}")
num("NcFullAllGainPct", 100 * (1 - cn("all", "full", "rel_mae")), "{:.0f}")
num("EomOneGainPct", 100 * (1 - d(1, "rw_eom")), "{:.0f}")
num("EomThreeGainPct", 100 * (1 - d(3, "rw_eom")), "{:.0f}")
num("FallbackEcbMax", 100 * A[(A.clock == "ecb") & (A.h == 250)].fallback_share.max(), "{:.0f}")
num("FallbackJisMax", 100 * A[(A.clock == "jisdor") & (A.h == 250)].fallback_share.max(), "{:.0f}")
num("FallbackJisMin", 100 * A[(A.clock == "jisdor") & (A.h == 250) & (A.fallback_share > 0)].fallback_share.min(), "{:.0f}")
Pe = C.build_panel("ecb").loc["2008":]
num("DiffMin", (Pe["bi"] - Pe["effr"]).min(), "{:.2f}")
num("DiffMean", (Pe["bi"] - Pe["effr"]).mean(), "{:.1f}")

# ---------------------------------------------------------------------------
# numbers.tex
# ---------------------------------------------------------------------------
with open(HERE / "numbers.tex", "w") as f:
    f.write("% generated by make_figures.py; do not edit\n")
    for k, v in sorted(NUM.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(NUM)} macros, {len(list(TAB.glob('*.tex')))} tables, {len(list(FIG.glob('*.pdf')))} figures")
