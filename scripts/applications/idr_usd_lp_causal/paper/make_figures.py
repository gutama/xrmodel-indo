"""
Figures, tables and in-text numbers for the working paper (paper.tex).

Reads the block outputs in ../outputs/ (written by replicate.py) and the
staged data, and writes
  figures/*.pdf      vector figures
  tables/*.tex       booktabs table bodies, \\tabinput by paper.tex
  numbers.tex        \\newcommand macros for numbers quoted in the text

Every number in the paper's text, tables and figures comes from here, so a
rerun of replicate.py followed by this script and latexmk rebuilds the paper.

Run from the repository root:
    .venv/bin/python -I scripts/applications/idr_usd_lp_causal/paper/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path.insert(0, str(APP))
import common as C  # noqa: E402

OUT = APP / "outputs"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# same validated palette and style as the companion BVAR paper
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
EPISODES = [("2008-07-01", "2009-03-31"), ("2013-05-01", "2013-12-31"),
            ("2018-04-01", "2018-10-31"), ("2020-02-01", "2020-06-30")]

NUM: dict[str, str] = {}


def tex(v: float, fmt: str) -> str:
    s = fmt.format(v)
    if float(s) == 0:          # no "-0.00" or "+0.00"
        s = s.lstrip("+-")
    # \ensuremath{-} is a true minus sign in text and still valid inside $...$
    return s.replace("-", "\\ensuremath{-}")


def num(name: str, value: float, fmt: str = "{:.1f}") -> str:
    """Register \\<name> (signed, minus typeset) and \\<name>Abs (magnitude)."""
    NUM[name] = tex(value, fmt)
    NUM[name + "Abs"] = fmt.format(abs(value))
    return NUM[name]


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def jload(name: str) -> dict:
    return json.loads((OUT / name).read_text())


cfg = C.load_config()

# ---------------------------------------------------------------------------
# Load block outputs
# ---------------------------------------------------------------------------
LA = pd.read_csv(OUT / "a_fed_lp.csv")
AR = pd.read_csv(OUT / "a_fed_ar.csv")
DA = jload("a_fed_diag.json")
EB = pd.read_csv(OUT / "b_event_idr.csv")
PB = pd.read_csv(OUT / "b_event_peers.csv")
BB = pd.read_csv(OUT / "b_event_by_currency.csv")
EVB = pd.read_csv(OUT / "b_event_idr_events.csv", parse_dates=["event"])
DB = jload("b_event_diag.json")
LC = pd.read_csv(OUT / "c_state_lp.csv")
DC = pd.read_csv(OUT / "c_state_diff.csv")
JC = jload("c_state_diag.json")
SC_ST = pd.read_csv(OUT / "c_states.csv", index_col=0, parse_dates=True)
RD = pd.read_csv(OUT / "d_bi_rule.csv")
LD = pd.read_csv(OUT / "d_bi_lp.csv")
JD = jload("d_bi_diag.json")
SD = pd.read_csv(OUT / "d_bi_shocks.csv", index_col=0, parse_dates=True)
JE = jload("e_dndf_diag.json")
PE = pd.read_csv(OUT / "e_sc_path.csv", index_col=0, parse_dates=True)
GE = pd.read_csv(OUT / "e_sc_placebo_gaps.csv", index_col=0, parse_dates=True)
PLE = pd.read_csv(OUT / "e_sc_placebos.csv")
M = C.monthly(cfg, start="2006-01")


def row(L, spec, shock, var, h) -> pd.Series:
    r = L[(L.spec == spec) & (L.shock == shock) & (L.variable == var) & (L.h == h)]
    if len(r) != 1:
        raise KeyError((spec, shock, var, h, len(r)))
    return r.iloc[0]


def path(L, spec, shock, var) -> pd.DataFrame:
    return L[(L.spec == spec) & (L.shock == shock) & (L.variable == var)].sort_values("h")


def lpnum(prefix: str, L, spec, shock, var, h, fmt="{:.2f}") -> None:
    r = row(L, spec, shock, var, h)
    num(prefix, r["median"], fmt)
    num(prefix + "Lo", r["lo90"], fmt)
    num(prefix + "Hi", r["hi90"], fmt)


def ev(spec, term, sample="2006-2026") -> pd.Series:
    r = EB[(EB.spec == spec) & (EB.term == term) & (EB["sample"] == sample)]
    return r.iloc[0]


# ---------------------------------------------------------------------------
# Sample, shocks, first stage
# ---------------------------------------------------------------------------
H = int(LA.h.max())
NUM["NMonths"] = str(DA["n_months"])
NUM["NMonthsEff"] = str(int(row(LA, "baseline", "mp", "idr", 0)["n_obs"]))
NUM["Horizon"] = str(H)
num("MpSdBp", DA["shock_sd_bp"]["shock"])
num("CbiSdBp", DA["shock_sd_bp"]["info_shock"])
num("CorrMpCbi", DA["corr_mp_cbi"], "{:.2f}")
# first stage: horizon-matched (the AR routine's), base dataset
FS = AR[AR.variable == "idr"].sort_values("h")
num("FirstStageF", DA["first_stage_by_horizon_F"]["h0"])
num("FirstStageFMin", DA["first_stage_by_horizon_F"]["min"])
num("FirstStageFMax", DA["first_stage_by_horizon_F"]["max"])
num("FirstStageFLib", DA["first_stage"]["idr,bi_rate,reserves,cpi,vix,us2y"]["F"])
num("FirstStageFOldLib", DA["first_stage_first_draft_controls"]["F_lib"])
num("FirstStageFOldAr", DA["first_stage_first_draft_controls"]["F_ar_h0"])
num("FirstStageFCds", AR[(AR.variable == "cds") & (AR.h == 0)].iloc[0].first_stage_t2)
num("FirstStageFFxi", AR[(AR.variable == "fxi_cum") & (AR.h == 0)].iloc[0].first_stage_t2)
num("GammaBp", 100 * FS.iloc[0].first_stage_coef)
num("GammaBpMin", 100 * FS.first_stage_coef.min()); num("GammaBpMax", 100 * FS.first_stage_coef.max())
NUM["NIvFirst"] = str(int(FS.iloc[0].n_obs)); NUM["NIvLast"] = str(int(FS.iloc[-1].n_obs))
lines = []
for h in [0, 1, 3, 6, 12, 18, 24]:
    a = FS[FS.h == h].iloc[0]
    lines.append(f"{h} & {int(a.n_obs)} & {100 * a.first_stage_coef:.2f} & ({100 * a.first_stage_se:.2f}) & "
                 f"{a.first_stage_t2:.1f} \\\\")
(TAB / "tab_firststage.tex").write_text("\n".join(lines) + "\n")
num("BsSdBp", DA["bs_sd_bp"])
NUM["NCdsObs"] = str(int(row(LA, "baseline", "mp", "cds", 0)["n_obs"]))

# ---------------------------------------------------------------------------
# Block B: event study
# ---------------------------------------------------------------------------
NUM["NEvents"] = str(DB["n_events"])
num("EvMpSdBp", DB["event_sd_bp"]["mp"])
num("EvCbiSdBp", DB["event_sd_bp"]["cbi"])
num("EvIdrSd", DB["idr_sd_one_day_change_pct"], "{:.2f}")
r = ev("idr_one_day", "mp_s")
num("EvMp", r.coef, "{:.2f}"); num("EvMpSe", r.se, "{:.2f}"); num("EvMpT", r.t)
num("EvRtwo", 100 * r.r2, "{:.0f}")
r = ev("idr_one_day", "cbi_s")
num("EvCbi", r.coef, "{:.2f}"); num("EvCbiSe", r.se, "{:.2f}"); num("EvCbiT", r.t)
num("EvMpTwo", ev("idr_two_day", "mp_s").coef, "{:.2f}")
num("EvPcOne", ev("idr_one_day_pc1", "pc1_s").coef, "{:.2f}")
r = ev("idr_placebo_pre_window", "mp_s")
num("EvPlacebo", r.coef, "{:.2f}"); num("EvPlaceboT", r.t)
r = ev("idr_one_day", "mp_s", "restricted")
num("EvMpRestr", r.coef, "{:.2f}"); num("EvMpRestrSe", r.se, "{:.2f}"); NUM["EvNRestr"] = str(int(r.n))
num("EvPlaceboRestr", ev("idr_placebo_pre_window", "mp_s", "restricted").coef, "{:.2f}")
r = ev("idr_post_minus_pre", "post_mp")
num("EvPostMinusPre", r.coef, "{:.2f}"); num("EvPostMinusPreSe", r.se, "{:.2f}")
num("EvPostMinusPreLo", r.coef - 1.645 * r.se, "{:.2f}"); num("EvPostMinusPreHi", r.coef + 1.645 * r.se, "{:.2f}")
r = ev("idr_bs_common", "bs_mps_orth_c", "common_2006_2023")
num("EvBs", r.coef, "{:.2f}"); num("EvBsSe", r.se, "{:.2f}"); NUM["EvNCommon"] = str(int(r.n))
r = ev("idr_bs_mps_common", "bs_mps_c", "common_2006_2023")
num("EvBsMps", r.coef, "{:.2f}"); num("EvBsMpsSe", r.se, "{:.2f}")
r = ev("idr_jk_common", "mp_c", "common_2006_2023")
num("EvJkCommon", r.coef, "{:.2f}"); num("EvJkCommonSe", r.se, "{:.2f}")
num("EvBsPlacebo", ev("idr_bs_common_placebo", "bs_mps_orth_c", "common_2006_2023").coef, "{:.2f}")
num("BsCommonSdBp", DB["bs_common_sd_bp"]["bs_mps_orth"]); num("JkCommonSdBp", DB["bs_common_sd_bp"]["mp"])
NUM["BsCommonLast"] = pd.Timestamp(DB["bs_common_last"]).strftime("%B %Y")
NUM["NWithinFix"] = str(DB["n_within_15min_of_fixing"])
NUM["NPreEarlier"] = str(DB["n_pre_fixing_on_earlier_date"])
num("EvMpPre", ev("idr_one_day", "mp_s", "pre_2018m11").coef, "{:.2f}")
num("EvMpPost", ev("idr_one_day", "mp_s", "post_2018m11").coef, "{:.2f}")
NUM["EvNPre"] = str(int(ev("idr_one_day", "mp_s", "pre_2018m11").n))
NUM["EvNPost"] = str(int(ev("idr_one_day", "mp_s", "post_2018m11").n))
us = ev("us2y_event_bp", "mp_s")
num("EvUsTwoBp", us.coef)
num("EvUsTwoCbiBp", ev("us2y_event_bp", "cbi_s").coef)
num("EvPerTwentyFive", ev("idr_one_day", "mp_s").coef * 25 / us.coef)
pk = PB[PB.spec == "panel_fixing"].set_index("term")
p2 = PB[PB.spec == "panel_two_day"].set_index("term")
num("PanelMp", pk.loc["mp_s", "coef"], "{:.2f}")
num("PanelIdrMp", pk.loc["idr_mp", "coef"], "{:.2f}"); num("PanelIdrMpSe", pk.loc["idr_mp", "se"], "{:.2f}")
NUM["PanelN"] = f"{int(pk.loc['mp_s', 'n']):,}".replace(",", "{,}")
num("PanelTwoMp", p2.loc["mp_s", "coef"], "{:.2f}")
num("PanelTwoIdrMp", p2.loc["idr_mp", "coef"], "{:.2f}"); num("PanelTwoIdrMpSe", p2.loc["idr_mp", "se"], "{:.2f}")
NUM["PanelTwoN"] = f"{int(p2.loc['mp_s', 'n']):,}".replace(",", "{,}")
by = BB[(BB.term == "mp_s") & (BB.window == "fixing")].set_index("ccy")
by2 = BB[(BB.term == "mp_s") & (BB.window == "two_day")].set_index("ccy")
rank = by.coef.rank(ascending=False)
NUM["IdrRankMp"] = str(int(rank["IDR"]))
NUM["NCcyPanel"] = str(len(by)); NUM["NCcyPanelTwo"] = str(len(by2))
NUM["IdrRankMpTwo"] = str(int(by2.coef.rank(ascending=False)["IDR"]))
num("PeerMpMin", by.coef.min(), "{:.2f}"); num("PeerMpMax", by.coef.max(), "{:.2f}")
num("PeerMpMedian", by.coef.median(), "{:.2f}")

# event table
lines = []
spec_rows = [
    ("Rupiah, fixing to fixing", "idr_one_day", "2006-2026", ("mp_s", "cbi_s")),
    ("Rupiah, two fixings", "idr_two_day", "2006-2026", ("mp_s", "cbi_s")),
    ("Rupiah, restricted sample", "idr_one_day", "restricted", ("mp_s", "cbi_s")),
    ("Rupiah, to Oct 2018", "idr_one_day", "pre_2018m11", ("mp_s", "cbi_s")),
    ("Rupiah, from Nov 2018", "idr_one_day", "post_2018m11", ("mp_s", "cbi_s")),
    ("\\quad Difference, from Nov 2018 minus to Oct 2018", "idr_post_minus_pre", "2006-2026", ("post_mp", "post_cbi")),
    ("Placebo: the two fixings before", "idr_placebo_pre_window", "2006-2026", ("mp_s", "cbi_s")),
    ("US 2-year yield (bp), announcement day", "us2y_event_bp", "2006-2026", ("mp_s", "cbi_s")),
]
for lab, spec, sample, (t1, t2) in spec_rows:
    a = EB[(EB.spec == spec) & (EB["sample"] == sample)].set_index("term")
    mp_, cb_ = a.loc[t1], a.loc[t2]
    lines.append(f"{lab} & {tex(mp_.coef, '{:+.2f}')} & ({mp_.se:.2f}) & {tex(cb_.coef, '{:+.2f}')} & "
                 f"({cb_.se:.2f}) & {int(mp_.n)} & {mp_.r2:.2f} \\\\")
lines.append("\\midrule")
lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{Same {NUM['EvNCommon']} announcements, 2006--2023; "
             f"shocks per s.d.\\ on these dates}}}} \\\\")
a = EB[EB.spec == "idr_jk_common"].set_index("term")
lines.append(f"\\quad Jaroci\\'nski--Karadi & {tex(a.loc['mp_c'].coef, '{:+.2f}')} & ({a.loc['mp_c'].se:.2f}) & "
             f"{tex(a.loc['cbi_c'].coef, '{:+.2f}')} & ({a.loc['cbi_c'].se:.2f}) & {int(a.loc['mp_c'].n)} & {a.loc['mp_c'].r2:.2f} \\\\")
for lab, spec, term in [("Bauer--Swanson, orthogonalised", "idr_bs_common", "bs_mps_orth_c"),
                        ("Bauer--Swanson, unadjusted", "idr_bs_mps_common", "bs_mps_c")]:
    b_ = EB[EB.spec == spec].set_index("term").loc[term]
    lines.append(f"\\quad {lab} & {tex(b_.coef, '{:+.2f}')} & ({b_.se:.2f}) & & & {int(b_.n)} & {b_.r2:.2f} \\\\")
lines.append("\\midrule")
for lab, P, n_ in [(f"Panel, {len(by)} ECB-sourced currencies, fixing to fixing", pk, NUM["PanelN"]),
                   (f"Panel, {len(by2)} currencies, two calendar days", p2, NUM["PanelTwoN"])]:
    lines.append(f"{lab} & {tex(P.loc['mp_s','coef'], '{:+.2f}')} & ({P.loc['mp_s','se']:.2f}) & "
                 f"{tex(P.loc['cbi_s','coef'], '{:+.2f}')} & ({P.loc['cbi_s','se']:.2f}) & {n_} & {P.loc['mp_s','r2']:.2f} \\\\")
    lines.append(f"\\quad Rupiah $\\times$ shock & {tex(P.loc['idr_mp','coef'], '{:+.2f}')} & ({P.loc['idr_mp','se']:.2f}) & "
                 f"{tex(P.loc['idr_cbi','coef'], '{:+.2f}')} & ({P.loc['idr_cbi','se']:.2f}) & & \\\\")
(TAB / "tab_event.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block A: LP and LP-IV
# ---------------------------------------------------------------------------
lpnum("IdrMpImpact", LA, "baseline", "mp", "idr", 0)
lpnum("IdrMpOne", LA, "baseline", "mp", "idr", 1)
lpnum("IdrMpSix", LA, "baseline", "mp", "idr", 6)
lpnum("IdrMpTwelve", LA, "baseline", "mp", "idr", 12)
lpnum("IdrMpEighteen", LA, "baseline", "mp", "idr", 18)
lpnum("UsMpImpact", LA, "baseline", "mp", "us2y", 0)
lpnum("BiMpEighteen", LA, "baseline", "mp", "bi_rate", 18)
lpnum("BiMpTwelve", LA, "baseline", "mp", "bi_rate", 12)
lpnum("ResMpOne", LA, "baseline", "mp", "reserves", 1)
lpnum("ResMpSix", LA, "baseline", "mp", "reserves", 6)
lpnum("VixMpSix", LA, "baseline", "mp", "vix", 6)
lpnum("CpiMpSix", LA, "baseline", "mp", "cpi", 6)
lpnum("CpiMpEighteen", LA, "baseline", "mp", "cpi", 18)
lpnum("FxiMpOne", LA, "baseline", "mp", "fxi_cum", 1)
lpnum("IdrCbiImpact", LA, "baseline", "cbi", "idr", 0)
lpnum("IdrCbiThree", LA, "baseline", "cbi", "idr", 3)
lpnum("UsCbiThree", LA, "baseline", "cbi", "us2y", 3)
lpnum("ResCbiImpact", LA, "baseline", "cbi", "reserves", 0)
lpnum("VixCbiImpact", LA, "baseline", "cbi", "vix", 0)
lpnum("FxiCbiImpact", LA, "baseline", "cbi", "fxi_cum", 0)
lpnum("BiCbiSix", LA, "baseline", "cbi", "bi_rate", 6)
# implied monthly impact from the daily estimate, per monthly s.d.
num("ImpliedMonthlyImpact", ev("idr_one_day", "mp_s").coef * DA["shock_sd_bp"]["shock"] / DB["event_sd_bp"]["mp"], "{:.2f}")


def arnum(prefix, var, h, fmt="{:.2f}"):
    """Horizon-matched LP-IV point (same first stage as the AR set), AR and Wald 90%."""
    a = AR[(AR.variable == var) & (AR.h == h)].iloc[0]
    num(prefix, a.iv_point, fmt)
    num(prefix + "ArLo", a.ar90_lo, fmt)
    num(prefix + "ArHi", a.ar90_hi, fmt)
    num(prefix + "DmLo", a.iv_point - 1.645 * a.iv_se, fmt)
    num(prefix + "DmHi", a.iv_point + 1.645 * a.iv_se, fmt)
    if a.ar90_kind != "bounded":
        NUM[prefix + "ArKind"] = a.ar90_kind


arnum("IvIdrOne", "idr", 1)
arnum("IvIdrTwelve", "idr", 12)
arnum("IvIdrEighteen", "idr", 18)
arnum("IvBiTwelve", "bi_rate", 12)
arnum("IvBiEighteen", "bi_rate", 18)
arnum("IvResOne", "reserves", 1)
arnum("IvCpiEighteen", "cpi", 18)
NUM["ArBoundedIdr"] = "all" if (AR[AR.variable == "idr"].ar90_kind == "bounded").all() else "not all"


def fmt_ar(a, d=2):
    k = a.ar90_kind
    if k == "bounded":
        return f"[{tex(a.ar90_lo, '{:.' + str(d) + 'f}')}, {tex(a.ar90_hi, '{:.' + str(d) + 'f}')}]"
    if k == "two_rays":
        return (f"$(-\\infty, {tex(a.ar90_lo, '{:.' + str(d) + 'f}')}]\\cup[{tex(a.ar90_hi, '{:.' + str(d) + 'f}')}, \\infty)$")
    if k == "whole_line":
        return "$(-\\infty, \\infty)$"
    return "empty"


# Table: LP-IV with AR sets
HS = [0, 1, 6, 12, 18, 24]
VLAB = {"idr": "Rupiah per dollar (\\%)", "bi_rate": "BI rate (pp)", "reserves": "Reserves (\\%)",
        "cpi": "CPI (\\%)", "cds": "CDS spread (bp)", "fxi_cum": "FX intervention, cum.\\ (US\\$ bn)",
        "vix": "VIX (points)", "us2y": "US 2-year yield (pp)"}
lines = []
for v, d in [("idr", 2), ("bi_rate", 2), ("reserves", 2), ("cpi", 2), ("cds", 1), ("fxi_cum", 2)]:
    pt = [tex(AR[(AR.variable == v) & (AR.h == h)].iloc[0].iv_point, "{:+." + str(d) + "f}") for h in HS]
    ars = [fmt_ar(AR[(AR.variable == v) & (AR.h == h)].iloc[0], d) for h in HS]
    lines.append(f"{VLAB[v]} & " + " & ".join(pt) + " \\\\")
    lines.append(" & " + " & ".join(f"{{\\scriptsize {a}}}" for a in ars) + " \\\\[0.3em]")
(TAB / "tab_lpiv.tex").write_text("\n".join(lines) + "\n")

# Robustness table: rupiah and BI rate under alternative specifications
rob = [("Baseline: lag-augmented LP, 6 lags", "baseline", "mp"),
       ("12 lags", "lags12", "mp"),
       ("Newey--West LP, no lag augmentation", "nw_no_augmentation", "mp"),
       ("JK shock, sample to 2023", "jk_to_2023", "mp"),
       ("Bauer--Swanson shock, sample to 2023", "bauer_swanson", "bs_mps_orth"),
       ("Bayesian LP (shrinkage $\\lambda=1$)", "bayesian_lp", "mp")]
lines = []
for lab, spec, sh in rob:
    cells = []
    for v in ("idr", "bi_rate"):
        for h in (1, 6, 12, 18):
            r = row(LA, spec, sh, v, h)
            sig = r["lo90"] > 0 or r["hi90"] < 0
            c = tex(r["median"], "{:+.2f}")
            cells.append(f"\\textbf{{{c}}}" if sig else c)
    lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_robust.tex").write_text("\n".join(lines) + "\n")
r = row(LA, "bauer_swanson", "bs_mps_orth", "idr", 24)
num("BsIdrTwentyFour", r["median"], "{:.2f}")
num("BsIdrOne", row(LA, "bauer_swanson", "bs_mps_orth", "idr", 1)["median"], "{:.2f}")
num("BlpIdrTwelve", row(LA, "bayesian_lp", "mp", "idr", 12)["median"], "{:.2f}")
num("LagsTwelveIdrEighteen", row(LA, "lags12", "mp", "idr", 18)["median"], "{:.2f}")

# ---------------------------------------------------------------------------
# Block C: state dependence
# ---------------------------------------------------------------------------
RC = JC["reserve_cover_months"]
num("CoverMedian", RC["median"])
num("CoverMin", RC["min"])
num("CoverMax", RC["max"])
num("CoverPTwentyFive", RC["p25_regression_sample"], "{:.2f}")
num("CoverPSeventyFive", RC["p75_regression_sample"], "{:.2f}")
num("WeightPTwentyFive", RC["weight_at_p25"], "{:.2f}")
num("WeightPSeventyFive", RC["weight_at_p75"], "{:.2f}")
num("WeightGap", RC["weight_at_p25"] - RC["weight_at_p75"], "{:.2f}")
num("WeightMin", RC["weight_min"], "{:.2f}"); num("WeightMax", RC["weight_max"], "{:.2f}")
NUM["ThinMonths"] = str(JC["reserve_cover"]["months_state1_gt_half"])
NUM["ForeignMonths"] = str(JC["foreign_era"]["months_state1_gt_half"])
lpnum("ThinIdrZero", LC, "reserve_cover", "mp_thin_cover", "idr", 0)
lpnum("AmpleIdrZero", LC, "reserve_cover", "mp_ample_cover", "idr", 0)
lpnum("ThinIdrOne", LC, "reserve_cover", "mp_thin_cover", "idr", 1)
lpnum("ThinResOne", LC, "reserve_cover", "mp_thin_cover", "reserves", 1)
lpnum("AmpleResZero", LC, "reserve_cover", "mp_ample_cover", "reserves", 0)
lpnum("HighIdrZero", LC, "foreign_era", "mp_high_foreign", "idr", 0)
lpnum("OtherIdrZero", LC, "foreign_era", "mp_other", "idr", 0)


def dnum(prefix, spec, var, h):
    r = DC[(DC.spec == spec) & (DC.variable == var) & (DC.h == h)].iloc[0]
    num(prefix, r["diff"], "{:.2f}")
    num(prefix + "T", r["t"])


def onum(prefix, spec, var, h):
    """Reserve cover at observed p25 vs p75: difference, t, and the two level responses."""
    r = DC[(DC.spec == spec) & (DC.variable == var) & (DC.h == h)].iloc[0]
    num(prefix, r["diff_p25_p75"], "{:.2f}"); num(prefix + "Se", r["se_p25_p75"], "{:.2f}")
    num(prefix + "T", r["t"])
    num(prefix + "Low", r["resp_p25"], "{:.2f}"); num(prefix + "LowSe", r["se_p25"], "{:.2f}")
    num(prefix + "High", r["resp_p75"], "{:.2f}"); num(prefix + "HighSe", r["se_p75"], "{:.2f}")


for v, vn in [("idr", "Idr"), ("reserves", "Res"), ("bi_rate", "Bi")]:
    for h, hn in [(0, "Zero"), (1, "One"), (3, "Three")]:
        onum(f"Obs{vn}{hn}", "reserve_cover", v, h)
        onum(f"ObsGfc{vn}{hn}", "reserve_cover_excl_gfc_covid", v, h)
        onum(f"ObsAll{vn}{hn}", "reserve_cover_excl_all_episodes", v, h)
        onum(f"ObsGfcOnly{vn}{hn}", "reserve_cover_excl_gfc", v, h)
        onum(f"ObsCovid{vn}{hn}", "reserve_cover_excl_covid", v, h)
NUM["NStateRegressors"] = str(3 + 2 * (len(cfg["lp"]["controls"]) * cfg["block_c"]["lags"] + 1 + 2 * cfg["block_c"]["lags"]) + 1)
NUM["NStateObs"] = str(int(DC[(DC.spec == "reserve_cover") & (DC.h == 0)].iloc[0].n))


dnum("DiffCoverIdrZero", "reserve_cover", "idr", 0)
dnum("DiffCoverIdrOne", "reserve_cover", "idr", 1)
dnum("DiffCoverResZero", "reserve_cover", "reserves", 0)
dnum("DiffCoverResOne", "reserve_cover", "reserves", 1)
dnum("DiffCoverIdrTwelve", "reserve_cover", "idr", 12)
dnum("DiffForeignIdrZero", "foreign_era", "idr", 0)
dnum("DiffForeignIdrSix", "foreign_era", "idr", 6)
dnum("DiffForeignIdrTwentyFour", "foreign_era", "idr", 24)
lines = []
for spec, lab, col in [
        ("reserve_cover", f"Reserve cover at its 25th minus its 75th percentile ({NUM['CoverPTwentyFive']} vs {NUM['CoverPSeventyFive']} months)", "diff_p25_p75"),
        ("reserve_cover_excl_gfc_covid", "\\quad same, without shock months in the GFC and COVID episodes", "diff_p25_p75"),
        ("reserve_cover_excl_all_episodes", "\\quad same, without shock months in all four shaded episodes", "diff_p25_p75"),
        ("foreign_era", "High foreign ownership minus other months", "diff")]:
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{lab}}}}} \\\\")
    for v in ("idr", "bi_rate", "reserves"):
        cells = []
        for h in (0, 1, 3, 6):
            r = DC[(DC.spec == spec) & (DC.variable == v) & (DC.h == h)].iloc[0]
            c = f"{tex(r[col], '{:+.2f}')} ({tex(r['t'], '{:.1f}')})"
            cells.append(f"\\textbf{{{c}}}" if abs(r["t"]) >= 1.645 else c)
        lines.append(f"\\quad {VLAB[v]} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_state.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block D: BI policy-rule shocks
# ---------------------------------------------------------------------------
rb = RD[RD.variant == "baseline"].set_index("term")
num("RuleRtwo", JD["baseline"]["r2"], "{:.2f}")
num("RuleRtwoVOne", JD["rule_v1"]["r2"], "{:.2f}")
num("RulePremeet", 100 * rb.loc["d_idr_premeeting", "coef"], "{:.1f}")  # bp per 1% depreciation
num("RulePremeetT", rb.loc["d_idr_premeeting", "t"])
num("RuleFuel", 100 * rb.loc["fuel_hike", "coef"], "{:.0f}")
num("RuleFuelT", rb.loc["fuel_hike", "t"])
num("RuleInfl", 100 * rb.loc["infl_yoy_l1", "coef"], "{:.1f}")
num("RuleSmooth", rb.loc["d_bi_rate_l1", "coef"], "{:.2f}")
num("BiShockSdBp", JD["baseline"]["shock_sd_bp"])
num("ShareChangeMonths", 100 * JD["baseline"]["share_months_nonzero_change"], "{:.0f}")
lpnum("BiIdrImpact", LD, "baseline", "bi_shock", "idr", 0)
lpnum("BiIdrImpactVOne", LD, "rule_v1", "bi_shock", "idr", 0)
lpnum("BiIdrImpactLagged", LD, "lagged_only", "bi_shock", "idr", 0)
lpnum("BiBiThree", LD, "baseline", "bi_shock", "bi_rate", 3)
lpnum("BiBiTwentyFour", LD, "baseline", "bi_shock", "bi_rate", 24)
lpnum("BiCpiImpact", LD, "baseline", "bi_shock", "cpi", 0)
lpnum("BiCpiOne", LD, "baseline", "bi_shock", "cpi", 1)
lpnum("BiCpiOneVOne", LD, "rule_v1", "bi_shock", "cpi", 1)
lpnum("BiUsTwelve", LD, "baseline", "bi_shock", "us2y", 12)
lpnum("BiUsSix", LD, "baseline", "bi_shock", "us2y", 6)
lpnum("BiUsTwelveVOne", LD, "rule_v1", "bi_shock", "us2y", 12)
lpnum("BiFxiSix", LD, "baseline", "bi_shock", "fxi_cum", 6)
lpnum("BiFxiImpact", LD, "baseline", "bi_shock", "fxi_cum", 0)
lpnum("BiResTwelve", LD, "baseline", "bi_shock", "reserves", 12)
lpnum("BiCdsOne", LD, "baseline", "bi_shock", "cds", 1, "{:.1f}")
lines = []
for lab, spec in [("Baseline rule", "baseline"), ("First rule (no same-month global variables, no fuel dummy)", "rule_v1"),
                  ("Baseline rule without pre-meeting window", "lagged_only")]:
    lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{lab}}}}} \\\\")
    for v in ("idr", "bi_rate", "cpi", "us2y"):
        cells = []
        for h in (0, 1, 3, 6, 12, 24):
            r = row(LD, spec, "bi_shock", v, h)
            sig = r["lo90"] > 0 or r["hi90"] < 0
            c = tex(r["median"], "{:+.2f}")
            cells.append(f"\\textbf{{{c}}}" if sig else c)
        lab_v = VLAB[v] + (" [placebo]" if v == "us2y" else "")
        lines.append(f"\\quad {lab_v} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_bi.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Block E: DNDF
# ---------------------------------------------------------------------------
CCY = {"INR": "Indian rupee", "MYR": "Malaysian ringgit", "THB": "Thai baht", "BRL": "Brazilian real",
       "PEN": "Peruvian sol", "CLP": "Chilean peso", "PHP": "Philippine peso", "KRW": "Korean won",
       "TWD": "Taiwan dollar", "MXN": "Mexican peso", "ZAR": "South African rand", "COP": "Colombian peso",
       "PLN": "Polish zloty", "HUF": "Hungarian forint", "CZK": "Czech koruna", "ILS": "Israeli shekel"}
w = sorted(JE["weights"].items(), key=lambda kv: -kv[1])
NUM["ScWeights"] = ", ".join(f"{CCY[k]} ({v:.2f})" for k, v in w if v >= 0.01)
num("ScRmspePre", JE["rmspe_pre"]); num("ScVolPre", JE["mean_actual_pre"]); num("ScVolPost", JE["mean_actual_post"])
num("ScGap", JE["mean_gap_post"], "{:.2f}")
num("ScRatio", JE["ratio"], "{:.2f}")
num("ScPRatio", JE["placebo_space"]["p_ratio"], "{:.2f}")
num("ScPGap", JE["placebo_space"]["p_mean_gap_one_sided"], "{:.2f}")
NUM["ScNUnits"] = str(JE["placebo_space"]["n_units"])
NUM["ScRankRatio"] = str(JE["placebo_space"]["rank_ratio_desc"])
NUM["ScPreMonths"] = str(JE["pre_months"]); NUM["ScPostMonths"] = str(JE["post_months"])
num("ScTimeGap", JE["placebo_time"]["mean_gap_post"], "{:.2f}")
num("DidCoef", JE["did_static"]["coef"], "{:.2f}"); num("DidSe", JE["did_static"]["se_hc1"], "{:.2f}")
num("DidP", JE["did_static"]["perm_p_one_sided"], "{:.2f}")
lg = JE["robustness"]["log_vol"]
num("LogGap", lg["mean_gap_post"], "{:.2f}"); num("LogPGap", lg["placebo_space"]["p_mean_gap_one_sided"], "{:.2f}")
num("LogGapPct", 100 * (np.exp(lg["mean_gap_post"]) - 1), "{:.0f}")
xn = JE["robustness"]["excl_launch_month"]
num("ScGapExNov", xn["mean_gap_post"], "{:.2f}"); num("ScPGapExNov", xn["placebo_space"]["p_mean_gap_one_sided"], "{:.2f}")
num("DidCoefExNov", xn["did_static"]["coef"], "{:.2f}"); num("DidPExNov", xn["did_static"]["perm_p_one_sided"], "{:.2f}")
fr = JE["robustness"]["post_to_2020m02"]
num("FirstGap", fr["mean_gap_post"], "{:.2f}"); num("FirstPGap", fr["placebo_space"]["p_mean_gap_one_sided"], "{:.2f}")
num("VolNovEighteen", PE.loc["2018-11-01", "actual"]); num("VolNovEighteenSynth", PE.loc["2018-11-01", "synthetic"])
lines = []
for lab, d in [("Realised volatility, Nov 2018--Jan 2020 (baseline)", JE), ("Log realised volatility", lg),
               ("Realised volatility, to Feb 2020 (first run)", fr),
               ("Realised volatility, without Nov 2018", xn)]:
    lines.append(f"{lab} & {d['rmspe_pre']:.2f} & {tex(d['mean_gap_post'], '{:+.2f}')} & {d['ratio']:.2f} & "
                 f"{d['placebo_space']['p_ratio']:.2f} & {d['placebo_space']['p_mean_gap_one_sided']:.2f} \\\\")
pt_ = JE["placebo_time"]
lines.append(f"Placebo in time: fake start Nov 2016 & {pt_['rmspe_pre']:.2f} & {tex(pt_['mean_gap_post'], '{:+.2f}')} & "
             f"{pt_['ratio']:.2f} & & \\\\")
lines.append("\\midrule")
lines.append(f"Difference in differences, Nov 2016--Jan 2020 & & {tex(JE['did_static']['coef'], '{:+.2f}')} & & & "
             f"{JE['did_static']['perm_p_one_sided']:.2f} \\\\")
(TAB / "tab_dndf.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def shade(ax):
    for a, b in EPISODES:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#eeeeee", lw=0, zorder=0)


def irf_panel(ax, p, colour, label=None, ls="-", bands=True):
    h = p.h.values
    if bands:
        ax.fill_between(h, p.lo90, p.hi90, color=colour, alpha=0.12, lw=0)
        ax.fill_between(h, p.lo68, p.hi68, color=colour, alpha=0.22, lw=0)
    ax.plot(h, p["median"], color=colour, ls=ls, label=label)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, H)
    ax.set_xticks([0, 6, 12, 18, 24])


# Figure 1: data
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.4))
ax = axs[0, 0]; shade(ax)
ax.plot(M.index, np.exp(M["idr"] / 100), color=PAL[0], lw=1.3)
ax.set_title("(a) Rupiah per US dollar, end of month")
ax = axs[0, 1]; shade(ax)
ax.plot(M.index, M["bi_rate_raw"], color=PAL[0], lw=1.3)
ax.set_title("(b) BI policy rate, % (instrument change Aug 2016)")
ax = axs[1, 0]; shade(ax)
ax.plot(M.index, np.exp(M["reserves"] / 100) / 1000, color=PAL[0], lw=1.3)
ax.set_title("(c) Foreign-exchange reserves, US\\$ bn")
ax = axs[1, 1]; shade(ax)
ax.bar(M.index, 100 * M["jk_mp_median"], width=25, color=PAL[0], label="Policy (MP)")
ax.bar(M.index, 100 * M["jk_cbi_median"], width=25, color=PAL[1], alpha=0.85, label="Information (CBI)")
ax.set_title("(d) Fed shocks, Jarociński--Karadi, bp (monthly sum)")
ax.legend(frameon=False, loc="lower left", ncol=2)
for a in axs.flat:
    a.set_xlim(M.index[0], M.index[-1])
fig.tight_layout()
save(fig, "fig1_data")

# Figure 2: event study
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
x = EVB["mp"] * 100
ax.scatter(x, EVB["dfx"], s=10, color=PAL[0], alpha=0.75, linewidths=0)
b = np.polyfit(x, EVB["dfx"], 1)
xx = np.linspace(x.min(), x.max(), 50)
ax.plot(xx, np.polyval(b, xx), color=PAL[1], lw=1.4)
ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("JK policy shock at the FOMC announcement (bp)")
ax.set_ylabel("Rupiah per dollar, fixing to fixing (%)")
ax.set_title("(a) Rupiah, %s announcements 2006--2026" % DB["n_events"])
ax = axs[1]
o = by.sort_values("coef")
cols = [PAL[1] if c == "IDR" else PAL[0] for c in o.index]
ax.barh(range(len(o)), o.coef, xerr=1.645 * o.se, color=cols, error_kw={"ecolor": INK2, "lw": 0.7})
ax.set_yticks(range(len(o))); ax.set_yticklabels(o.index)
ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("Change in currency per dollar (%) per 1 s.d. policy shock")
ax.set_title("(b) ECB-sourced currencies, 90% intervals")
fig.tight_layout()
save(fig, "fig2_event")

# Figure 3: LP responses, MP and CBI
vars3 = [("idr", "Rupiah per dollar (%)"), ("us2y", "US 2-year yield (pp)"),
         ("bi_rate", "BI rate (pp)"), ("reserves", "Reserves (%)")]
fig, axs = plt.subplots(2, 4, figsize=(6.8, 3.6), sharex=True)
for i, (sh, sl) in enumerate([("mp", "Policy shock"), ("cbi", "Information shock")]):
    for j, (v, vl) in enumerate(vars3):
        ax = axs[i, j]
        irf_panel(ax, path(LA, "baseline", sh, v), PAL[0] if sh == "mp" else PAL[1])
        if i == 0:
            ax.set_title(vl, fontsize=8)
        else:
            ax.set_xlabel("Months")
        if j == 0:
            ax.set_ylabel(sl, fontsize=8)
fig.tight_layout()
save(fig, "fig3_lp")

# Figure 4: LP-IV with AR sets
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7))
for ax, (v, vl) in zip(axs, [("idr", "Rupiah per dollar (%)"), ("bi_rate", "BI rate (pp)"), ("reserves", "Reserves (%)")]):
    a = AR[AR.variable == v].sort_values("h")
    hh = a.h.values
    wlo, whi = a.iv_point - 1.645 * a.iv_se, a.iv_point + 1.645 * a.iv_se
    ax.fill_between(hh, wlo, whi, color=PAL[0], alpha=0.15, lw=0, label="Delta-method 90%")
    ax.plot(hh, a.iv_point, color=PAL[0], label="LP-IV")
    lo = np.where(a.ar90_kind == "bounded", a.ar90_lo, np.nan)
    hi = np.where(a.ar90_kind == "bounded", a.ar90_hi, np.nan)
    ax.plot(hh, lo, color=PAL[1], ls="--", lw=1.1, label="Anderson--Rubin 90%")
    ax.plot(hh, hi, color=PAL[1], ls="--", lw=1.1)
    lim = np.nanmax(np.abs(np.r_[wlo, whi, lo, hi])) * 1.08
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=INK2, lw=0.6); ax.set_xlim(0, H); ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_title(vl); ax.set_xlabel("Months")
hdl, lab = axs[0].get_legend_handles_labels()
fig.legend(hdl, lab, frameon=False, loc="lower center", ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig4_lpiv")

# Figure 5: state dependence. Reserve cover: responses at the observed 25th and
# 75th percentiles of cover (90% bands from the HAC covariance); foreign era: the
# two regimes of the dummy.
def obs_path(v, tag):
    d = DC[(DC.spec == "reserve_cover") & (DC.variable == v)].sort_values("h")
    m, s = d[f"resp_{tag}"], d[f"se_{tag}"]
    return pd.DataFrame({"h": d.h, "median": m, "lo90": m - 1.645 * s, "hi90": m + 1.645 * s,
                         "lo68": m - s, "hi68": m + s})


STATE_H = 6
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True)
for i, (spec, s0, s1, l0, l1) in enumerate([
        ("reserve_cover", "p75", "p25", f"Cover at p75 ({NUM['CoverPSeventyFive']} months)",
         f"Cover at p25 ({NUM['CoverPTwentyFive']} months)"),
        ("foreign_era", "mp_other", "mp_high_foreign", "Other months", "High foreign ownership, 2010--Feb 2020")]):
    for j, (v, vl) in enumerate([("idr", "Rupiah per dollar (%)"), ("reserves", "Reserves (%)")]):
        ax = axs[i, j]
        # horizons up to six months only: the saturated design is unstable beyond
        hs = lambda d: d[d.h <= STATE_H]  # noqa: E731
        if spec == "reserve_cover":
            irf_panel(ax, hs(obs_path(v, s0)), PAL[0], l0)
            irf_panel(ax, hs(obs_path(v, s1)), PAL[1], l1)
        else:
            irf_panel(ax, hs(path(LC, spec, s0, v)), PAL[0], l0)
            irf_panel(ax, hs(path(LC, spec, s1, v)), PAL[1], l1)
        ax.set_xlim(0, STATE_H); ax.set_xticks(range(STATE_H + 1))
        ax.set_title(f"({'abcd'[2 * i + j]}) {'Reserve cover' if i == 0 else 'Foreign ownership'}: {vl}")
        if i == 1:
            ax.set_xlabel("Months")
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))      # headroom for the legend
        if j == 0:
            ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7, handlelength=1.5,
                      columnspacing=1.0)
fig.tight_layout()
save(fig, "fig5_state")

# Figure 6: BI shocks, with the US-yield placebo
fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.3), sharex=True)
for ax, (v, vl) in zip(axs, [("idr", "Rupiah per dollar (%)"), ("bi_rate", "BI rate (pp)"),
                             ("cpi", "CPI (%)"), ("us2y", "US 2-year yield (pp): placebo")]):
    irf_panel(ax, path(LD, "baseline", "bi_shock", v), PAL[0], "Baseline rule")
    irf_panel(ax, path(LD, "rule_v1", "bi_shock", v), PAL[1], "First rule", ls="--", bands=False)
    ax.set_title(vl, fontsize=8); ax.set_xlabel("Months")
axs[0].legend(frameon=False, loc="lower left", fontsize=7)
fig.tight_layout()
save(fig, "fig6_bi")

# Figure 7: DNDF synthetic control
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
ax = axs[0]
ax.plot(PE.index, PE["actual"], color=PAL[0], lw=1.2, label="Rupiah")
ax.plot(PE.index, PE["synthetic"], color=PAL[1], lw=1.2, ls="--", label="Synthetic rupiah")
ax.axvline(pd.Timestamp("2018-11-01"), color=INK2, lw=0.8)
ax.set_title("(a) Realised volatility, % a year")
ax.legend(frameon=False, loc="upper right")
ax = axs[1]
for c in GE.columns:
    if c != "IDR":
        ax.plot(GE.index, GE[c], color="#bbbbbb", lw=0.6)
ax.plot(GE.index, GE["IDR"], color=PAL[0], lw=1.4, label="Rupiah")
ax.plot([], [], color="#bbbbbb", lw=0.8, label="Placebos: each donor treated")
ax.axvline(pd.Timestamp("2018-11-01"), color=INK2, lw=0.8)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_title("(b) Gap: actual minus synthetic")
ax.legend(frameon=False, loc="upper left", fontsize=7)
for a in axs:
    a.set_xlim(PE.index[0], PE.index[-1])
fig.tight_layout()
save(fig, "fig7_dndf")

# ---------------------------------------------------------------------------
# numbers.tex
# ---------------------------------------------------------------------------
bad = [k for k in NUM if not k.isalpha()]
if bad:
    raise ValueError(f"macro names must be letters only: {bad}")
with open(HERE / "numbers.tex", "w") as f:
    f.write("% Generated by make_figures.py: do not edit by hand.\n")
    for k in sorted(NUM):
        f.write(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}\n")
print(f"Wrote {len(NUM)} numbers, {len(list(FIG.glob('*.pdf')))} figures, {len(list(TAB.glob('*.tex')))} tables")
