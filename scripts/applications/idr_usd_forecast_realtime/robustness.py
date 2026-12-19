"""Write supplementary tables from one corrected A+C run, leaving the archive intact."""
import pandas as pd

import common as C


def render():
    def read(name):
        return pd.read_csv(C.OUT / (name + ".csv"))

    points, sensitivity = read("a_eval"), read("a_no_fed")
    lines = [r"\subsection*{Forecasts with recursive Fed estimates}",
             r"Each cell reports relative MAE and the one-sided Holm-adjusted $p$-value. "
             r"The seven-member combination replaces the original combination in a separate family. "
             r"The last column counts rejections at five percent among the twelve primary challengers.",
             r"\begin{center}\small\begin{tabular}{llrrrr}\toprule",
             r"Clock & $h$ & Fed & Eight members & Seven members & Rejections\\\midrule"]

    def pair(row):
        return f"{row.rel_mae:.3f} ({row.dm_p_one_holm:.3f})"

    for (clock, h), group in points.groupby(["clock", "h"]):
        g = group.set_index("model")
        alt = sensitivity[(sensitivity.clock == clock) & (sensitivity.h == h)].iloc[0]
        count = int((g.dm_p_one_holm < 0.05).sum())
        lines.append(f"{clock.upper()} & {h} & {pair(g.loc['fed_reg'])} & "
                     f"{pair(g.loc['combination'])} & {pair(alt)} & {count}" + r"\\")
    end = r"\bottomrule\end{tabular}\end{center}"
    lines.extend([end, r"\subsection*{JISDOR methodology within the DNDF period}",
                  r"The split uses the origin date. The last column is the relative MAE of the full 08:30 nowcast.",
                  r"\begin{center}\small\begin{tabular}{lrrrrr}\toprule",
                  r"Period & Pairs & Gap share & Slope (1) & Slope (5) & Nowcast\\\midrule"])
    split, slopes, nc = read("c_split").set_index("group"), read("c_passthrough"), read("c_nowcast_eval")
    for key, name in [("dndf_morning", "Nov 2018--4 Apr 2021"), ("dndf_extended", "5 Apr 2021--Mar 2026")]:
        g = split.loc[key]
        b = slopes[slopes.group == key].set_index("test")
        n = nc[(nc.group == key) & (nc.model == "full")].iloc[0]
        lines.append(f"{name} & {int(g.n)} & {g.share_u:.2f} & {b.at['jisdor_cum_1','b']:.2f} & "
                     f"{b.at['jisdor_cum_5','b']:.2f} & {n.rel_mae:.2f}" + r"\\")
    lines.extend([end, r"\subsection*{FOMC responses on matched dates}",
                  r"Percent per full-sample standard deviation of the policy shock. The last column gives "
                  r"the robust standard error of the paired difference.",
                  r"\begin{center}\small\begin{tabular}{rrrrrr}\toprule",
                  r"Extra fixings & Events & Jakarta & Frankfurt & Difference & SE\\\midrule"])
    for k, g in read("c_fomc_matched").groupby("fixings_after"):
        f = g.set_index("series")
        diff = f.loc["jisdor_minus_ecb"]
        lines.append(f"{k} & {int(diff.n)} & {f.at['jisdor','b_mp']:.3f} & {f.at['ecb','b_mp']:.3f} & "
                     f"{diff.b_mp:.3f} & {diff.se_mp:.3f}" + r"\\")
    lines.append(end)
    (C.OUT / "robustness.tex").write_text("\n".join(lines) + "\n")
