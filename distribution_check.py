"""
Do our weekly projections have the right shape?
==============================================

    python distribution_check.py

Compares the distribution of our weekly projections, ESPN's, and what players
actually scored, position by position, with extra attention to the two ends
(stars at the top, backups and scratches at the bottom). Reads the player-week
file written by espn_benchmark.py, so run that first if the model changed.

ESPN is a yardstick here only; nothing is fed back into the model.

Outputs go to benchmark/output/distribution/:
  01_histograms.png            projections vs actual scores, per position
  02_histograms_log.png        same, log scale, so the tails are visible
  03_quantiles.png             projection percentiles against actual percentiles
  04_spread_scorecard.png      is each projection too spread out or too squeezed?
  05_calibration.png           average actual score for each projection level
  06_residual_by_decile.png    actual minus projected, from lowest to highest projections
  07_projection_plus_noise.png projection + typical week-to-week noise vs actual (simulated)
  08_top_tail.png              weekly top-N starters: projected vs scored
  09_booms_and_busts.png       what each side projected for the weeks that ended up at the ends
  10_low_tail.png              ESPN's zero projections and what those players scored
  11_mean_vs_median.png        why a good projection for a star looks "low" most weeks
  12_where_espn_wins.png       our miss minus ESPN's, from fringe players to stars
  13_rb_touchdowns.png         which scoring channels make up our miss at each end
  summary_by_position.csv      the numbers behind the plots
  recalibration_test.csv       walk-forward test: would stretching our projections help?

Nothing here changes the model; it only measures it.
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(PROJECT_DIR, "benchmark", "output", "espn_benchmark_player_weeks.csv")
OUT = os.path.join(PROJECT_DIR, "benchmark", "output", "distribution")

POSITIONS = ["QB", "RB", "WR", "TE", "K", "D/ST"]
SKILL = ["QB", "RB", "WR", "TE"]
TOP_N = {"QB": 12, "RB": 24, "WR": 36, "TE": 12, "K": 12, "D/ST": 12}   # weekly starters in a 12-team league

ACTUAL_C = "#9a9a9a"
OURS_C = "#257de0"
ESPN_C = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})

SOURCES = [("ours_proj", "Ours", OURS_C), ("espn_proj", "ESPN", ESPN_C)]


def save(fig, name, title, subtitle=None):
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1 + 0.62 / h)
    if subtitle:
        fig.text(0.01, 1 + 0.36 / h, subtitle, ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  wrote", name)


def grid6(height=6.4):
    fig, axes = plt.subplots(2, 3, figsize=(12, height), gridspec_kw={"hspace": 0.5, "wspace": 0.22})
    return fig, dict(zip(POSITIONS, axes.ravel()))


def bins_for(pos):
    hi = {"QB": 46, "RB": 46, "WR": 42, "TE": 36, "K": 24, "D/ST": 26}[pos]
    lo = {"D/ST": -8}.get(pos, -3)
    return np.arange(lo, hi + 1, 1.0)


def legend_handles():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    return [Patch(color=ACTUAL_C, alpha=0.45, label="Actual"),
            Line2D([], [], color=OURS_C, lw=2, label="Ours"),
            Line2D([], [], color=ESPN_C, lw=2, label="ESPN")]


# ----------------------------------------------------------------------------- stats

def skew(x):
    x = np.asarray(x, float)
    s = x.std()
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else np.nan


def summary(d):
    rows = []
    for pos in POSITIONS:
        g = d[d.position == pos]
        a = g.actual
        row = {"position": pos, "n": len(g),
               "actual_mean": a.mean(), "actual_sd": a.std(), "actual_skew": skew(a),
               "actual_p90": a.quantile(.9), "actual_p99": a.quantile(.99)}
        for col, lab, _ in SOURCES:
            p = g[col]
            r = np.corrcoef(p, a)[0, 1]
            slope = np.cov(p, a)[0, 1] / p.var()
            row.update({
                f"{lab}_mean": p.mean(), f"{lab}_sd": p.std(), f"{lab}_p90": p.quantile(.9),
                f"{lab}_p99": p.quantile(.99), f"{lab}_max": p.max(),
                f"{lab}_corr": r,
                f"{lab}_spread_ratio": (p.std() / a.std()) / r,     # 1 = right spread for its accuracy
                f"{lab}_slope": slope,                               # >1 squeezed, <1 stretched
                f"{lab}_mae": (a - p).abs().mean(), f"{lab}_bias": (a - p).mean(),
                f"{lab}_share_zero": (p < 0.05).mean(),
            })
        # tails by each side's own projection
        for col, lab, _ in SOURCES:
            top = g[g[col] >= g[col].quantile(.9)]
            bot = g[g[col] <= g[col].quantile(.1)]
            row[f"{lab}_top10_bias"] = (top.actual - top[col]).mean()
            row[f"{lab}_top10_mae"] = (top.actual - top[col]).abs().mean()
            row[f"{lab}_top10_beat_pct"] = (top.actual > top[col]).mean()
            row[f"{lab}_bot10_bias"] = (bot.actual - bot[col]).mean()
            row[f"{lab}_bot10_mae"] = (bot.actual - bot[col]).abs().mean()
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots

def plot_histograms(d, log=False):
    fig, ax = grid6()
    for pos, a in ax.items():
        g = d[d.position == pos]
        b = bins_for(pos)
        a.hist(g.actual.clip(b[0], b[-1]), bins=b, density=True, color=ACTUAL_C, alpha=0.45, lw=0)
        for col, lab, c in SOURCES:
            a.hist(g[col].clip(b[0], b[-1]), bins=b, density=True, histtype="step", color=c, lw=1.8)
        a.set_title(f"{pos}  (n={len(g):,})", loc="left")
        if log:
            a.set_yscale("log")
            a.set_ylim(1e-4, 1)
        a.set_xlabel("fantasy points in a week")
    ax["QB"].set_ylabel("share of player-weeks")
    ax["TE"].set_ylabel("share of player-weeks")
    ax["QB"].legend(handles=legend_handles(), loc="upper right")
    if log:
        save(fig, "02_histograms_log.png", "The tails, on a log scale",
             "Each projection stops well short of the actual tails. That is expected: a projection is an average, a week is one draw.")
    else:
        save(fig, "01_histograms.png", "Weekly projections vs actual scores, 2025 and 2026 (weeks played)",
             "Gray bars: what players scored. Lines: what was projected. Both projections are far narrower than reality.")


def plot_quantiles(d):
    qs = np.linspace(0.01, 0.99, 99)
    fig, ax = grid6()
    for pos, a in ax.items():
        g = d[d.position == pos]
        qa = g.actual.quantile(qs).values
        lim = (min(qa.min(), 0) - 1, qa.max() + 1)
        a.plot(lim, lim, color=INK2, lw=1, ls="--")
        for col, lab, c in SOURCES:
            qp = g[col].quantile(qs).values
            a.plot(qa, qp, color=c, lw=2, label=lab)
            for q in (0.1, 0.9, 0.99):
                i = int(round(q * 100)) - 1
                a.plot(qa[i], qp[i], "o", ms=5, color=c, mec="white", mew=1)
        g99 = qa[-1]
        a.annotate("99th pct", (g99, g[SOURCES[0][0]].quantile(.99)), xytext=(-46, 10),
                   textcoords="offset points", fontsize=7, color=INK2)
        a.set_xlim(lim)
        a.set_ylim(lim[0], max(lim[1] * 0.75, 10))
        a.set_title(pos, loc="left")
        a.set_xlabel("actual score at that percentile")
    ax["QB"].set_ylabel("projection at the same percentile")
    ax["TE"].set_ylabel("projection at the same percentile")
    ax["QB"].legend(loc="upper left")
    save(fig, "03_quantiles.png", "Percentile vs percentile: how much each projection squeezes the range",
         "Dashed line = same spread as actual scores. Dots mark the 10th, 90th and 99th percentiles. ESPN reaches a little further at both ends.")


def plot_spread_scorecard(s, s_nozero):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(POSITIONS))
    w = 0.36
    for k, (frame, a, ttl) in enumerate([(s, axes[0], "All player-weeks played"),
                                          (s_nozero, axes[1], "Without ESPN's zero projections")]):
        for j, (col, lab, c) in enumerate(SOURCES):
            v = frame[f"{lab}_spread_ratio"].values
            bars = a.bar(x + (j - 0.5) * w, v - 1, w * 0.92, bottom=1, color=c, label=lab)
            for xi, vi in zip(x + (j - 0.5) * w, v):
                a.text(xi, vi + (0.01 if vi >= 1 else -0.01), f"{vi:.2f}", ha="center",
                       va="bottom" if vi >= 1 else "top", fontsize=7.5, color=INK)
        a.axhline(1, color=INK, lw=1)
        a.set_xticks(x, POSITIONS)
        a.set_ylim(0.6, 2.15)
        a.set_title(ttl, loc="left")
        a.text(2.5, 2.1, "too spread out \u2191", ha="center", va="top", fontsize=8, color=INK2)
        a.text(2.5, 0.62, "too squeezed \u2193", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].set_ylabel("spread / ideal spread for its accuracy")
    axes[0].legend(loc="upper left")
    save(fig, "04_spread_scorecard.png", "Is each projection's spread right for how accurate it is?",
         "A projection that is right on average should have SD = correlation x actual SD. 1.00 is right; above it, players are spread\n"
         "further apart than the projection can back up (K is nearly unpredictable, so any spread is too much).")


def binned(g, col, nb=15):
    q = pd.qcut(g[col].rank(method="first"), nb, labels=False)
    t = g.groupby(q).agg(p=(col, "mean"), a=("actual", "mean"), med=("actual", "median"),
                         sd=("actual", "std"), n=("actual", "size"))
    t["se"] = t.sd / np.sqrt(t.n)
    return t


def plot_calibration(d):
    fig, ax = grid6(height=7)
    for pos, a in ax.items():
        g = d[d.position == pos]
        hi = 0
        for col, lab, c in SOURCES:
            t = binned(g, col, 15 if len(g) > 800 else 8)
            a.errorbar(t.p, t.a, yerr=1.96 * t.se, color=c, lw=1.8, marker="o", ms=4,
                       capsize=0, label=f"{lab}: average actual")
            a.plot(t.p, t.med, color=c, lw=1, ls=":", label=f"{lab}: median actual")
            hi = max(hi, t.p.max(), t.a.max())
        a.plot([0, hi + 2], [0, hi + 2], color=INK2, lw=1, ls="--")
        a.set_xlim(0, hi + 2)
        a.set_ylim(min(0, a.get_ylim()[0]), hi + 3)
        a.set_title(pos, loc="left")
        a.set_xlabel("projected points (bin average)")
    ax["QB"].set_ylabel("actual points")
    ax["TE"].set_ylabel("actual points")
    ax["RB"].legend(loc="upper left", fontsize=7)
    save(fig, "05_calibration.png", "When a side projects X, what do players actually score?",
         "Each dot is one-fifteenth of the player-weeks, grouped by that side's own projection. On the dashed line = right on average. "
         "Dotted = the typical (median) week.")


def plot_residual_deciles(d):
    fig, ax = grid6()
    x = np.arange(10)
    w = 0.4
    for pos, a in ax.items():
        g = d[d.position == pos]
        for j, (col, lab, c) in enumerate(SOURCES):
            dec = pd.qcut(g[col].rank(method="first"), 10, labels=False)
            r = (g.actual - g[col]).groupby(dec)
            m, se = r.mean(), r.std() / np.sqrt(r.size())
            a.bar(x + (j - 0.5) * w, m, w * 0.92, color=c, label=lab)
            a.errorbar(x + (j - 0.5) * w, m, yerr=1.96 * se, fmt="none", ecolor=INK2, lw=0.8)
        a.axhline(0, color=INK, lw=1)
        a.set_xticks(x, [str(i + 1) for i in x])
        a.set_title(pos, loc="left")
        a.set_xlabel("projection decile (1 = lowest, 10 = highest)")
    ax["QB"].set_ylabel("actual minus projected")
    ax["TE"].set_ylabel("actual minus projected")
    ax["QB"].legend(loc="lower left")
    save(fig, "06_residual_by_decile.png", "Where each side misses, from the lowest projections to the highest",
         "Bars above zero = players scored more than projected on average. Whiskers are 95% intervals. Deciles use each side's own ranking.")


def plot_projection_plus_noise(d, rng):
    """Draw a fake week for every player-week: projection + a residual drawn from player-weeks
    with a similar projection. If the projection's shape is right, the fake weeks should look
    like the real ones, tails included."""
    fig, ax = grid6()
    out = []
    for pos, a in ax.items():
        g = d[d.position == pos]
        b = bins_for(pos)
        a.hist(g.actual.clip(b[0], b[-1]), bins=b, density=True, color=ACTUAL_C, alpha=0.45, lw=0)
        row = {"position": pos, "actual_p99": g.actual.quantile(.99), "actual_share_20plus": (g.actual >= 20).mean()}
        for col, lab, c in SOURCES:
            grp = pd.qcut(g[col].rank(method="first"), 10, labels=False).values
            res = (g.actual - g[col]).values
            sims = []
            for _ in range(20):
                sim = np.empty(len(g))
                for k in range(10):
                    idx = np.where(grp == k)[0]
                    sim[idx] = g[col].values[idx] + rng.choice(res[idx], size=len(idx), replace=True)
                sims.append(sim)
            sim = np.concatenate(sims)
            a.hist(sim.clip(b[0], b[-1]), bins=b, density=True, histtype="step", color=c, lw=1.6)
            row[f"{lab}_sim_p99"] = np.quantile(sim, .99)
        a.set_yscale("log")
        a.set_ylim(1e-4, 1)
        a.set_title(pos, loc="left")
        a.set_xlabel("fantasy points in a week")
        out.append(row)
    ax["QB"].set_ylabel("share (log scale)")
    ax["TE"].set_ylabel("share (log scale)")
    ax["QB"].legend(handles=legend_handles()[:1] + [
        plt.Line2D([], [], color=OURS_C, lw=2, label="Ours + noise (simulated)"),
        plt.Line2D([], [], color=ESPN_C, lw=2, label="ESPN + noise (simulated)")], loc="upper right", fontsize=7)
    save(fig, "07_projection_plus_noise.png", "Add normal week-to-week luck back to either projection and the actual histogram reappears",
         "SIMULATED lines: each projection plus a miss drawn from player-weeks with a similar projection (20 draws each). This matches by design: "
         "it shows the gap in plots 1-2 is ordinary luck, so histogram shape can't pick a winner. Plots 4-6 do.")
    return pd.DataFrame(out)


def plot_top_tail(d):
    rows = []
    for pos in POSITIONS:
        g = d[d.position == pos]
        for col, lab, _ in SOURCES:
            top = (g.sort_values(col, ascending=False).groupby(["season", "week"]).head(TOP_N[pos]))
            rows.append({"position": pos, "side": lab, "n": len(top),
                         "proj": top[col].mean(), "actual": top.actual.mean(),
                         "bias": (top.actual - top[col]).mean(),
                         "mae": (top.actual - top[col]).abs().mean(),
                         "beat_pct": (top.actual > top[col]).mean()})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(POSITIONS))
    w = 0.38
    for a, (metric, ttl, fmt) in zip(axes, [("bias", "Average miss (actual - projected)", "{:+.2f}"),
                                            ("mae", "Average absolute miss", "{:.2f}"),
                                            ("beat_pct", "Share of weeks the player beat the projection", "{:.0%}")]):
        for j, (col, lab, c) in enumerate(SOURCES):
            v = t[t.side == lab].set_index("position").loc[POSITIONS, metric].values
            base = 0.5 if metric == "beat_pct" else 0
            a.bar(x + (j - 0.5) * w, v - base, w * 0.92, bottom=base, color=c, label=lab)
            for xi, vi in zip(x + (j - 0.5) * w, v):
                a.text(xi, vi, fmt.format(vi), ha="center", va="bottom" if vi >= base else "top",
                       fontsize=6.5, color=INK)
        a.axhline(0.5 if metric == "beat_pct" else 0, color=INK, lw=1)
        a.set_xticks(x, POSITIONS)
        a.set_title(ttl, loc="left", fontsize=9)
    axes[2].set_ylim(0.3, 0.65)
    axes[1].legend(loc="upper right")
    save(fig, "08_top_tail.png", "The top end: each week's projected starters",
         "Top 12 QB/TE/K/D/ST, top 24 RB, top 36 WR by each side's projection, every week. Below 50% beat rate with a positive average miss = "
         "right-skewed outcomes, not a biased projection.")
    return t


def plot_booms_busts(d):
    rows = []
    for pos in SKILL:
        g = d[d.position == pos]
        hi, lo = g.actual.quantile(.95), g.actual.quantile(.10)
        rel = g[g[["ours_proj", "espn_proj"]].max(axis=1) >= 5]
        for name, sub in [("Booms (top 5% of weeks)", g[g.actual >= hi]),
                          ("Busts (bottom 10%, projected 5+)", rel[rel.actual <= rel.actual.quantile(.10)])]:
            rows.append({"position": pos, "group": name, "n": len(sub), "actual": sub.actual.mean(),
                         "Ours": sub.ours_proj.mean(), "ESPN": sub.espn_proj.mean()})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(SKILL))
    w = 0.27
    for a, grp in zip(axes, t.group.unique()):
        s = t[t.group == grp].set_index("position").loc[SKILL]
        for j, (lab, c) in enumerate([("actual", ACTUAL_C), ("Ours", OURS_C), ("ESPN", ESPN_C)]):
            a.bar(x + (j - 1) * w, s[lab], w * 0.92, color=c, label="Actual" if lab == "actual" else lab,
                  alpha=0.6 if lab == "actual" else 1)
            for xi, vi in zip(x + (j - 1) * w, s[lab]):
                a.text(xi, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        a.set_xticks(x, [f"{p}\n(n={n})" for p, n in zip(SKILL, s.n)])
        a.set_title(grp, loc="left")
        a.set_ylabel("points")
    axes[0].legend(loc="upper right")
    save(fig, "09_booms_and_busts.png", "Picking weeks by how they turned out: both sides miss the ends by about the same",
         "Grouping by the result guarantees the projection looks too low for booms and too high for busts. ESPN sits a bit closer on booms because it "
         "spreads its stars further, and pays for it in the middle.")
    return t


def plot_low_tail(d):
    g = d[d.position.isin(SKILL)].copy()
    g["espn_zero"] = g.espn_proj < 0.05
    rows = []
    for pos in SKILL:
        s = g[g.position == pos]
        z, nz = s[s.espn_zero], s[~s.espn_zero]
        rows.append({"position": pos, "espn_zero_n": len(z), "espn_zero_share": len(z) / len(s),
                     "zero_rows_actual": z.actual.mean(), "zero_rows_ours": z.ours_proj.mean(),
                     "mae_ours_all": (s.actual - s.ours_proj).abs().mean(),
                     "mae_espn_all": (s.actual - s.espn_proj).abs().mean(),
                     "mae_ours_nonzero": (nz.actual - nz.ours_proj).abs().mean(),
                     "mae_espn_nonzero": (nz.actual - nz.espn_proj).abs().mean()})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    a = axes[0]
    b = np.arange(-2, 20, 1.0)
    z = g[g.espn_zero]
    a.hist(z.actual.clip(-2, 19.5), bins=b, color=ACTUAL_C, alpha=0.6, label=f"Actual (mean {z.actual.mean():.1f})")
    a.hist(z.ours_proj.clip(-2, 19.5), bins=b, histtype="step", color=OURS_C, lw=2, label=f"Ours (mean {z.ours_proj.mean():.1f})")
    a.set_title(f"{len(z):,} skill player-weeks ESPN projected at 0, then played", loc="left", fontsize=9)
    a.set_xlabel("points")
    a.set_ylabel("player-weeks")
    a.legend()
    a = axes[1]
    x = np.arange(len(SKILL))
    w = 0.2
    for j, (col, lab, c, alpha) in enumerate([("mae_ours_all", "Ours, all weeks", OURS_C, 1),
                                               ("mae_espn_all", "ESPN, all weeks", ESPN_C, 1),
                                               ("mae_ours_nonzero", "Ours, without ESPN zeros", OURS_C, 0.45),
                                               ("mae_espn_nonzero", "ESPN, without its zeros", ESPN_C, 0.45)]):
        a.bar(x + (j - 1.5) * w, t[col], w * 0.92, color=c, alpha=alpha, label=lab)
        for xi, vi in zip(x + (j - 1.5) * w, t[col]):
            a.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
    a.set_xticks(x, SKILL)
    a.set_ylim(0, t[[c for c in t if c.startswith("mae")]].values.max() * 1.25)
    a.set_title("Average absolute miss with and without those weeks", loc="left", fontsize=9)
    a.legend(fontsize=7, ncol=2, loc="upper right")
    save(fig, "10_low_tail.png", "The bottom end: ESPN's zeros",
         "ESPN's archived projections were saved after inactives and depth changes were known, so it zeroes backups we still give 1-2 points. "
         "That is information we don't have on Friday, not a shape problem.")
    return t


def plot_mean_vs_median(d):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    g = d[d.position.isin(["RB", "WR"])]
    top = g[g.ours_proj >= g.groupby("position").ours_proj.transform(lambda s: s.quantile(.9))]
    r = top.actual - top.ours_proj
    a = axes[0]
    a.hist(r.clip(-20, 35), bins=np.arange(-20, 36, 1.5), color=OURS_C, alpha=0.8)
    a.axvline(0, color=INK, lw=1)
    a.axvline(r.median(), color=INK, lw=1.5, ls=":")
    a.axvline(r.mean(), color=INK, lw=1.5, ls="--")
    a.text(r.median(), a.get_ylim()[1] * 0.95, f" median miss {r.median():+.1f}", fontsize=8, color=INK, ha="right")
    a.text(r.mean(), a.get_ylim()[1] * 0.85, f" average miss {r.mean():+.1f}", fontsize=8, color=INK)
    a.set_title(f"Our top-10% RB/WR projections: actual minus projected (n={len(top):,})", loc="left", fontsize=9)
    a.set_xlabel("points")
    a.set_ylabel("player-weeks")
    a = axes[1]
    rows = []
    for pos in POSITIONS:
        s = d[d.position == pos]
        for col, lab, c in SOURCES:
            q = pd.qcut(s[col].rank(method="first"), 10, labels=False)
            rows.append({"position": pos, "side": lab,
                         "beat": (s.actual > s[col]).groupby(q).mean().values})
    x = np.arange(1, 11)
    for pos, ls in zip(["RB", "WR"], ["-", "--"]):
        for col, lab, c in SOURCES:
            v = [r["beat"] for r in rows if r["position"] == pos and r["side"] == lab][0]
            a.plot(x, v, color=c, ls=ls, lw=1.8, marker="o", ms=3, label=f"{lab} {pos}")
    a.axhline(0.5, color=INK, lw=1)
    a.set_xticks(x)
    a.set_xlabel("projection decile")
    a.set_ylabel("share of weeks the player beat the projection")
    a.set_title("How often players beat the projection, by projection level", loc="left", fontsize=9)
    a.legend(fontsize=7.5, ncol=2, loc="lower right")
    a.set_ylim(0.1, 0.6)
    save(fig, "11_mean_vs_median.png", "Why a good star projection 'feels low': the average sits above the typical week",
         "Star weeks are right-skewed: a few 35-point games pull the average up. A projection that is right on average is beaten in fewer than half the weeks.")


def plot_mae_gap(d):
    """Where does ESPN's accuracy edge come from? Group player-weeks by the two sides' average projection
    (so neither side picks the groups) and compare average absolute miss."""
    rows = []
    fig, ax = grid6()
    for pos, a in ax.items():
        g = d[d.position == pos].copy()
        g["consensus"] = g[["ours_proj", "espn_proj"]].mean(axis=1)
        dec = pd.qcut(g.consensus.rank(method="first"), 10, labels=False)
        gap = (g.actual - g.ours_proj).abs() - (g.actual - g.espn_proj).abs()
        m = gap.groupby(dec).mean()
        se = gap.groupby(dec).std() / np.sqrt(gap.groupby(dec).size())
        colors = [ESPN_C if v > 0 else OURS_C for v in m]
        a.bar(np.arange(10), m, 0.75, color=colors)
        a.errorbar(np.arange(10), m, yerr=1.96 * se, fmt="none", ecolor=INK2, lw=0.8)
        a.axhline(0, color=INK, lw=1)
        a.set_xticks(np.arange(10), [str(i + 1) for i in range(10)])
        a.set_title(pos, loc="left")
        a.set_xlabel("decile of the two sides' average projection")
        for k in range(10):
            sub = g[dec == k]
            rows.append({"position": pos, "decile": k + 1, "n": len(sub), "consensus": sub.consensus.mean(),
                         "mae_ours": (sub.actual - sub.ours_proj).abs().mean(),
                         "mae_espn": (sub.actual - sub.espn_proj).abs().mean(),
                         "share_espn_zero": (sub.espn_proj < 0.05).mean()})
    ax["QB"].set_ylabel("our miss minus ESPN's miss")
    ax["TE"].set_ylabel("our miss minus ESPN's miss")
    from matplotlib.patches import Patch
    ax["QB"].legend(handles=[Patch(color=ESPN_C, label="ESPN closer"), Patch(color=OURS_C, label="Ours closer")], loc="upper right")
    save(fig, "12_where_espn_wins.png", "Where the accuracy gap lives, from fringe players to stars",
         "Groups are set by the average of both projections, so neither side chooses them. Bars above zero = ESPN's average absolute miss is smaller there.")
    return pd.DataFrame(rows)


CHANNELS = [("rushing_td_points", "Rushing TDs"), ("receiving_td_points", "Receiving TDs"),
            ("rushing_yards_points", "Rushing yards"), ("receiving_yards_points", "Receiving yards"),
            ("reception_points", "Receptions")]
CH_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def plot_channels(d):
    """Which scoring channels make up the miss at each end of our projections?"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    rows = []
    for a, pos in zip(axes, ["RB", "WR", "TE"]):
        g = d[d.position == pos]
        dec = pd.qcut(g.ours_proj.rank(method="first"), 10, labels=False)
        for (c, lab), color in zip(CHANNELS, CH_COLORS):
            proj = g["matchup_" + c].fillna(g["main_" + c])
            m = (g[c] - proj).groupby(dec).mean()
            a.plot(np.arange(1, 11), m.values, color=color, lw=1.8, marker="o", ms=3.5, label=lab)
            rows += [{"position": pos, "channel": lab, "decile": k + 1, "miss": v} for k, v in m.items()]
        tot = (g.actual - g.ours_proj).groupby(dec).mean()
        a.plot(np.arange(1, 11), tot.values, color=INK, lw=1.2, ls="--", label="Total")
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xticks(np.arange(1, 11))
        a.set_title(pos, loc="left")
        a.set_xlabel("our projection decile")
    axes[0].set_ylabel("actual minus projected, points")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "13_rb_touchdowns.png", "Running backs: the squeeze is touchdowns spread too evenly",
         "Our miss by scoring channel. For RBs we give backups too many TD points and starters too few; WR and TE channels sit near zero.")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- recalibration test

def recalibration_test(d):
    """Walk-forward: learn a per-position stretch on 2025, apply it to 2026. Diagnostic only."""
    from sklearn.isotonic import IsotonicRegression
    rows = []
    train, test = d[d.season == 2025], d[d.season == 2026]
    for pos in POSITIONS:
        tr, te = train[train.position == pos], test[test.position == pos]
        if len(tr) < 100 or len(te) < 100:
            continue
        base = te.ours_proj
        b, a0 = np.polyfit(tr.ours_proj, tr.actual, 1)
        lin = a0 + b * te.ours_proj
        iso = IsotonicRegression(out_of_bounds="clip").fit(tr.ours_proj, tr.actual).predict(te.ours_proj)
        for name, p in [("as is", base), (f"linear (slope {b:.2f})", lin), ("isotonic", iso)]:
            p = pd.Series(np.asarray(p), index=te.index)
            topm = te.ours_proj >= te.ours_proj.quantile(.9)
            rows.append({"position": pos, "version": name,
                         "mae": (te.actual - p).abs().mean(), "rmse": np.sqrt(((te.actual - p) ** 2).mean()),
                         "bias": (te.actual - p).mean(),
                         "top10_bias": (te.actual[topm] - p[topm]).mean(),
                         "top10_mae": (te.actual[topm] - p[topm]).abs().mean(),
                         "espn_mae": (te.actual - te.espn_proj).abs().mean()})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(SRC)
    rng = np.random.default_rng(7)
    print(f"{len(d):,} player-weeks ({d.season.min()}-{d.season.max()})")

    s = summary(d)
    s_nozero = summary(d[d.espn_proj >= 0.05])
    plot_histograms(d)
    plot_histograms(d, log=True)
    plot_quantiles(d)
    plot_spread_scorecard(s, s_nozero)
    plot_calibration(d)
    plot_residual_deciles(d)
    sim = plot_projection_plus_noise(d, rng)
    top = plot_top_tail(d)
    bb = plot_booms_busts(d)
    low = plot_low_tail(d)
    plot_mean_vs_median(d)
    plot_channels(d).to_csv(os.path.join(OUT, "channel_miss_by_decile.csv"), index=False)
    plot_mae_gap(d).to_csv(os.path.join(OUT, "mae_gap_by_consensus_decile.csv"), index=False)

    by_season = pd.concat([summary(d[d.season == y]).assign(season=y) for y in sorted(d.season.unique())])
    s.to_csv(os.path.join(OUT, "summary_by_position.csv"), index=False)
    s_nozero.to_csv(os.path.join(OUT, "summary_by_position_no_espn_zeros.csv"), index=False)
    by_season.to_csv(os.path.join(OUT, "summary_by_position_and_season.csv"), index=False)
    sim.to_csv(os.path.join(OUT, "projection_plus_noise.csv"), index=False)
    top.to_csv(os.path.join(OUT, "top_tail.csv"), index=False)
    bb.to_csv(os.path.join(OUT, "booms_and_busts.csv"), index=False)
    low.to_csv(os.path.join(OUT, "low_tail.csv"), index=False)
    rc = recalibration_test(d)
    rc.to_csv(os.path.join(OUT, "recalibration_test.csv"), index=False)

    pd.set_option("display.width", 200)
    cols = ["position", "actual_sd", "Ours_sd", "ESPN_sd", "Ours_corr", "ESPN_corr",
            "Ours_spread_ratio", "ESPN_spread_ratio", "Ours_slope", "ESPN_slope",
            "Ours_top10_bias", "ESPN_top10_bias", "Ours_bot10_bias", "ESPN_bot10_bias"]
    print(s[cols].round(2).to_string(index=False))
    print(top.round(2).to_string(index=False))
    print(rc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
