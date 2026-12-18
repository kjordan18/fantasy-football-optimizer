"""
Are we missing on the stars?  Error by player tier, ours vs ESPN
================================================================

Reads benchmark/output/espn_benchmark_player_weeks.csv (written by espn_benchmark.py)
and splits the errors by how good the player was expected to be, so we can see
whether our misses sit with the superstars (projected too low: shrinkage toward
the average) or somewhere else.

Tiers are set *before* the game, so nobody is put in a tier because of the week
they then had. Within each position and week, players are ranked by the consensus
projection (the average of ours and ESPN's, so neither side gets its own tiering):

    Elite     QB 1-3, RB 1-6, WR 1-8, TE 1-3
    Starter   QB 4-12, RB 7-24, WR 9-36, TE 4-12
    Flex      RB 25-40, WR 37-60, TE 13-20 (QB 13-24)
    Depth     everyone else

A second view uses each player's season points per game so far (before the week),
which is closer to "who people call a superstar", with the top 5% of each position
as "Superstar".

    python espn_tier_analysis.py                    # all seasons in the benchmark file
    python espn_tier_analysis.py --file other.csv --proj ours_proj

Outputs (benchmark/output/): espn_tiers_consensus.csv, espn_tiers_season_ppg.csv,
espn_tiers_stars_misses.csv (the biggest star under-projections).

ESPN here is a yardstick only; nothing from it goes into the model.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PROJECT_DIR, "benchmark", "output")

TIER_CUTS = {               # upper rank of Elite, Starter, Flex per position
    "QB": (3, 12, 24),
    "RB": (6, 24, 40),
    "WR": (8, 36, 60),
    "TE": (3, 12, 20),
}
TIER_ORDER = ["Elite", "Starter", "Flex", "Depth"]


def consensus_tier(frame, ours):
    frame = frame.copy()
    frame["consensus"] = 0.5 * frame[ours] + 0.5 * frame["espn_proj"]
    frame["cons_rank"] = frame.groupby(["season", "week", "position"])["consensus"].rank(
        ascending=False, method="first")
    def tier(row):
        e, s, f = TIER_CUTS[row["position"]]
        r = row["cons_rank"]
        return "Elite" if r <= e else "Starter" if r <= s else "Flex" if r <= f else "Depth"
    frame["tier"] = frame.apply(tier, axis=1)
    return frame


def season_ppg_tier(frame):
    """Points per game in this season *before* this week (weeks 1-3 use last season's)."""
    frame = frame.sort_values(["player_id", "season", "week"]).copy()
    g = frame.groupby(["player_id", "season"])["actual"]
    frame["ppg_prior"] = g.transform(lambda s: s.shift(1).expanding().mean())
    frame["games_prior"] = g.cumcount()
    last = (frame.groupby(["player_id", "season"])["actual"].mean().rename("last_season_ppg")
            .reset_index().assign(season=lambda d: d["season"] + 1))
    frame = frame.merge(last, on=["player_id", "season"], how="left")
    w = (frame["games_prior"].clip(upper=4) / 4.0)
    frame["ppg_ref"] = np.where(frame["ppg_prior"].notna() & frame["last_season_ppg"].notna(),
                                w * frame["ppg_prior"] + (1 - w) * frame["last_season_ppg"],
                                frame["ppg_prior"].fillna(frame["last_season_ppg"]))
    frame["ppg_pct"] = frame.groupby(["season", "week", "position"])["ppg_ref"].rank(pct=True, ascending=False)
    frame["ppg_tier"] = pd.cut(frame["ppg_pct"], [0, 0.05, 0.20, 0.50, 1.0001],
                               labels=["Superstar", "Top 20%", "Middle", "Bottom half"]).astype(str)
    frame.loc[frame["ppg_ref"].isna(), "ppg_tier"] = "No history"
    return frame


def summarize(frame, ours, by):
    rows = []
    for keys, g in frame.groupby(by, sort=False):
        e_o = g[ours] - g["actual"]
        e_e = g["espn_proj"] - g["actual"]
        rows.append({
            **dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
            "n": len(g),
            "avg_actual": g["actual"].mean(), "avg_ours": g[ours].mean(), "avg_espn": g["espn_proj"].mean(),
            "mae_ours": e_o.abs().mean(), "mae_espn": e_e.abs().mean(),
            "gap": e_o.abs().mean() - e_e.abs().mean(),
            "bias_ours": e_o.mean(), "bias_espn": e_e.mean(),
            "ours_closer_pct": float((e_o.abs() < e_e.abs()).mean() * 100),
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", default=os.path.join(OUT, "espn_benchmark_player_weeks.csv"))
    p.add_argument("--proj", default="ours_proj")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    df = pd.read_csv(args.file, low_memory=False)
    df = df[df["position"].isin(TIER_CUTS) & df[args.proj].notna() & df["espn_proj"].notna()]
    df = consensus_tier(df, args.proj)
    df = season_ppg_tier(df)

    pos_order = {p: i for i, p in enumerate(TIER_CUTS)}
    t1 = summarize(df, args.proj, ["position", "tier"])
    t1 = t1.assign(_p=t1["position"].map(pos_order), _t=t1["tier"].map(TIER_ORDER.index)) \
           .sort_values(["_p", "_t"]).drop(columns=["_p", "_t"])
    t1_all = summarize(df, args.proj, ["tier"]).assign(position="ALL")
    t1 = pd.concat([t1, t1_all.assign(_t=t1_all["tier"].map(TIER_ORDER.index)).sort_values("_t")
                    .drop(columns="_t")], ignore_index=True)

    ppg_order = ["Superstar", "Top 20%", "Middle", "Bottom half", "No history"]
    t2 = summarize(df, args.proj, ["position", "ppg_tier"])
    t2 = t2.assign(_p=t2["position"].map(pos_order), _t=t2["ppg_tier"].map(ppg_order.index)) \
           .sort_values(["_p", "_t"]).drop(columns=["_p", "_t"])

    stars = df[df["tier"] == "Elite"].assign(err_ours=lambda d: d[args.proj] - d["actual"],
                                             err_espn=lambda d: d["espn_proj"] - d["actual"])
    stars = stars.assign(ours_minus_espn=stars[args.proj] - stars["espn_proj"])
    misses = stars.sort_values("ours_minus_espn").head(40)[
        ["season", "week", "player_name", "position", "team", "actual", args.proj, "espn_proj", "ours_minus_espn"]]

    tag = f"_{args.tag}" if args.tag else ""
    t1.to_csv(os.path.join(OUT, f"espn_tiers_consensus{tag}.csv"), index=False)
    t2.to_csv(os.path.join(OUT, f"espn_tiers_season_ppg{tag}.csv"), index=False)
    misses.to_csv(os.path.join(OUT, f"espn_tiers_stars_misses{tag}.csv"), index=False)
    pd.set_option("display.width", 200)
    fmt = lambda x: f"{x:.2f}"
    print("\nBy consensus tier (pre-game rank):")
    print(t1.to_string(index=False, float_format=fmt))
    print("\nBy season points-per-game tier (pre-game):")
    print(t2.to_string(index=False, float_format=fmt))
    print("\nStars we projected furthest below ESPN:")
    print(misses.head(15).to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    sys.exit(main())
