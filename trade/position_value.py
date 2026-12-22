"""
What is a position worth in THIS league, and does the draft market agree?
=========================================================================

    python -m trade.position_value                 # league size from the snapshot, or 10
    python -m trade.position_value --teams 12

Three steps, all from public data (nflverse stats + FantasyPros consensus
preseason ranks):

  1. True value. Every past season is re-scored with the league's rules. Each
     week the league's starting slots (including FLEX and OP) are filled with
     the best active players, and the best player left out at each position is
     that week's replacement level. A player's season value is his points above
     replacement, floored at 0 because a bust gets benched.
  2. Price. Every player's preseason rank is his price. A curve fitted across
     all positions says how much value a pick at that spot normally returns.
  3. Edge = true value minus the value a pick there normally returns, averaged
     by position. Positive = the market underprices the position.

Two price lists are compared: the standard 1-QB list and the superflex list.
Both are full-PPR lists, the only ones with a long public history. In a
half-PPR league that pushes WRs up the list, which is part of the WR result.

Writes trade/output/position_value.csv (edges) and position_curves.csv (value
by positional rank), which trade/manager_tendencies.py reads.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from trade.lineup import DEFAULT_SLOT_COUNTS, NON_STARTING, POSITION_SLOTS

OUTPUT_DIR = os.path.join(PROJECT_DIR, "trade", "output")
SNAPSHOT_PATH = os.path.join(OUTPUT_DIR, "league_snapshot.json")
FIRST_SEASON = 2020               # first season with preseason consensus ranks
LAST_WEEK = 17
POSITIONS = ["QB", "RB", "WR", "TE", "K"]      # D/ST needs play-by-play scoring; not covered
SKILL = ["QB", "RB", "WR", "TE"]
LISTS = {"1QB": "ppr-cheatsheets", "superflex": "ppr-superflex-cheatsheets"}
PRIOR_GAMES = 2                   # games of zero added when judging how good a player is
ROSTER_ROUNDS = 14                # rounds of the draft the edges cover


def league_shape(teams=None):
    """(number of teams, slot counts) from the league snapshot when there is one."""
    slots, size = DEFAULT_SLOT_COUNTS, 10
    if os.path.exists(SNAPSHOT_PATH):
        with open(SNAPSHOT_PATH) as fh:
            snap = json.load(fh)
        slots, size = snap.get("slot_counts") or slots, len(snap.get("teams", [])) or size
    return teams or size, slots


def load_scores(seasons):
    """Weekly points under the league's scoring rules, regular season weeks 1-17."""
    import nflreadpy as nfl
    from custom_scoring import apply_custom_scoring
    stats = nfl.load_player_stats(list(seasons)).to_pandas()
    stats["position"] = stats["position"].replace("FB", "RB")
    stats = stats[(stats["season_type"] == "REG") & (stats["week"] <= LAST_WEEK)
                  & stats["position"].isin(POSITIONS)]
    return apply_custom_scoring(stats)[["player_id", "player_display_name", "position", "season",
                                        "week", "league_points"]]


def kickoff_dates(seasons):
    import nflreadpy as nfl
    games = nfl.load_schedules(list(seasons)).to_pandas()
    return pd.to_datetime(games[games["week"] == 1].groupby("season")["gameday"].min()).to_dict()


def _read_ff(name, loader):
    """nflreadpy download, or a local copy of the dynastyprocess files in FF_DATA_DIR."""
    folder = os.environ.get("FF_DATA_DIR")
    if folder:
        path = os.path.join(folder, name)
        return pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path, low_memory=False)
    return loader().to_pandas()


def load_preseason_ranks(kickoffs):
    """The last consensus list before each season's first game, one row per player."""
    import nflreadpy as nfl
    ranks = _read_ff("db_fpecr.parquet", lambda: nfl.load_ff_rankings("all"))
    ids = _read_ff("db_playerids.csv", nfl.load_ff_playerids)
    page = ranks["fp_page"].astype(str).str.extract(r"([a-z-]+)(?:\.php)?$")[0]
    ranks = ranks.assign(list=page.map({v: k for k, v in LISTS.items()}),
                         date=pd.to_datetime(ranks["scrape_date"]),
                         fantasypros_id=pd.to_numeric(ranks["id"], errors="coerce"))
    ranks = ranks[ranks["list"].notna()]
    keep = []
    for season, kickoff in kickoffs.items():
        window = ranks[(ranks["date"] < kickoff) & (ranks["date"] > kickoff - pd.Timedelta(days=45))]
        for _, group in window.groupby("list"):
            keep.append(group[group["date"] == group["date"].max()].assign(season=season))
    out = pd.concat(keep)
    ids = ids.assign(fantasypros_id=pd.to_numeric(ids["fantasypros_id"], errors="coerce"),
                     espn_id=pd.to_numeric(ids["espn_id"], errors="coerce"))
    ids = ids.dropna(subset=["fantasypros_id"]).drop_duplicates("fantasypros_id")
    out = out.merge(ids[["fantasypros_id", "gsis_id", "espn_id"]], on="fantasypros_id", how="left")
    out["pos"] = out["pos"].replace("DST", "D/ST")
    out = out[out["pos"].isin(POSITIONS + ["D/ST"])].sort_values(["list", "season", "ecr"])
    out["pick"] = out.groupby(["list", "season"]).cumcount() + 1
    out["pos_rank"] = out.groupby(["list", "season", "pos"]).cumcount() + 1
    return out[["list", "season", "player", "pos", "ecr", "pick", "pos_rank", "gsis_id", "espn_id"]]


def season_values(scores, teams, slots):
    """(value over replacement per player-season, replacement points per game per season)."""
    starting = {s: int(n or 0) for s, n in slots.items() if s not in NON_STARTING and int(n or 0) > 0}
    fixed = {p: starting.get(p, 0) * teams for p in POSITIONS}
    flexible = []
    for slot, count in starting.items():
        can = [p for p in POSITIONS if slot in POSITION_SLOTS[p]]
        if len(can) > 1:
            flexible += [can] * (count * teams)
    flexible.sort(key=len)                       # narrow slots (FLEX) before wide ones (OP)
    values, levels = [], []
    for season, games in scores.groupby("season"):
        players = games.groupby("player_id").agg(ppg=("league_points", "mean"), games=("week", "nunique"),
                                                 pos=("position", "first"))
        quality = players["ppg"] * players["games"] / (players["games"] + PRIOR_GAMES)
        weekly = {p: [] for p in POSITIONS}
        for _, week in games.groupby("week"):
            active = quality.loc[week["player_id"].unique()]
            pos = players["pos"].loc[active.index]
            pool = {p: np.sort(active[pos == p].to_numpy())[::-1] for p in POSITIONS}
            used = dict(fixed)
            for can in flexible:
                best = max(can, key=lambda p: pool[p][used[p]])
                used[best] += 1
            for p in POSITIONS:
                weekly[p].append(pool[p][used[p]])
        level = {p: float(np.mean(v)) for p, v in weekly.items()}
        levels.append({"season": season, **level})
        above = (players["ppg"] - players["pos"].map(level)) * players["games"]
        players["value"] = above.clip(lower=0) * LAST_WEEK / games["week"].nunique()
        values.append(players.assign(season=season).reset_index())
    return pd.concat(values, ignore_index=True), pd.DataFrame(levels)


def priced_picks(ranks, values, teams):
    """Drafted players with the value they returned and the value their pick normally returns."""
    picks = ranks[(ranks["pick"] <= teams * ROSTER_ROUNDS) & ranks["pos"].isin(SKILL)]
    picks = picks.merge(values[["player_id", "season", "value"]], how="left",
                        left_on=["gsis_id", "season"], right_on=["player_id", "season"])
    picks["value"] = picks["value"].fillna(0.0)          # never played: worth nothing
    parts = []
    for _, group in picks.groupby("list"):
        fit = IsotonicRegression(increasing=False).fit(group["pick"], group["value"])
        parts.append(group.assign(price=fit.predict(group["pick"])))
    out = pd.concat(parts)
    out["edge"] = out["value"] - out["price"]
    return out


def edge_table(picks, draws=2000, seed=0):
    """Average edge per position and list, with a 90% range from resampling whole seasons."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, group in picks.groupby("list"):
        by_season = group.groupby(["season", "pos"])["edge"].mean().unstack()
        for pos in SKILL:
            e = by_season[pos].dropna().to_numpy()
            boot = e[rng.integers(0, len(e), (draws, len(e)))].mean(axis=1)
            rows.append({"list": name, "position": pos, "edge": e.mean(), "low": np.percentile(boot, 5),
                         "high": np.percentile(boot, 95), "seasons_underpriced": int((e > 0).sum()),
                         "seasons": len(e)})
    return pd.DataFrame(rows).round(1)


def value_curves(ranks, values, depth=70):
    """Expected season value by preseason positional rank (never rises as rank gets worse)."""
    # Positional order comes from the 1-QB list, which reaches back one season further
    r = ranks[(ranks["list"] == "1QB") & ranks["pos"].isin(POSITIONS) & (ranks["pos_rank"] <= depth)]
    r = r.merge(values[["player_id", "season", "value"]], how="left",
                left_on=["gsis_id", "season"], right_on=["player_id", "season"]).fillna({"value": 0.0})
    curves = {}
    for pos, group in r.groupby("pos"):
        fit = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(group["pos_rank"], group["value"])
        curves[pos] = fit.predict(np.arange(1, depth + 1))
    return pd.DataFrame(curves, index=pd.RangeIndex(1, depth + 1, name="pos_rank")).round(1)


def run(teams=None, last_season=None):
    from env_config import SEASON_ID
    teams, slots = league_shape(teams)
    seasons = range(FIRST_SEASON, (last_season or SEASON_ID) + 1)
    ranks = load_preseason_ranks(kickoff_dates(seasons))
    values, levels = season_values(load_scores(seasons), teams, slots)
    picks = priced_picks(ranks, values, teams)
    return {"teams": teams, "slots": slots, "ranks": ranks, "values": values, "levels": levels,
            "edges": edge_table(picks), "curves": value_curves(ranks, values)}


def main():
    parser = argparse.ArgumentParser(description="Position value vs. draft price")
    parser.add_argument("--teams", type=int, help="league size (default: from the league snapshot, else 10)")
    parser.add_argument("--last-season", type=int)
    args = parser.parse_args()
    result = run(args.teams, args.last_season)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    result["edges"].to_csv(os.path.join(OUTPUT_DIR, "position_value.csv"), index=False)
    result["curves"].to_csv(os.path.join(OUTPUT_DIR, "position_curves.csv"))
    print(f"\n{result['teams']} teams, slots {result['slots']}")
    print("\nReplacement level (points per game)")
    print(result["levels"].drop(columns="season").mean().round(1).to_string())
    print("\nSeason value by preseason positional rank (points above replacement)")
    print(result["curves"].loc[[1, 3, 6, 12, 18, 24, 36, 48]].to_string())
    print("\nEdge per pick vs. the draft lists (+ = underpriced; 90% range)")
    print(result["edges"].to_string(index=False))


if __name__ == "__main__":
    main()
