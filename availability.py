"""
Who was actually expected to play each week: historical depth charts + injury reports
=====================================================================================

ESPN beat us mostly on players who didn't really have a role that week: backup
QBs who kept their old starter averages, benched RBs, and so on. This module
gives every player-week the depth-chart rank and injury-report status that were
known *before* that week's game, so the model can learn from them and the
backtest scores the same information we'd have on a real Sunday.

    from availability import attach_availability
    frame = attach_availability(frame)      # needs player_id, team, season, week, position

Adds:
  avail_depth_rank     1 = starter at his position on the team's depth chart, 2 = backup, ...
                       (NaN when he isn't listed)
  avail_depth_listed   1 if he's on the depth chart at all
  avail_injury_status  0 none, 1 questionable, 2 doubtful, 3 out (that week's final report)

Sources (nflverse, via nflreadpy): weekly depth charts for 2001-2024; for 2025 on,
nflverse stores dated snapshots, and we take each team's last snapshot before
its game day. Injury reports 2009 on. Everything is cached in
benchmark/cache/availability_<first>_<last>.pkl.
"""

import os

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(PROJECT_DIR, "benchmark", "cache")

FEATURES = ["avail_depth_rank", "avail_depth_listed", "avail_injury_status"]
OLD_FORMAT_LAST_SEASON = 2024
POSITION_SLOTS = {
    "QB": {"QB"},
    "RB": {"RB", "HB"},
    "WR": {"WR", "LWR", "RWR", "SWR", "SE", "FL", "Z", "X", "SL"},
    "TE": {"TE", "LTE", "RTE"},
    "K": {"K", "PK"},
}
SLOT_TO_POSITION = {slot: pos for pos, slots in POSITION_SLOTS.items() for slot in slots}
INJURY_CODE = {"questionable": 1, "doubtful": 2, "out": 3}
TEAM_FIX = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def _team(series):
    return series.astype(str).str.upper().replace(TEAM_FIX)


def _old_depth(seasons):
    import nflreadpy as nfl
    d = nfl.load_depth_charts(seasons).to_pandas()
    d = d[(d["game_type"] == "REG") & (d["formation"] == "Offense")].copy()
    d["slot"] = d["depth_position"].astype(str).str.strip().str.upper()
    d["position"] = d["slot"].map(SLOT_TO_POSITION)
    d = d.dropna(subset=["position", "gsis_id", "week"])
    d["rank"] = pd.to_numeric(d["depth_team"], errors="coerce")
    d["team"] = _team(d["club_code"])
    d["week"] = d["week"].astype(int)
    return d[["season", "week", "team", "gsis_id", "position", "rank"]]


def _new_depth(seasons):
    """2025+: dated snapshots. Take each team's last snapshot before its game day."""
    import nflreadpy as nfl
    d = nfl.load_depth_charts(seasons).to_pandas()
    d["slot"] = d["pos_abb"].astype(str).str.strip().str.upper()
    d["position"] = d["slot"].map(SLOT_TO_POSITION)
    d = d.dropna(subset=["position", "gsis_id"]).copy()
    d["dt"] = pd.to_datetime(d["dt"], utc=True)
    d["team"] = _team(d["team"])
    d["rank"] = pd.to_numeric(d["pos_rank"], errors="coerce")

    sched = nfl.load_schedules(seasons).to_pandas()
    sched = sched[sched["game_type"] == "REG"]
    games = pd.concat([
        sched[["season", "week", "gameday", "home_team"]].rename(columns={"home_team": "team"}),
        sched[["season", "week", "gameday", "away_team"]].rename(columns={"away_team": "team"}),
    ])
    games["team"] = _team(games["team"])
    # snapshots are taken around 07:00 UTC; anything up to noon UTC on game day is pre-kickoff
    games["cutoff"] = pd.to_datetime(games["gameday"]).dt.tz_localize("UTC") + pd.Timedelta(hours=12)

    snaps = d[["team", "dt"]].drop_duplicates().sort_values("dt")
    rows = []
    for team, team_games in games.groupby("team"):
        team_times = snaps.loc[snaps["team"] == team, "dt"]
        if team_times.empty:
            continue
        stamps = team_times.reset_index(drop=True)
        ns = stamps.map(lambda ts: ts.value).to_numpy()
        for _, game in team_games.iterrows():
            idx = np.searchsorted(ns, game["cutoff"].value, side="right") - 1
            if idx >= 0:
                rows.append((team, stamps.iloc[idx], int(game["season"]), int(game["week"])))
    pick = pd.DataFrame(rows, columns=["team", "dt", "season", "week"])
    pick["dt"] = pd.to_datetime(pick["dt"], utc=True)
    out = d.merge(pick, on=["team", "dt"], how="inner")
    return out[["season", "week", "team", "gsis_id", "position", "rank"]]


def load_depth_ranks(seasons):
    seasons = sorted(set(seasons))
    old = [s for s in seasons if 2001 <= s <= OLD_FORMAT_LAST_SEASON]
    new = [s for s in seasons if s > OLD_FORMAT_LAST_SEASON]
    parts = []
    if old:
        parts.append(_old_depth(old))
    if new:
        parts.append(_new_depth(new))
    if not parts:
        return pd.DataFrame(columns=["season", "week", "gsis_id", "avail_depth_rank"])
    d = pd.concat(parts, ignore_index=True)
    # best (lowest) rank a player holds at his fantasy position that week
    return (d.groupby(["season", "week", "gsis_id"], as_index=False)["rank"].min()
            .rename(columns={"rank": "avail_depth_rank"}))


def load_injury_status(seasons):
    import nflreadpy as nfl
    seasons = [s for s in sorted(set(seasons)) if s >= 2009]
    if not seasons:
        return pd.DataFrame(columns=["season", "week", "gsis_id", "avail_injury_status"])
    inj = nfl.load_injuries(seasons).to_pandas()
    inj = inj[inj["game_type"] == "REG"].copy()
    inj["avail_injury_status"] = inj["report_status"].astype(str).str.lower().map(INJURY_CODE).fillna(0)
    return (inj.groupby(["season", "week", "gsis_id"], as_index=False)["avail_injury_status"].max())


def availability_table(seasons, current_season=None, refresh=False):
    """(season, week, gsis_id) -> depth rank + injury status, cached; the current season is always refreshed."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    seasons = sorted({int(s) for s in seasons if 2001 <= int(s)})
    current_season = int(current_season or max(seasons))
    seasons = [s for s in seasons if s <= current_season]
    past = [s for s in seasons if s < current_season]
    path = os.path.join(CACHE_DIR, f"availability_{seasons[0]}_{current_season - 1}.pkl")
    history = None
    if past and not refresh and os.path.exists(path):
        history = pd.read_pickle(path)
    if past and history is None:
        history = _build(past)
        history.to_pickle(path)
    parts = [history] if history is not None else []
    if current_season in seasons:
        parts.append(_build([current_season]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _build(seasons):
    depth = load_depth_ranks(seasons)
    injuries = load_injury_status(seasons)
    table = depth.merge(injuries, on=["season", "week", "gsis_id"], how="outer")
    table["season"] = table["season"].astype(int)
    table["week"] = table["week"].astype(int)
    return table


def attach_availability(frame, table=None, current_season=None):
    """Add avail_* columns to player-weeks (needs player_id, season, week)."""
    if table is None:
        seasons = sorted({int(s) for s in pd.to_numeric(frame["season"], errors="coerce").dropna()})
        table = availability_table(seasons, int(current_season) if current_season else None)
    out = frame.drop(columns=[c for c in FEATURES if c in frame.columns]).merge(
        table.rename(columns={"gsis_id": "player_id"}), on=["player_id", "season", "week"], how="left")
    out["avail_depth_listed"] = out["avail_depth_rank"].notna().astype(float)
    # seasons before depth charts exist: leave rank NaN and mark "listed" unknown
    out.loc[out["season"] < 2001, "avail_depth_listed"] = np.nan
    out["avail_injury_status"] = out["avail_injury_status"].fillna(0.0)
    return out
