"""
Shared helpers for the matchup models: paths, cached nflverse loaders,
team-name mapping, and the trailing-window helpers every model uses.

Every feature in this folder is "as of kickoff": it only uses games played
before the week it describes, so it is safe for both backtesting and
projecting an upcoming week.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

MATCHUP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(MATCHUP_DIR)
CACHE_DIR = os.path.join(MATCHUP_DIR, "cache")
OUTPUT_DIR = os.path.join(MATCHUP_DIR, "output")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Seasons used for training and the season being projected
FIRST_SEASON = 2018
DEFAULT_SEASON = 2026

# ESPN abbreviations that differ from nflverse
ESPN_TO_NFLVERSE = {
    "WSH": "WAS", "JAX": "JAX", "LAR": "LA", "LV": "LV", "OAK": "LV",
    "SD": "LAC", "STL": "LA", "JAC": "JAX",
}

# Home time zone of each team (hours offset from Eastern)
TEAM_TZ = {
    "ARI": -2, "ATL": 0, "BAL": 0, "BUF": 0, "CAR": 0, "CHI": -1, "CIN": 0,
    "CLE": 0, "DAL": -1, "DEN": -2, "DET": 0, "GB": -1, "HOU": -1, "IND": 0,
    "JAX": 0, "KC": -1, "LA": -3, "LAC": -3, "LV": -3, "MIA": 0, "MIN": -1,
    "NE": 0, "NO": -1, "NYG": 0, "NYJ": 0, "PHI": 0, "PIT": 0, "SEA": -3,
    "SF": -3, "TB": 0, "TEN": -1, "WAS": 0,
}


def ensure_dirs():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def to_nflverse_team(team):
    team = str(team).strip().upper()
    return ESPN_TO_NFLVERSE.get(team, team)


def cached_load(name, loader, seasons, current_season=None, max_age_hours=12, columns=None):
    """
    Load an nflverse table one season at a time, caching each season on disk.

    Past seasons never change, so they're cached for good. The current
    season is re-downloaded when its cache is older than max_age_hours.
    """
    ensure_dirs()
    current_season = DEFAULT_SEASON if current_season is None else current_season
    frames = []
    for season in sorted(set(int(s) for s in seasons)):
        path = os.path.join(CACHE_DIR, f"{name}_{season}.parquet")
        fresh = os.path.exists(path) and (
            season < current_season or time.time() - os.path.getmtime(path) < max_age_hours * 3600
        )
        if fresh:
            frames.append(pd.read_parquet(path))
            continue
        try:
            frame = loader([season]).to_pandas()
        except Exception as exc:  # a season that isn't published yet, or no network
            if os.path.exists(path):
                print(f"    ! could not refresh {name} {season} ({exc}); using cached copy")
                frames.append(pd.read_parquet(path))
            else:
                print(f"    ! could not load {name} for {season}: {exc}")
            continue
        if columns is not None:
            frame = frame[[c for c in columns if c in frame.columns]]
        try:
            frame.to_parquet(path, index=False)
        except Exception:
            pass
        frames.append(frame)
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_schedules(seasons, current_season=None):
    import nflreadpy as nfl
    sched = cached_load("schedules", nfl.load_schedules, seasons, current_season, max_age_hours=6)
    return sched[sched["game_type"] == "REG"].copy()


PBP_COLUMNS = [
    "game_id", "season", "week", "season_type", "posteam", "defteam", "play_type",
    "pass", "rush", "qb_dropback", "qb_scramble", "sack", "qb_hit", "epa", "success",
    "yards_gained", "air_yards", "cpoe", "yardline_100", "down", "wp",
    "half_seconds_remaining", "pass_oe", "xpass", "two_point_attempt",
    "passer_player_id", "receiver_player_id", "rusher_player_id",
    "complete_pass", "touchdown", "pass_touchdown", "rush_touchdown",
    "interception", "fumble_lost", "game_seconds_remaining", "score_differential",
]


def load_pbp(seasons, current_season=None):
    import nflreadpy as nfl
    pbp = cached_load("pbp", nfl.load_pbp, seasons, current_season, columns=PBP_COLUMNS)
    pbp = pbp[pbp["season_type"] == "REG"]
    return pbp


def team_game_table(schedules):
    """One row per team per game: team, opponent, home flag and schedule fields."""
    base_cols = ["game_id", "season", "week", "gameday", "gametime", "location",
                 "spread_line", "total_line", "div_game", "roof", "surface"]
    base_cols = [c for c in base_cols if c in schedules.columns]
    home = schedules[base_cols + ["home_team", "away_team", "home_rest", "away_rest"]].rename(
        columns={"home_team": "team", "away_team": "opponent", "home_rest": "rest", "away_rest": "opp_rest"}
    )
    home["is_home"] = 1
    away = schedules[base_cols + ["home_team", "away_team", "home_rest", "away_rest"]].rename(
        columns={"away_team": "team", "home_team": "opponent", "away_rest": "rest", "home_rest": "opp_rest"}
    )
    away["is_home"] = 0
    games = pd.concat([home, away], ignore_index=True)
    games["listed_home"] = games["is_home"]  # nflverse's home side, even at neutral sites
    games.loc[games["location"].astype(str).str.lower() == "neutral", "is_home"] = 0
    return games.sort_values(["team", "season", "week"]).reset_index(drop=True)


def lagged_rolling(frame, group_col, columns, windows=(3, 6), prefix=""):
    """Trailing means of `columns` over prior games only (shift before rolling)."""
    frame = frame.sort_values([group_col, "season", "week"]).reset_index(drop=True)
    shifted = frame.groupby(group_col, sort=False, dropna=False)[columns].shift(1)
    shifted[group_col] = frame[group_col].to_numpy()
    new_cols = []
    for window in windows:
        rolled = (
            shifted.groupby(group_col, sort=False, dropna=False)[columns]
            .rolling(window, min_periods=1).mean()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        for column in columns:
            name = f"{prefix}{column}_avg{window}"
            frame[name] = rolled[column].to_numpy()
            new_cols.append(name)
    return frame, new_cols


def weighted_prior_mean(values, weights, prior, prior_weight):
    """Shrink a weighted mean toward `prior` as if it had `prior_weight` extra samples."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = ~np.isnan(values)
    total = (values[mask] * weights[mask]).sum() + prior * prior_weight
    return total / (weights[mask].sum() + prior_weight)
