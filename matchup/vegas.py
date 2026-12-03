"""
Vegas lines model
=================

Turns the betting spread and over/under from nflverse schedules into each
team's implied points for the game. nflverse's `spread_line` is the home
team's expected margin (positive = home favored), so

    home implied = (total + spread) / 2
    away implied = (total - spread) / 2

Lines for upcoming games are filled in by nflverse during the week, so the
same features exist for backtests and for next week's projection.

Features (one row per team per game, keyed by team/season/week):
  vegas_implied_total      points the market expects this team to score
  vegas_opp_implied_total  points the market expects the opponent to score
  vegas_spread             this team's expected margin (positive = favored)
  vegas_game_total         over/under
  vegas_implied_vs_avg     implied total minus the team's own trailing
                           6-game average of implied totals (is this week
                           an unusually good or bad scoring spot?)
"""

import numpy as np
import pandas as pd

from matchup.common import team_game_table

FEATURES = [
    "vegas_implied_total", "vegas_opp_implied_total", "vegas_spread",
    "vegas_game_total", "vegas_implied_vs_avg",
]


def build_vegas_features(schedules):
    games = team_game_table(schedules)
    home_margin = pd.to_numeric(games["spread_line"], errors="coerce")
    total = pd.to_numeric(games["total_line"], errors="coerce")
    team_margin = np.where(games["listed_home"] == 1, home_margin, -home_margin)
    games["vegas_spread"] = team_margin
    games["vegas_game_total"] = total
    games["vegas_implied_total"] = (total + games["vegas_spread"]) / 2
    games["vegas_opp_implied_total"] = (total - games["vegas_spread"]) / 2
    games = games.sort_values(["team", "season", "week"])
    trailing = games.groupby("team")["vegas_implied_total"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).mean()
    )
    games["vegas_implied_vs_avg"] = games["vegas_implied_total"] - trailing
    return games[["team", "season", "week"] + FEATURES].reset_index(drop=True)
