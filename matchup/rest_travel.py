"""
Rest and travel model
=====================

Schedule spots that can tilt a game: short weeks, coming off a bye, long
trips across time zones, West-coast teams playing early East-coast games,
neutral-site and international games, and prime-time kickoffs.

Features (one row per team per game, keyed by team/season/week):
  rest_days, rest_advantage (team rest minus opponent rest)
  short_week (5 or fewer days), off_bye (12+ days)
  is_home, neutral_site, div_game, dome
  tz_shift  hours the team's body clock is moved (away games only; 0 at home)
  body_clock_early  West-coast team in a 1:00 PM Eastern kickoff on the road
  primetime  kickoff 7:00 PM Eastern or later
"""

import numpy as np
import pandas as pd

from matchup.common import TEAM_TZ, team_game_table

FEATURES = [
    "rest_days", "rest_advantage", "short_week", "off_bye", "is_home",
    "neutral_site", "div_game", "dome", "tz_shift", "body_clock_early", "primetime",
]


def build_rest_travel_features(schedules):
    games = team_game_table(schedules)
    games["rest_days"] = pd.to_numeric(games["rest"], errors="coerce")
    opp_rest = pd.to_numeric(games["opp_rest"], errors="coerce")
    games["rest_advantage"] = games["rest_days"] - opp_rest
    games["short_week"] = (games["rest_days"] <= 5).astype(int)
    games["off_bye"] = (games["rest_days"] >= 12).astype(int)
    games["neutral_site"] = (games["location"].astype(str).str.lower() == "neutral").astype(int)
    games["div_game"] = pd.to_numeric(games["div_game"], errors="coerce").fillna(0).astype(int)
    games["dome"] = games["roof"].astype(str).str.lower().isin(["dome", "closed"]).astype(int)

    team_tz = games["team"].map(TEAM_TZ)
    opp_tz = games["opponent"].map(TEAM_TZ)
    shift = np.where(games["is_home"] == 1, 0, (opp_tz - team_tz).abs())
    shift = np.where(games["neutral_site"] == 1, np.maximum(shift, 3), shift)  # overseas/neutral
    games["tz_shift"] = shift

    kickoff_hour = pd.to_numeric(games["gametime"].astype(str).str.slice(0, 2), errors="coerce")
    games["primetime"] = (kickoff_hour >= 19).astype(int)
    games["body_clock_early"] = (
        (games["is_home"] == 0) & (team_tz <= -3) & (kickoff_hour <= 13)
    ).astype(int)
    return games[["team", "season", "week"] + FEATURES].reset_index(drop=True)
