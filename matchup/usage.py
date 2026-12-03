"""
Usage / opportunity model
=========================

How much of the offense runs through a player, which is more stable week to
week than the fantasy points it produces.

Per player-game (then averaged over the prior 3 and 6 games):
  snap_share        share of the team's offensive snaps (PFR snap counts)
  target_share      share of team targets
  air_yards_share   share of team air yards
  wopr              weighted opportunity rating (1.5 x target share + 0.7 x air share)
  carry_share       share of team designed carries
  rz_target_share   share of team targets inside the 20
  gl_carry_share    share of team carries inside the 10
  xfp               expected fantasy points for the player's opportunities
                    (nflverse ff_opportunity model; PPR-based, used as a
                    volume-and-location signal, not as a point estimate)
  xfp_rec, xfp_rush, xfp_pass   the same, split by channel
  fp_over_expected  actual minus expected fantasy points (efficiency)

All features are lagged: a row for week W only uses games before week W.
"""

import numpy as np
import pandas as pd

from matchup.common import cached_load, lagged_rolling

RAW_USAGE = [
    "snap_share", "target_share", "air_yards_share", "wopr", "carry_share",
    "rz_target_share", "gl_carry_share", "xfp", "xfp_rec", "xfp_rush", "xfp_pass",
    "fp_over_expected",
]
FEATURES = [f"use_{c}_avg{w}" for c in RAW_USAGE for w in (3, 6)]


def load_usage_sources(seasons, current_season=None):
    import nflreadpy as nfl
    snaps = cached_load("snap_counts", nfl.load_snap_counts, seasons, current_season)
    rosters = cached_load("rosters_weekly", nfl.load_rosters_weekly, seasons, current_season,
                          columns=["season", "week", "team", "position", "status", "full_name",
                                   "gsis_id", "pfr_id", "espn_id", "game_type"])
    opportunity = cached_load("ff_opportunity", nfl.load_ff_opportunity, seasons, current_season)
    return snaps, rosters, opportunity


def pfr_to_gsis(rosters):
    ids = rosters[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    return dict(zip(ids["pfr_id"], ids["gsis_id"]))


def snap_shares(snaps, rosters):
    snaps = snaps[snaps["game_type"] == "REG"].copy()
    snaps["player_id"] = snaps["pfr_player_id"].map(pfr_to_gsis(rosters))
    snaps = snaps.dropna(subset=["player_id"])
    snaps["snap_share"] = pd.to_numeric(snaps["offense_pct"], errors="coerce")
    snaps["offense_snaps"] = pd.to_numeric(snaps["offense_snaps"], errors="coerce")
    return snaps[["player_id", "season", "week", "team", "snap_share", "offense_snaps", "position"]]


def red_zone_shares(pbp):
    plays = pbp[(pbp["two_point_attempt"].fillna(0) == 0)]
    rz_targets = plays[(plays["yardline_100"] <= 20) & plays["receiver_player_id"].notna()]
    gl_carries = plays[(plays["yardline_100"] <= 10) & (plays["rush"] == 1) & plays["rusher_player_id"].notna()]
    t = rz_targets.groupby(["season", "week", "posteam", "receiver_player_id"]).size().rename("rz_targets").reset_index()
    t["rz_target_share"] = t["rz_targets"] / t.groupby(["season", "week", "posteam"])["rz_targets"].transform("sum")
    c = gl_carries.groupby(["season", "week", "posteam", "rusher_player_id"]).size().rename("gl_carries").reset_index()
    c["gl_carry_share"] = c["gl_carries"] / c.groupby(["season", "week", "posteam"])["gl_carries"].transform("sum")
    t = t.rename(columns={"receiver_player_id": "player_id"})[["player_id", "season", "week", "rz_target_share"]]
    c = c.rename(columns={"rusher_player_id": "player_id"})[["player_id", "season", "week", "gl_carry_share"]]
    return t, c


def build_raw_usage(player_stats, pbp, snaps, rosters, opportunity):
    """One row per player-game with the raw (same-week) usage numbers."""
    stats = player_stats[player_stats["season_type"] == "REG"].copy()
    team_carries = stats.groupby(["team", "season", "week"])["carries"].transform("sum")
    stats["carry_share"] = np.where(team_carries > 0, stats["carries"].fillna(0) / team_carries, np.nan)
    usage = stats[["player_id", "season", "week", "team", "target_share", "air_yards_share", "wopr", "carry_share"]]

    snap = snap_shares(snaps, rosters)[["player_id", "season", "week", "snap_share"]]
    usage = usage.merge(snap.drop_duplicates(["player_id", "season", "week"]), on=["player_id", "season", "week"], how="outer")

    rz, gl = red_zone_shares(pbp)
    usage = usage.merge(rz, on=["player_id", "season", "week"], how="left")
    usage = usage.merge(gl, on=["player_id", "season", "week"], how="left")

    if not opportunity.empty:
        opp = opportunity.rename(columns={
            "total_fantasy_points_exp": "xfp", "rec_fantasy_points_exp": "xfp_rec",
            "rush_fantasy_points_exp": "xfp_rush", "pass_fantasy_points_exp": "xfp_pass",
        })
        opp["fp_over_expected"] = opp["total_fantasy_points"] - opp["xfp"]
        opp["week"] = pd.to_numeric(opp["week"], errors="coerce")
        opp["season"] = pd.to_numeric(opp["season"], errors="coerce")
        keep = ["player_id", "season", "week", "xfp", "xfp_rec", "xfp_rush", "xfp_pass", "fp_over_expected"]
        usage = usage.merge(opp[keep].drop_duplicates(["player_id", "season", "week"]),
                            on=["player_id", "season", "week"], how="left")

    # players who played but had no red-zone looks get 0, not missing
    played = usage["snap_share"].fillna(0) > 0
    for col in ("rz_target_share", "gl_carry_share", "target_share", "air_yards_share", "wopr", "carry_share"):
        usage.loc[played & usage[col].isna(), col] = 0.0
    usage = usage.dropna(subset=["player_id"])
    usage = usage[(usage["snap_share"].fillna(0) > 0) | usage["target_share"].notna()]
    return usage.drop_duplicates(["player_id", "season", "week"]).reset_index(drop=True)


def usage_features(raw_usage, targets):
    """
    Lagged 3/6-game usage averages for each (player_id, season, week) in
    `targets`. Target rows that haven't been played yet (next week) are
    added as empty games so the trailing windows end at the last real game.
    """
    raw = raw_usage[["player_id", "season", "week"] + RAW_USAGE].copy()
    keys = targets[["player_id", "season", "week"]].drop_duplicates()
    stubs = keys.merge(raw[["player_id", "season", "week"]], how="left", indicator=True)
    stubs = stubs[stubs["_merge"] == "left_only"].drop(columns="_merge")
    frame = pd.concat([raw, stubs], ignore_index=True)
    frame, cols = lagged_rolling(frame, "player_id", RAW_USAGE, prefix="use_")
    return keys.merge(frame[["player_id", "season", "week"] + cols], on=["player_id", "season", "week"], how="left")
