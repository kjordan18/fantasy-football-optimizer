"""
Builds every matchup feature group and attaches them to player-weeks.

    ctx = build_context(seasons=range(2018, 2027), current_season=2026)
    frame, groups = attach_matchup_features(player_weeks, ctx)

`player_weeks` needs player_id, team, opponent_team, season, week, position.
Rows for an unplayed week (next week's projection) work too: every feature
only looks at games before that week.

Feature groups (column lists in the returned `groups` dict):
  vegas        Vegas implied totals and spread              (vegas.py)
  usage        snap / target / carry / red-zone shares, xFP  (usage.py)
  teammates    vacated opportunity, QB quality and changes   (teammates.py)
  units        own and opposing position-group ratings       (unit_ratings.py)
  rest_travel  rest, bye, time zones, prime time             (rest_travel.py)
  form, named_starter  long-run form and depth-chart starter flags (form.py)
"""

import os

import numpy as np
import pandas as pd

from matchup import rest_travel, teammates, unit_ratings, usage, vegas
from matchup.common import (
    DEFAULT_SEASON, cached_load, load_pbp, load_schedules, team_game_table,
)

GROUP_ORDER = ["vegas", "usage", "teammates", "units", "rest_travel", "availability"]
GROUP_LABELS = {
    "vegas": "Vegas lines",
    "usage": "Usage / opportunity",
    "teammates": "Teammate availability + QB",
    "units": "Position-group ratings",
    "rest_travel": "Rest and travel",
    "availability": "Depth chart + injury report",
}


def build_context(seasons, current_season=DEFAULT_SEASON, verbose=True):
    """Download (or read cached) nflverse tables and build the season-level models."""
    import nflreadpy as nfl

    seasons = sorted(set(seasons))
    pbp_seasons = [min(seasons) - 1] + seasons     # ratings for week 1 need last season
    say = print if verbose else (lambda *a, **k: None)

    say("    loading schedules, play-by-play, player stats ...")
    schedules = load_schedules(pbp_seasons, current_season)
    pbp = load_pbp(pbp_seasons, current_season)
    player_stats = cached_load("player_stats", nfl.load_player_stats, pbp_seasons, current_season)
    player_stats = player_stats[player_stats["season_type"] == "REG"]
    say("    loading snap counts, rosters, expected-points, injuries ...")
    snaps, rosters, opportunity = usage.load_usage_sources(pbp_seasons, current_season)
    injuries = teammates.load_injuries(seasons, current_season)

    positions = unit_ratings.receiver_position_map(player_stats)
    games = team_game_table(schedules)

    say("    building Vegas and rest/travel tables ...")
    vegas_tbl = vegas.build_vegas_features(schedules)
    rest_tbl = rest_travel.build_rest_travel_features(schedules)

    say("    building usage history ...")
    raw_usage = usage.build_raw_usage(player_stats, pbp, snaps, rosters, opportunity)

    say("    rating every team's units week by week (opponent-adjusted) ...")
    target_weeks = games[games["season"].isin(seasons)][["season", "week"]].drop_duplicates().to_numpy().tolist()
    ratings = unit_ratings.build_unit_ratings(pbp, positions, target_weeks)

    say("    rating quarterbacks ...")
    starters, latest_qb, lg_qb = teammates.qb_ratings(pbp)

    try:
        from matchup import questionable
        teammates.Q_MODEL.clear()
        teammates.Q_MODEL.update(questionable.all_probabilities(
            injuries, rosters, snaps, [s for s in seasons if s >= current_season - 2], say=say))
    except Exception as exc:      # noqa: BLE001  (fall back to practice-status rates)
        say(f"    ! questionable model unavailable ({exc}); using practice-status rates")

    gameday = None
    if os.environ.get("FF_GAMEDAY"):
        from matchup.gameday import gameday_statuses
        gameday = gameday_statuses(current_season, rosters, say=say)

    return {
        "gameday": gameday,
        "seasons": seasons, "current_season": current_season,
        "schedules": schedules, "games": games, "pbp": pbp, "player_stats": player_stats,
        "snaps": snaps, "rosters": rosters, "opportunity": opportunity, "injuries": injuries,
        "positions": positions, "vegas": vegas_tbl, "rest": rest_tbl, "raw_usage": raw_usage,
        "ratings": ratings, "qb_starters": starters, "qb_latest": latest_qb, "qb_league": lg_qb,
    }


def _future_weeks(ctx, frame):
    """Weeks in frame where at least one team hasn't played yet (e.g. Sunday after Thursday's game)."""
    played = ctx["raw_usage"][["team", "season", "week"]].dropna().drop_duplicates()
    played_n = played.groupby(["season", "week"]).size().rename("_played")
    sched_n = ctx["games"][["team", "season", "week"]].drop_duplicates().groupby(["season", "week"]).size().rename("_teams")
    keys = frame[["season", "week"]].drop_duplicates()
    merged = keys.merge(played_n.reset_index(), how="left").merge(sched_n.reset_index(), how="left")
    unfinished = merged["_played"].isna() | (merged["_played"] < merged["_teams"].fillna(0))
    return merged[unfinished][["season", "week"]].to_numpy().tolist()


def _projected_starters(ctx, season, week, availability_ids_out):
    """Expected starting QB per team for an unplayed week."""
    starters = ctx["qb_starters"]
    past = starters[(starters["season"] < season) | ((starters["season"] == season) & (starters["week"] < week))]
    last = past.sort_values(["season", "week"]).groupby("team").tail(1)
    rosters = ctx["rosters"]
    ros = rosters[(rosters["season"] == season)]
    latest_ros = ros[ros["week"] == ros["week"].max()] if not ros.empty else ros
    pbp = ctx["pbp"]
    recent = pbp[(pbp["season"] >= season - 1) & (pbp["qb_dropback"] == 1)]
    dropbacks = recent.groupby(["posteam", "passer_player_id"]).size()

    rows = []
    for _, row in last.iterrows():
        team, qb = row["team"], row["qb_id"]
        if qb in availability_ids_out or (
            not latest_ros.empty and qb in set(latest_ros[latest_ros["team"] != team]["gsis_id"])
        ):
            options = latest_ros[(latest_ros["team"] == team) & (latest_ros["position"] == "QB")
                                 & (latest_ros["status"] == "ACT") & ~latest_ros["gsis_id"].isin(availability_ids_out)]
            ranked = sorted(options["gsis_id"].dropna(), key=lambda q: -dropbacks.get((team, q), 0))
            qb = ranked[0] if ranked else None
        rows.append({"team": team, "season": season, "week": week, "qb_id": qb})
    return pd.DataFrame(rows)


def attach_matchup_features(frame, ctx, verbose=False):
    """Return (frame with all feature columns, {group: [columns]}) for player-weeks in `frame`."""
    say = print if verbose else (lambda *a, **k: None)
    out = frame.copy()
    keys = ["team", "season", "week"]
    groups = {}

    # ---- Vegas
    out = out.merge(ctx["vegas"], on=keys, how="left")
    groups["vegas"] = list(vegas.FEATURES)

    # ---- Rest and travel
    out = out.merge(ctx["rest"], on=keys, how="left")
    groups["rest_travel"] = list(rest_travel.FEATURES)

    # ---- Usage
    use = usage.usage_features(ctx["raw_usage"], out[["player_id", "season", "week"]])
    out = out.merge(use, on=["player_id", "season", "week"], how="left")
    groups["usage"] = list(usage.FEATURES)

    # ---- Teammates
    availability = None
    future_starters = None
    future = _future_weeks(ctx, out)
    if future:
        avail_parts, starter_parts = [], []
        for season, week in future:
            raw = ctx["raw_usage"]
            recent = raw[(raw["season"] == season) & (raw["week"] >= week - 3) & (raw["week"] < week)]
            regular_ids = recent[["player_id", "team"]].dropna().drop_duplicates().itertuples(index=False, name=None)
            avail, has_report = teammates.project_availability(
                ctx["rosters"], ctx["injuries"], season, week, list(regular_ids), gameday=ctx.get("gameday")
            )
            say(f"    week {week}: injury report {'found' if has_report else 'not published yet (using roster status only)'}; "
                f"{int((avail['playing'] == 0).sum()) if not avail.empty else 0} regulars expected out, "
                f"{int(((avail['playing'] > 0) & (avail['playing'] < 1)).sum()) if not avail.empty else 0} questionable"
                f"{' (game-day statuses applied)' if ctx.get('gameday') else ''}")
            avail_parts.append(avail)
            out_ids = set(avail.loc[avail["playing"] == 0, "player_id"]) if not avail.empty else set()
            starter_parts.append(_projected_starters(ctx, season, week, out_ids))
        availability = pd.concat(avail_parts, ignore_index=True)
        future_starters = pd.concat(starter_parts, ignore_index=True)

    pregame = (ctx["injuries"], ctx["rosters"], ctx["pregame_seasons"]) if ctx.get("pregame_seasons") else None
    team_abs, absent = teammates.build_team_absences(
        ctx["raw_usage"], ctx["positions"], ctx["games"], availability, pregame=pregame
    )
    qb_frame = teammates.qb_features(ctx["qb_starters"], ctx["qb_latest"], ctx["qb_league"], future_starters)
    tm = teammates.teammate_features(out[["player_id", "team", "season", "week"]].drop_duplicates(),
                                     team_abs, absent, qb_frame)
    out = out.merge(tm, on=["player_id", "team", "season", "week"], how="left")
    groups["teammates"] = list(teammates.FEATURES)

    # ---- Unit ratings
    games = ctx["games"][["team", "opponent", "season", "week"]]
    units = unit_ratings.player_unit_features(ctx["ratings"], games)
    out = out.merge(units, on=keys, how="left")
    pos = out["position"].astype(str).str.upper()
    for side in ("own_off", "opp_def", "matchup"):
        values = np.full(len(out), np.nan)
        for p, metric in (("WR", "tgt_epa_WR"), ("TE", "tgt_epa_TE"), ("RB", "tgt_epa_RB"), ("QB", "pass_epa"), ("K", "pass_epa")):
            col = f"unit_{side}_{metric}"
            if col in out:
                values = np.where(pos == p, out[col], values)
        out[f"unit_{side}_pos_target_epa"] = values
    position_specific = [c for c in out.columns if c.startswith("unit_") and "tgt_epa_" in c]
    out = out.drop(columns=position_specific)
    groups["units"] = [c for c in out.columns if c.startswith("unit_")]
    try:
        import availability
        out = availability.attach_availability(out, current_season=ctx.get("current_season"))
        groups["availability"] = list(availability.FEATURES)
    except Exception as exc:  # depth charts are optional
        say(f"    depth charts / injury reports skipped: {exc}")
        groups["availability"] = []
    # ---- Situations (QB gating, return from absence, new team, rookie prior): matchup/situations.py
    try:
        from matchup import situations
        out = situations.attach_situations(out, ctx)
        for g, cols in situations.GROUPS.items():
            groups[g] = list(cols)
    except Exception as exc:  # optional
        say(f"    situation features skipped: {exc}")
        for g in ("sit_qb", "sit_return", "sit_newteam", "sit_rookie"):
            groups[g] = []
    # ---- Long-run form + named starter (matchup/form.py)
    try:
        from matchup import form
        out, form_groups = form.attach_form_and_starters(out, ctx)
        groups.update(form_groups)
    except Exception as exc:  # optional
        say(f"    long-run form / named-starter features skipped: {exc}")
        groups["form"], groups["named_starter"] = [], []
    return out, groups
