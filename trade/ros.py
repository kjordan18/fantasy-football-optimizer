"""
Rest-of-season (ROS) projections for every player in your league
=================================================================

For each remaining week of the fantasy season (next week through the
league's last scoring period, playoffs included) every rostered player and
the top free agents are projected with the same per-scoring-channel models
as the weekly projections (weekly_projection_model.py). Each week uses that
week's real opponent, so a tough or soft remaining schedule shows up, and
bye weeks are 0.

  * Next week can use the full matchup + weather projection (run_all.py
    passes it in); later weeks use the main model with the right opponent.
  * Injuries: OUT / doubtful / questionable only cost next week. Players on
    IR are assumed back after IR_WEEKS_OUT weeks unless trade/ros_overrides.csv
    says otherwise (return_week = 0 means out for the season).
  * Weeks after next are scaled by a per-position availability factor (the
    chance a player misses a given game), so a deep bench has real value.
  * Everything re-runs each week, so the numbers update as new stats come in.

    python -m trade.ros                 # next unplayed week through the end
    python -m trade.ros --start-week 14

Writes trade/output/ros_weekly.csv (one row per player-week) and
trade/output/ros_players.csv (one row per player, weeks as columns).
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "trade", "output")
OVERRIDES_PATH = os.path.join(PROJECT_DIR, "trade", "ros_overrides.csv")
WEEKLY_PATH = os.path.join(OUTPUT_DIR, "ros_weekly.csv")
PLAYERS_PATH = os.path.join(OUTPUT_DIR, "ros_players.csv")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# ---- settings ------------------------------------------------------------
IR_WEEKS_OUT = 4               # IR players count from this many weeks after next week (override per player)
# Share of future games a healthy player actually plays (injury risk).
AVAILABILITY = {"QB": 0.94, "RB": 0.89, "WR": 0.91, "TE": 0.92, "K": 0.98, "D/ST": 1.0}
SHORT_TERM_STATUSES = {"OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "DAY_TO_DAY"}
IR_STATUSES = {"IR", "INJURY_RESERVE"}
PROJECTED_POSITIONS = {"QB", "RB", "WR", "TE", "K", "D/ST"}


def log(message, verbose=True):
    if verbose:
        print(f"    {message}")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_overrides(path=OVERRIDES_PATH):
    """name -> {'return_week': int|None, 'ros_multiplier': float}"""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(columns=["name", "return_week", "ros_multiplier", "comment"]).to_csv(path, index=False)
        return {}
    table = pd.read_csv(path)
    out = {}
    for _, row in table.iterrows():
        if pd.isna(row.get("name")):
            continue
        return_week = pd.to_numeric(row.get("return_week"), errors="coerce")
        mult = pd.to_numeric(row.get("ros_multiplier"), errors="coerce")
        out[str(row["name"]).strip().casefold()] = {
            "return_week": None if pd.isna(return_week) else int(return_week),
            "ros_multiplier": 1.0 if pd.isna(mult) else float(mult),
        }
    return out


def load_model_inputs(season, verbose=True):
    """Same data the weekly model's fast path uses: recent stats, D/ST history, saved models."""
    import nflreadpy as nfl
    import weekly_projection_model as wpm

    bundle = wpm.load_model_bundle()
    if bundle is None:
        raise RuntimeError("No saved models in model_cache/: run weekly_projection_model.py "
                           "(step 4 of run_all.py) first")
    all_seasons = list(dict.fromkeys(wpm.TRAIN_SEASONS + [wpm.VAL_SEASON, wpm.TEST_SEASON, season]))
    raw = wpm.load_player_stats_cached(all_seasons, season, refresh_history=False)
    raw = raw[raw["season"].isin([season - 1, season])].reset_index(drop=True)
    if os.path.exists(os.path.join(PROJECT_DIR, "league_config.json")):
        from custom_scoring import apply_custom_scoring
        raw = apply_custom_scoring(raw)
    else:
        wpm.SCORING = "fantasy_points_ppr"
        log("league_config.json not found; using nflverse PPR scoring", verbose)
    player_features = wpm.add_player_component_features(raw)
    dst_seasons = list(range(max(wpm.TRAIN_SEASONS[0], season - 2), season + 1))
    dst_weekly = wpm.load_dst_weekly_data(dst_seasons, raw, season, refresh_history=False)
    dst_features = wpm.add_dst_component_features(dst_weekly)
    schedule = nfl.load_schedules([season]).to_pandas()
    return {
        "player_features": player_features,
        "dst_features": dst_features,
        "player_models": dict(bundle["player_models"]),
        "dst_models": bundle["dst_models"],
        "schedule": schedule,
    }


def next_unplayed_week(schedule, season):
    games = schedule[(schedule["season"] == season) & (schedule["game_type"] == "REG")]
    unplayed = games[games["result"].isna()] if "result" in games else games
    return int(unplayed["week"].min()) if not unplayed.empty else int(games["week"].max())


# --------------------------------------------------------------------------
# Per-week roster with injury handling
# --------------------------------------------------------------------------
def roster_for_week(players, week, start_week, overrides):
    """Copy of the player table with injury fields set for `week`.

    Returns (roster, forced_zero_notes) where forced_zero_notes maps row
    index -> note for players who should score 0 that week regardless.
    """
    roster = players.copy()
    status = roster["injury_status"].fillna("").astype(str).str.upper()
    slot = roster["lineup_slot"].fillna("").astype(str).str.upper()
    on_ir = status.isin(IR_STATUSES) | (slot == "IR")
    notes = {}
    for idx in roster.index:
        override = overrides.get(str(roster.at[idx, "name"]).strip().casefold(), {})
        return_week = override.get("return_week")
        if return_week == 0:
            notes[idx] = "out for season (override)"
            continue
        if on_ir[idx]:
            back = return_week or start_week + IR_WEEKS_OUT
            if week < back:
                notes[idx] = f"IR, back wk {back}"
                continue
            roster.at[idx, "injury_status"] = "ACTIVE"     # back from IR this week
            roster.at[idx, "lineup_slot"] = "BE"
        elif return_week and week < return_week:
            notes[idx] = f"out until wk {return_week} (override)"
            continue
        elif week > start_week and status[idx] in SHORT_TERM_STATUSES | {"SUSPENSION", "SUSPENDED"}:
            roster.at[idx, "injury_status"] = "ACTIVE"     # short-term injuries only cost next week
    roster["expected_return_this_week"] = False
    return roster, notes


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
def build_ros(season, start_week, players, final_week, playoff_weeks=(), next_week=None,
              inputs=None, verbose=True, keep_channels=False):
    """Project every player in `players` for weeks start_week..final_week.

    players: league_players.csv rows (name, position, pro_team, lineup_slot,
             eligible_slots, injury_status, espn_id, fantasy_team_id, fantasy_team)
    next_week: optional {(name, position): points} for start_week (matchup + weather model)
    keep_channels: also keep the main model's points per scoring channel
             (column "channels", a dict), so another league's scoring can be applied later
    """
    import weekly_projection_model as wpm

    started = time.time()
    inputs = inputs or load_model_inputs(season, verbose)
    overrides = load_overrides()
    players = players[players["position"].astype(str).str.upper().isin(PROJECTED_POSITIONS)].copy()
    players = players.reset_index(drop=True)
    players["position"] = players["position"].astype(str).str.upper()
    weeks = list(range(start_week, final_week + 1))
    playoff_weeks = set(int(w) for w in playoff_weeks)
    next_week = next_week or {}

    rows = []
    for week in weeks:
        roster, forced = roster_for_week(players, week, start_week, overrides)
        projection = wpm.project_roster_components(
            inputs["player_features"], inputs["dst_features"], inputs["dst_models"], season, week,
            roster=roster, schedule=inputs["schedule"], model_cache=inputs["player_models"],
            allowance_cache={},
        )
        if len(projection) != len(roster):
            raise RuntimeError(f"week {week}: got {len(projection)} projections for {len(roster)} players")
        projection.index = roster.index
        for idx, player in roster.iterrows():
            proj = projection.loc[idx]
            points = pd.to_numeric(proj.get("pred_median"), errors="coerce")
            note = str(proj.get("projection_note", "") or "")
            note = "" if note == "nan" else note
            source = "main model"
            if idx in forced:
                points, note = 0.0, forced[idx]
            elif week == start_week and (player["name"], player["position"]) in next_week:
                override_points = next_week[(player["name"], player["position"])]
                if pd.notna(override_points):
                    points, source = float(override_points), "matchup + weather"
            if pd.isna(points):
                points = 0.0
                note = note or "no projection"
            if week > start_week and points > 0:
                points *= AVAILABILITY.get(player["position"], 1.0)
            mult = overrides.get(str(player["name"]).strip().casefold(), {}).get("ros_multiplier", 1.0)
            points *= mult
            extra = {}
            if keep_channels:
                channels = {}
                for column, value in proj.items():
                    name = str(column)
                    if name.startswith("pred_") and name.endswith("_points") or name.startswith("dst_") and name.endswith("_points"):
                        value = pd.to_numeric(value, errors="coerce")
                        if pd.notna(value) and abs(float(value)) >= 0.005:
                            channels[name.removeprefix("pred_")] = round(float(value), 3)
                extra["channels"] = channels
            rows.append({
                "espn_id": player.get("espn_id"),
                "name": player["name"],
                "position": player["position"],
                "fantasy_team_id": int(player.get("fantasy_team_id", 0) or 0),
                "fantasy_team": player.get("fantasy_team", ""),
                "nfl_team": proj.get("nfl_team", player.get("pro_team", "")),
                "eligible_slots": player.get("eligible_slots", ""),
                "injury_status": player.get("injury_status", ""),
                "week": week,
                "is_playoff": week in playoff_weeks,
                "opponent_team": proj.get("opponent_team", ""),
                "points": round(float(points), 2),
                "source": source,
                "note": note,
                **extra,
            })
        log(f"week {week}: projected {len(roster)} players", verbose)

    weekly = pd.DataFrame(rows)
    wide = ros_wide(weekly)
    log(f"ROS projections built in {time.time() - started:.0f}s", verbose)
    return weekly, wide


def ros_wide(weekly):
    """One row per player: points per week, ROS total, playoff points, position rank."""
    keys = ["espn_id", "name", "position", "fantasy_team_id", "fantasy_team", "nfl_team",
            "eligible_slots", "injury_status"]
    weekly = weekly.copy()
    weekly["espn_id"] = weekly["espn_id"].fillna(-1)
    pivot = weekly.pivot_table(index=keys, columns="week", values="points", aggfunc="first")
    pivot.columns = [f"wk{int(c)}" for c in pivot.columns]
    pivot = pivot.reset_index()
    week_cols = [c for c in pivot.columns if c.startswith("wk")]
    pivot["ros_points"] = pivot[week_cols].sum(axis=1).round(1)
    games = (pivot[week_cols] > 0).sum(axis=1)
    pivot["games_left"] = games
    pivot["ros_ppg"] = (pivot["ros_points"] / games.replace(0, np.nan)).round(2)
    playoff_cols = [f"wk{int(w)}" for w in sorted(weekly.loc[weekly["is_playoff"], "week"].unique())]
    pivot["playoff_points"] = pivot[playoff_cols].sum(axis=1).round(1) if playoff_cols else 0.0
    pivot["next_week"] = pivot[week_cols[0]] if week_cols else 0.0
    notes = (weekly[weekly["note"].astype(str).str.len() > 0]
             .sort_values("week").groupby("name")["note"].first())
    pivot["note"] = pivot["name"].map(notes).fillna("")
    pivot["pos_rank"] = pivot.groupby("position")["ros_points"].rank(ascending=False, method="min").astype(int)
    return pivot.sort_values("ros_points", ascending=False).reset_index(drop=True)


def save_ros(weekly, wide):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    weekly.to_csv(WEEKLY_PATH, index=False)
    wide.to_csv(PLAYERS_PATH, index=False)


def load_ros():
    if not os.path.exists(WEEKLY_PATH):
        raise FileNotFoundError("No ROS projections yet: run `python -m trade.ros` "
                                "(or step 12 of run_all.py) first")
    return pd.read_csv(WEEKLY_PATH)


def main():
    parser = argparse.ArgumentParser(description="Rest-of-season projections for your league")
    parser.add_argument("--start-week", type=int, default=None)
    parser.add_argument("--refresh-league", action="store_true", help="re-pull rosters from ESPN first")
    args = parser.parse_args()
    os.chdir(PROJECT_DIR)
    import env_config  # noqa: F401  (loads .env)
    from trade import league_data

    if args.refresh_league or not os.path.exists(league_data.SNAPSHOT_PATH):
        print("Pulling league rosters from ESPN ...")
        snapshot, players = league_data.fetch_snapshot()
        league_data.save_snapshot(snapshot, players)
    snapshot, players = league_data.load_snapshot()
    season = int(snapshot["season"])
    inputs = load_model_inputs(season)
    start = args.start_week or next_unplayed_week(inputs["schedule"], season)
    weekly, wide = build_ros(season, start, players, int(snapshot["final_week"]),
                             snapshot.get("playoff_weeks", []), inputs=inputs)
    save_ros(weekly, wide)
    cols = ["name", "position", "fantasy_team", "ros_points", "ros_ppg", "games_left", "playoff_points", "note"]
    print(wide[cols].head(40).to_string(index=False))
    print(f"\nSaved {WEEKLY_PATH} and {PLAYERS_PATH}")


if __name__ == "__main__":
    main()
