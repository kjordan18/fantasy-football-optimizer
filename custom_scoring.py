"""
Custom Scoring Calculator
===========================

Computes fantasy points from nfl_data_py's raw weekly stat columns using
YOUR league's scoring rules, instead of relying on the generic
"fantasy_points_ppr" column (which assumes standard PPR settings that may
not match your league exactly).

How to fill this in
--------------------
1. Run espn_league_config.py first - it saves league_scoring_settings.csv
   with every scoring rule in your league.
2. Open that CSV and match each row to a key in SCORING_RULES below. Most
   leagues only customize a handful of these (reception points, TD points,
   yardage bonuses) - everything else usually matches the defaults here.
3. Run this file directly to sanity-check your rules against a real
   player's real week (see `verify_against_known_score` at the bottom).
4. Once verified, import `compute_points` into weekly_projection_model.py
   and set SCORING = "league_points" (see the note at the bottom of this
   file for the two-line change needed there).
"""

import argparse
import json

import pandas as pd

# --------------------------------------------------------------------------
# EDIT THESE to match league_scoring_settings.csv exactly
# --------------------------------------------------------------------------
SCORING_RULES = {
    # Passing: ESPN stat PY = 0.04 points per yard (1 point per 25 yards)
    "passing_yards_per_point": 25,
    "passing_td": 4,
    "interceptions": -2,
    # Rushing: ESPN stat RY = 0.1 points per yard (1 point per 10 yards)
    "rushing_yards_per_point": 10,
    "rushing_td": 6,
    # Receiving: half-PPR from ESPN stat REC
    "reception": 0.5,
    "receiving_yards_per_point": 10,
    "receiving_td": 6,
    # Misc
    "fumbles_lost": -2,
    "two_pt_conversion": 2,
}


def load_league_scoring_rules(config_path="league_config.json"):
    """Update core offensive rules from ESPN league config when it is present."""
    try:
        with open(config_path) as config_file:
            league_config = json.load(config_file)
    except FileNotFoundError:
        return dict(SCORING_RULES)

    rules = dict(SCORING_RULES)
    values = {
        item["stat"]: item["points"]
        for item in league_config.get("scoring_rules", [])
    }
    rules.update(values)

    if "PY" in values and values["PY"]:
        rules["passing_yards_per_point"] = 1 / values["PY"]
    if "RY" in values and values["RY"]:
        rules["rushing_yards_per_point"] = 1 / values["RY"]
    if "REY" in values and values["REY"]:
        rules["receiving_yards_per_point"] = 1 / values["REY"]
    if "REC" in values:
        rules["reception"] = values["REC"]
    if "PTD" in values:
        rules["passing_td"] = values["PTD"]
    if "RTD" in values:
        rules["rushing_td"] = values["RTD"]
    if "RETD" in values:
        rules["receiving_td"] = values["RETD"]
    if "INTT" in values:
        rules["interceptions"] = values["INTT"]
    if "FUML" in values:
        rules["fumbles_lost"] = values["FUML"]

    two_point_rules = [values[name] for name in ("2PC", "2PR", "2PRE") if name in values]
    if two_point_rules:
        rules["two_pt_conversion"] = two_point_rules[0]

    return rules


SCORING_RULES = load_league_scoring_rules()


def score_components(row, rules=SCORING_RULES):
    """Return this player's league fantasy points split by scoring channel."""
    interceptions = row.get("interceptions", row.get("passing_interceptions", 0))
    fumbles_lost = (
        row.get("rushing_fumbles_lost", 0)
        + row.get("receiving_fumbles_lost", 0)
        + row.get("sack_fumbles_lost", 0)
    )
    two_point_conversions = sum(
        row.get(column, 0)
        for column in (
            "passing_2pt_conversions",
            "rushing_2pt_conversions",
            "receiving_2pt_conversions",
        )
    )

    return {
        "passing_yards_points": row.get("passing_yards", 0) / rules["passing_yards_per_point"],
        "passing_td_points": row.get("passing_tds", 0) * rules["passing_td"],
        "interception_points": interceptions * rules["interceptions"],
        "rushing_yards_points": row.get("rushing_yards", 0) / rules["rushing_yards_per_point"],
        "rushing_td_points": row.get("rushing_tds", 0) * rules["rushing_td"],
        "reception_points": row.get("receptions", 0) * rules["reception"],
        "receiving_yards_points": row.get("receiving_yards", 0) / rules["receiving_yards_per_point"],
        "receiving_td_points": row.get("receiving_tds", 0) * rules["receiving_td"],
        "yardage_bonus_points": (
            int(row.get("rushing_yards", 0) >= 200) * rules.get("RY200", 0)
            + int(row.get("receiving_yards", 0) >= 200) * rules.get("REY200", 0)
        ),
        "fumble_points": fumbles_lost * rules["fumbles_lost"],
        "two_point_points": two_point_conversions * rules["two_pt_conversion"],
        "field_goal_points": (
            row.get("fg_made_0_19", 0)
            + row.get("fg_made_20_29", 0)
            + row.get("fg_made_30_39", 0)
        ) * rules.get("FG0", 3)
        + row.get("fg_made_40_49", 0) * rules.get("FG40", 4)
        + row.get("fg_made_50_59", 0) * rules.get("FG50", 5)
        + row.get("fg_made_60_", 0) * rules.get("FG60", 5),
        "missed_field_goal_points": row.get("fg_missed", 0) * rules.get("FGM", -1),
        "extra_point_points": row.get("pat_made", 0) * rules.get("PAT", 1),
    }


def score_components_frame(df, rules=SCORING_RULES):
    """Vectorized score_components for a whole DataFrame (much faster than apply)."""
    def col(name, fallback=None):
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(0.0)
        if fallback is not None and fallback in df.columns:
            return pd.to_numeric(df[fallback], errors="coerce").fillna(0.0)
        return pd.Series(0.0, index=df.index)

    interceptions = col("interceptions", "passing_interceptions")
    fumbles_lost = col("rushing_fumbles_lost") + col("receiving_fumbles_lost") + col("sack_fumbles_lost")
    two_point = col("passing_2pt_conversions") + col("rushing_2pt_conversions") + col("receiving_2pt_conversions")
    rushing_yards = col("rushing_yards")
    receiving_yards = col("receiving_yards")

    return pd.DataFrame({
        "passing_yards_points": col("passing_yards") / rules["passing_yards_per_point"],
        "passing_td_points": col("passing_tds") * rules["passing_td"],
        "interception_points": interceptions * rules["interceptions"],
        "rushing_yards_points": rushing_yards / rules["rushing_yards_per_point"],
        "rushing_td_points": col("rushing_tds") * rules["rushing_td"],
        "reception_points": col("receptions") * rules["reception"],
        "receiving_yards_points": receiving_yards / rules["receiving_yards_per_point"],
        "receiving_td_points": col("receiving_tds") * rules["receiving_td"],
        "yardage_bonus_points": (
            (rushing_yards >= 200).astype(float) * rules.get("RY200", 0)
            + (receiving_yards >= 200).astype(float) * rules.get("REY200", 0)
        ),
        "fumble_points": fumbles_lost * rules["fumbles_lost"],
        "two_point_points": two_point * rules["two_pt_conversion"],
        "field_goal_points": (
            (col("fg_made_0_19") + col("fg_made_20_29") + col("fg_made_30_39")) * rules.get("FG0", 3)
            + col("fg_made_40_49") * rules.get("FG40", 4)
            + col("fg_made_50_59") * rules.get("FG50", 5)
            + col("fg_made_60_") * rules.get("FG60", 5)
        ),
        "missed_field_goal_points": col("fg_missed") * rules.get("FGM", -1),
        "extra_point_points": col("pat_made") * rules.get("PAT", 1),
    }, index=df.index)


def compute_points(row, rules=SCORING_RULES):
    """Compute league fantasy points by summing predicted scoring channels."""
    return round(sum(score_components(row, rules).values()), 2)


def apply_custom_scoring(df, rules=SCORING_RULES):
    """Add a 'league_points' column to a weekly stats DataFrame."""
    df = df.copy()
    df["league_points"] = score_components_frame(df, rules).sum(axis=1).round(2)
    return df


def points_allowed_score(points_allowed, rules):
    """Map points allowed to ESPN's PA tiers.

    ESPN tiers: PA0=0, PA1=1-6, PA7=7-13, PA14=14-17, PA18=18-21,
    PA22=22-27, PA28=28-34, PA35=35-45, PA46=46+. A tier your league
    doesn't list (e.g. PA18/PA22 here) is worth 0.
    """
    if points_allowed == 0:
        stat = "PA0"
    elif points_allowed <= 6:
        stat = "PA1"
    elif points_allowed <= 13:
        stat = "PA7"
    elif points_allowed <= 17:
        stat = "PA14"
    elif points_allowed <= 21:
        stat = "PA18"
    elif points_allowed <= 27:
        stat = "PA22"
    elif points_allowed <= 34:
        stat = "PA28"
    elif points_allowed <= 45:
        stat = "PA35"
    else:
        stat = "PA46"
    return rules.get(stat, 0)


def compute_dst_points(pbp, team, season, week, rules=SCORING_RULES):
    """Calculate D/ST fantasy points for one team-week from nflverse PBP."""
    team_aliases = {
        "PIT": "PIT", "Pittsburgh": "PIT", "Pittsburgh Steelers": "PIT",
        "Steelers": "PIT", "Steelers D/ST": "PIT",
    }
    team_abbr = team_aliases.get(team, team).upper()

    games = pbp[
        (pbp["season"] == season)
        & (pbp["week"] == week)
        & (pbp["season_type"] == "REG")
    ]

    if games.empty:
        return None, "No regular-season nflverse play-by-play is available for that week"

    sacks = pd.to_numeric(games["sack"], errors="coerce").fillna(0)
    interceptions = pd.to_numeric(games["interception"], errors="coerce").fillna(0)
    safeties = pd.to_numeric(games["safety"], errors="coerce").fillna(0)

    credited_sacks = (
        games["sack_player_name"].notna()
        | games["half_sack_1_player_name"].notna()
        | games["half_sack_2_player_name"].notna()
    )
    sk_count = int(((games["defteam"] == team_abbr) & (sacks == 1) & credited_sacks).sum())
    int_count = int(((games["defteam"] == team_abbr) & (interceptions == 1)).sum())
    safety_count = int(((games["defteam"] == team_abbr) & (safeties == 1)).sum())

    # Only count recoveries of the OPPONENT's fumbles (not the offense
    # falling on its own fumble).
    fumbled_team = games["fumbled_1_team"] if "fumbled_1_team" in games.columns else games["posteam"]
    fr_mask = (
        (
            (games.get("fumble_recovery_1_team") == team_abbr)
            | (games.get("fumble_recovery_2_team") == team_abbr)
        )
        & fumbled_team.notna()
        & (fumbled_team != team_abbr)
    )
    fr_count = int(fr_mask.fillna(False).sum())

    td_mask = (
        (games.get("touchdown") == 1)
        & (games.get("td_team") == team_abbr)
        & (
            (games.get("defteam") == team_abbr)
            | (games.get("return_touchdown") == 1)
        )
    )
    td_count = int(td_mask.fillna(False).sum())

    blocked_mask = games.get("blocked_player_name").notna()
    block_count = int((blocked_mask & (games["defteam"] == team_abbr)).sum())

    team_games = games[
        (games["home_team"] == team_abbr) | (games["away_team"] == team_abbr)
    ]

    if team_games.empty:
        return None, f"No team match for {team_abbr} in {season} week {week}"

    opponent_team = None
    if team_games.iloc[0]["home_team"] == team_abbr:
        opponent_team = team_games.iloc[0]["away_team"]
    elif team_games.iloc[0]["away_team"] == team_abbr:
        opponent_team = team_games.iloc[0]["home_team"]

    yards_allowed = 0
    if opponent_team:
        opponent_plays = games[games["posteam"] == opponent_team]
        yards_allowed = int(pd.to_numeric(opponent_plays["yards_gained"], errors="coerce").fillna(0).sum())

    allowed_points = None
    if "game_id" in team_games.columns:
        final_rows = team_games.sort_values("game_id").drop_duplicates("game_id", keep="last")
        allowed_points = []
        for _, game in final_rows.iterrows():
            if game["home_team"] == team_abbr:
                allowed_points.append(pd.to_numeric(game["away_score"], errors="coerce"))
            else:
                allowed_points.append(pd.to_numeric(game["home_score"], errors="coerce"))
        allowed_points = sum(v for v in allowed_points if pd.notna(v))
    else:
        allowed_points = 0

    if allowed_points is None:
        return None, "Could not determine points allowed"

    if yards_allowed < 100:
        yards_stat = "YA100"
    elif yards_allowed < 200:
        yards_stat = "YA199"
    elif yards_allowed < 300:
        yards_stat = "YA299"
    elif yards_allowed < 350:
        yards_stat = "YA349"
    elif yards_allowed < 400:
        yards_stat = "YA399"
    elif yards_allowed < 450:
        yards_stat = "YA449"
    elif yards_allowed < 500:
        yards_stat = "YA499"
    elif yards_allowed < 550:
        yards_stat = "YA549"
    else:
        yards_stat = "YA550"

    yards_allowed_points = rules.get(yards_stat, 0) if yards_stat else 0

    dst_components = {
        "dst_sack_points": sk_count * rules.get("SK", 1),
        "dst_interception_points": int_count * rules.get("INT", 2),
        "dst_fumble_recovery_points": fr_count * rules.get("FR", 2),
        "dst_touchdown_points": td_count * rules.get("INTTD", 6),
        "dst_safety_points": safety_count * rules.get("SF", 2),
        "dst_blocked_kick_points": block_count * rules.get("BLKK", 2),
        "dst_yards_allowed_points": yards_allowed_points,
        "dst_points_allowed_points": points_allowed_score(
            int(allowed_points),
            {stat: rules[stat] for stat in rules if stat.startswith("PA")},
        ),
    }
    points = sum(dst_components.values())

    breakdown = {
        "sacks": sk_count,
        "interceptions": int_count,
        "fumble_recoveries": fr_count,
        "defensive_special_team_touchdowns": td_count,
        "safeties": safety_count,
        "blocked_kicks": block_count,
        "points_allowed": int(allowed_points),
        "yards_allowed": yards_allowed,
        "scoring_components": dst_components,
    }
    return round(points, 2), breakdown


def verify_against_known_score(df, player_name, season, week, expected_points):
    """
    Sanity check: pull one real player-week you already know the actual
    league score for (check your ESPN box score) and confirm this function
    reproduces it. Small rounding differences (<0.5 pts) are normal;
    anything larger usually means a rule in SCORING_RULES needs adjusting.
    """
    season_df = df[df["season"] == season]
    available_weeks = sorted(season_df["week"].unique().tolist())

    name_query = player_name.casefold().strip()
    name_matches = season_df[
        season_df["player_name"].astype(str).str.casefold().str.contains(name_query, regex=False)
    ]
    row = name_matches[name_matches["week"] == week]

    if not row.empty:
        skill_positions = {"QB", "RB", "WR", "TE", "K", "D/ST"}
        skill_rows = row[row["position"].isin(skill_positions)]
        if not skill_rows.empty:
            row = skill_rows

    if row.empty:
        if season_df.empty:
            print(f"No nflverse player data is available for {season}.")
        elif week not in available_weeks:
            print(
                f"No nflverse player data is available for {season} week {week}. "
                f"Available weeks: {available_weeks}"
            )
        else:
            candidates = sorted(season_df["player_name"].dropna().astype(str).unique())
            possible = [name for name in candidates if any(part in name.casefold() for part in name_query.split())]
            print(f"No player match for {player_name}, {season} week {week}.")
            if possible:
                print("Closest nflverse names:")
                for name in possible[:10]:
                    print(f"  - {name}")
            else:
                print("Try an nflverse name format, such as 'J.Love' or a full last name.")
        return

    computed = compute_points(row.iloc[0])
    diff = round(computed - expected_points, 2)
    print(f"{player_name} ({season} wk{week}): computed={computed}, expected={expected_points}, diff={diff}")
    if abs(diff) > 0.5:
        print("  -> Check SCORING_RULES against league_scoring_settings.csv")
    else:
        print("  -> Looks good")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute and verify league fantasy points")
    parser.add_argument("--player", help="Player name as shown in nflverse")
    parser.add_argument("--season", type=int, help="Season year")
    parser.add_argument("--week", type=int, help="Regular-season week")
    parser.add_argument("--espn-score", type=float, help="Actual fantasy score from ESPN")
    parser.add_argument("--defense-team", help="Defense/team name or abbreviation, such as PIT or 'Pittsburgh Steelers'")
    args = parser.parse_args()

    if args.defense_team:
        if not args.season or not args.week or args.espn_score is None:
            parser.error("--season, --week, and --espn-score are required with --defense-team")

        import nflreadpy as nfl

        try:
            pbp = nfl.load_pbp([args.season]).to_pandas()
        except Exception as exc:
            print(f"Could not load nflverse play-by-play for {args.season}: {exc}")
            raise SystemExit(1)

        dst_rules = {item["stat"]: item["points"] for item in json.load(open("league_config.json")).get("scoring_rules", [])}
        computed, result = compute_dst_points(pbp, args.defense_team, args.season, args.week, dst_rules)
        if computed is None:
            print(result)
        else:
            diff = round(computed - args.espn_score, 2)
            print(f"{args.defense_team} ({args.season} wk{args.week}): computed={computed}, expected={args.espn_score}, diff={diff}")
            print(f"Breakdown: {result}")
            print("  -> Looks good" if abs(diff) <= 0.5 else "  -> Check D/ST rule mappings, blocked kicks, or the points-allowed tier")
    elif args.player:
        if not args.season or not args.week or args.espn_score is None:
            parser.error("--season, --week, and --espn-score are required with --player")

        import nflreadpy as nfl

        try:
            weekly = nfl.load_player_stats([args.season]).to_pandas()
        except Exception as exc:
            print(f"Could not load nflverse data for {args.season}: {exc}")
            raise SystemExit(1)

        if "season_type" in weekly.columns:
            weekly = weekly[weekly["season_type"] == "REG"]
        verify_against_known_score(
            weekly,
            args.player,
            args.season,
            args.week,
            args.espn_score,
        )
    else:
        example = pd.DataFrame([{
            "player_name": "Example Player",
            "season": 2025,
            "week": 1,
            "passing_yards": 0, "passing_tds": 0, "interceptions": 0,
            "rushing_yards": 80, "rushing_tds": 1,
            "receptions": 3, "receiving_yards": 25, "receiving_tds": 0,
            "rushing_fumbles_lost": 0, "receiving_fumbles_lost": 0,
            "passing_2pt_conversions": 0, "rushing_2pt_conversions": 0, "receiving_2pt_conversions": 0,
        }])
        scored = apply_custom_scoring(example)
        print(scored[["player_name", "league_points"]])

# --------------------------------------------------------------------------
# To use this in weekly_projection_model.py:
#
#   from custom_scoring import apply_custom_scoring
#   ...
#   raw = load_weekly_data(all_seasons)
#   raw = apply_custom_scoring(raw)         # <- add this line
#   SCORING = "league_points"               # <- change this line at the top
# --------------------------------------------------------------------------
