"""
ESPN League Config Template
============================

Pulls YOUR specific league's scoring rules and current roster from ESPN,
using the well-established `espn_api` community package (not a hand-rolled
API client) so the scoring/roster parsing is well-tested and maintained.

Setup
-----
1. pip install espn_api
2. Copy .env.example to .env and paste your league URL into ESPN_LEAGUE_URL
   (or set ESPN_LEAGUE_ID / ESPN_SEASON / ESPN_TEAM_ID). See env_config.py.
3. Private leagues also need your login cookies in .env (or as environment
   variables). They act like a login session token - treat them like a password:
   - Log into fantasy.espn.com in your browser
   - Open DevTools (F12) -> Application tab -> Cookies -> fantasy.espn.com
   - Copy the values of "espn_s2" and "SWID" (SWID includes the curly braces)

     ESPN_S2=your_espn_s2_value
     ESPN_SWID={your-swid-value}

4. Check what was picked up: python env_config.py
5. Run: python espn_league_config.py

Output
------
- league_scoring_settings.csv - every scoring rule in your league, printed
  so you can sanity-check it against your league's actual settings page
- my_roster.csv - your current roster with position, pro team, and injury
  status
- league_config.json - a machine-readable file that custom_scoring.py reads
  to compute fantasy points that match your league exactly
"""

import json
import os

import pandas as pd

# --------------------------------------------------------------------------
# CONFIG - comes from .env / environment variables (see env_config.py),
# never hardcoded here
# --------------------------------------------------------------------------
from env_config import ESPN_S2, ESPN_SWID, LEAGUE_ID, SEASON_ID, TEAM_ID




# --------------------------------------------------------------------------
# FETCH LEAGUE
# --------------------------------------------------------------------------
def fetch_league():
    from espn_api.football import League

    if not LEAGUE_ID:
        raise RuntimeError(
            "No league set. Copy .env.example to .env and paste your league URL "
            "into ESPN_LEAGUE_URL (or set ESPN_LEAGUE_ID)."
        )
    if bool(ESPN_S2) != bool(ESPN_SWID):
        raise RuntimeError(
            "Set both ESPN_S2 and ESPN_SWID, or set neither to try public-league access."
        )

    kwargs = {"league_id": LEAGUE_ID, "year": SEASON_ID}
    if ESPN_S2 and ESPN_SWID:
        kwargs.update({"espn_s2": ESPN_S2, "swid": ESPN_SWID})

    try:
        return League(**kwargs)
    except Exception as exc:
        if ESPN_S2:
            raise RuntimeError(
                "ESPN rejected the configured credentials. Check that ESPN_S2 and "
                "ESPN_SWID are current and belong to the logged-in ESPN account."
            ) from exc
        raise RuntimeError(
            "This league requires ESPN login cookies. Set ESPN_S2 and ESPN_SWID "
            "from your browser, then rerun espn_league_config.py."
        ) from exc


# --------------------------------------------------------------------------
# SCORING SETTINGS
# --------------------------------------------------------------------------
def dump_scoring_settings(league):
    """
    Pull the league's scoring rules and save them for inspection. The
    espn_api package exposes this as league.settings.scoring_format, a
    list of {"points": float, "position": {"abbrev": str, ...}} entries.
    """
    rows = []
    for item in league.settings.scoring_format:
        rows.append({
            "stat": item.get("abbr") or item.get("label") or str(item.get("id")),
            "points": item.get("points"),
        })

    df = pd.DataFrame(rows)
    df.to_csv("league_scoring_settings.csv", index=False)
    print(f"Saved {len(df)} scoring rules to league_scoring_settings.csv")
    print(df.to_string(index=False))
    return df


# --------------------------------------------------------------------------
# ROSTER
# --------------------------------------------------------------------------
def _owner_ids(team):
    """ESPN owner IDs for a team (they match the SWID cookie of each owner)."""
    owners = getattr(team, "owners", None) or []
    ids = [o.get("id") if isinstance(o, dict) else o for o in owners]
    return {str(i).strip("{}").lower() for i in ids if i}


def find_my_team(league, team_id=None):
    """Your team: by ESPN_TEAM_ID if set, otherwise the team owned by your ESPN login."""
    team_id = TEAM_ID if team_id is None else team_id
    if team_id is not None:
        team = next((t for t in league.teams if t.team_id == team_id), None)
        if team is None:
            raise RuntimeError(f"Team {team_id} is not in this league; check ESPN_TEAM_ID / teamId.")
        return team
    if ESPN_SWID:
        swid = ESPN_SWID.strip().strip("{}").lower()
        team = next((t for t in league.teams if swid in _owner_ids(t)), None)
        if team is not None:
            return team
    raise RuntimeError(
        "Couldn't tell which team is yours. Set ESPN_TEAM_ID (the teamId in your "
        "team page's URL) in .env."
    )


def dump_my_roster(league, team_id=None):
    team = find_my_team(league, team_id)

    try:
        previous_roster = pd.read_csv("my_roster.csv")
        if "expected_return_this_week" in previous_roster.columns:
            expected_return = dict(zip(
                previous_roster["name"].astype(str).str.casefold(),
                previous_roster["expected_return_this_week"].astype(str).str.casefold().isin(
                    {"true", "1", "yes", "y"}
                ),
            ))
        else:
            expected_return = {}
    except FileNotFoundError:
        expected_return = {}

    rows = []
    for player in team.roster:
        rows.append({
            "name": player.name,
            "position": player.position,
            "pro_team": player.proTeam,
            "lineup_slot": player.lineupSlot,
            "eligible_slots": "|".join(getattr(player, "eligibleSlots", []) or []),
            "injury_status": getattr(player, "injuryStatus", None),
            "expected_return_this_week": expected_return.get(player.name.casefold(), False),
        })

    df = pd.DataFrame(rows)
    df.to_csv("my_roster.csv", index=False)
    print(f"\nSaved {len(df)} players to my_roster.csv ({team.team_name})")
    print(df.to_string(index=False))
    return df


# --------------------------------------------------------------------------
# WRITE A CONFIG FILE THE MODEL SCRIPTS CAN READ
# --------------------------------------------------------------------------
def write_league_config(scoring_df, roster_df, team_id=None):
    config = {
        "league_id": LEAGUE_ID,
        "season_id": SEASON_ID,
        "team_id": team_id if team_id is not None else TEAM_ID,
        "scoring_rules": scoring_df.to_dict(orient="records"),
        "my_roster": roster_df["name"].tolist(),
    }
    with open("league_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("\nSaved league_config.json")


def main():
    print(f"Connecting to league {LEAGUE_ID}, season {SEASON_ID}...")
    league = fetch_league()

    scoring_df = dump_scoring_settings(league)
    team = find_my_team(league)
    roster_df = dump_my_roster(league, team.team_id)
    write_league_config(scoring_df, roster_df, team.team_id)

    print(
        "\nNext: open league_scoring_settings.csv and match each row to a "
        "stat in custom_scoring.py's SCORING_RULES dict, then run "
        "custom_scoring.py to verify it reproduces real scores from a past "
        "week before trusting it in the projection model."
    )


if __name__ == "__main__":
    main()
