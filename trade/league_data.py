"""
Pull every team's roster, the free-agent pool and the league's schedule
settings from ESPN, and save them as a snapshot the ROS projections and the
trade simulator read.

    python -m trade.league_data

Writes (git-ignored, in trade/output/):
  league_snapshot.json   teams, records, lineup slots, roster size, which
                         weeks are regular season / playoffs, your team id
  league_players.csv     every rostered player + the top free agents

Uses the same .env login as the rest of the project (env_config.py).
"""

import json
import os
import sys
from datetime import datetime

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "trade", "output")
SNAPSHOT_PATH = os.path.join(OUTPUT_DIR, "league_snapshot.json")
PLAYERS_PATH = os.path.join(OUTPUT_DIR, "league_players.csv")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

FREE_AGENTS_PER_POSITION = 40
POSITIONS = ("QB", "RB", "WR", "TE", "K", "D/ST")


def player_row(player, team_id, team_name):
    return {
        "fantasy_team_id": team_id,
        "fantasy_team": team_name,
        "espn_id": getattr(player, "playerId", None),
        "name": player.name,
        "position": player.position,
        "pro_team": player.proTeam,
        "lineup_slot": getattr(player, "lineupSlot", "") or ("FA" if team_id == 0 else "BE"),
        "eligible_slots": "|".join(getattr(player, "eligibleSlots", []) or []),
        "injury_status": getattr(player, "injuryStatus", "") or "",
        "percent_owned": getattr(player, "percent_owned", None),
    }


def schedule_weeks(league):
    """Scoring periods (NFL weeks) for the regular season and the playoffs."""
    settings = league.settings
    periods = {int(k): [int(w) for w in v] for k, v in (settings.matchup_periods or {}).items()}
    regular = sorted(w for k, weeks in periods.items() if k <= settings.reg_season_count for w in weeks)
    playoffs = sorted(w for k, weeks in periods.items() if k > settings.reg_season_count for w in weeks)
    final = int(getattr(league, "finalScoringPeriod", 0) or (max(regular + playoffs) if periods else 17))
    if not regular:
        regular = list(range(1, settings.reg_season_count + 1))
    return regular, [w for w in playoffs if w <= final], final


def fetch_snapshot(league=None, my_team_id=None, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    if league is None:
        import espn_league_config as elc
        league = elc.fetch_league()
    if my_team_id is None:
        try:
            import espn_league_config as elc
            my_team_id = elc.find_my_team(league).team_id
        except Exception:
            my_team_id = None

    rows, teams = [], []
    for team in league.teams:
        name = team.team_name.strip()
        teams.append({
            "team_id": team.team_id, "name": name, "abbrev": getattr(team, "team_abbrev", ""),
            "wins": getattr(team, "wins", 0), "losses": getattr(team, "losses", 0),
            "ties": getattr(team, "ties", 0), "points_for": round(float(getattr(team, "points_for", 0) or 0), 1),
            "standing": getattr(team, "standing", None),
        })
        rows += [player_row(p, team.team_id, name) for p in team.roster]

    rostered = {r["espn_id"] for r in rows}
    for position in POSITIONS:
        try:
            for player in league.free_agents(size=FREE_AGENTS_PER_POSITION, position=position):
                if player.playerId not in rostered:
                    rows.append(player_row(player, 0, "Free agent"))
                    rostered.add(player.playerId)
        except Exception as exc:
            say(f"    could not fetch {position} free agents: {exc}")

    slot_counts = {k: int(v) for k, v in league.settings.position_slot_counts.items() if int(v or 0) > 0}
    regular, playoffs, final = schedule_weeks(league)
    snapshot = {
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "season": league.year,
        "current_week": getattr(league, "current_week", None),
        "nfl_week": getattr(league, "nfl_week", None),
        "final_week": final,
        "regular_season_weeks": regular,
        "playoff_weeks": playoffs,
        "playoff_team_count": league.settings.playoff_team_count,
        "trade_deadline": getattr(league.settings, "trade_deadline", 0),
        "slot_counts": slot_counts,
        "roster_size": sum(v for k, v in slot_counts.items() if k != "IR"),
        "ir_slots": slot_counts.get("IR", 0),
        "my_team_id": my_team_id,
        "teams": teams,
    }
    players = pd.DataFrame(rows)
    return snapshot, players


def save_snapshot(snapshot, players):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(SNAPSHOT_PATH, "w") as fh:
        json.dump(snapshot, fh, indent=2, default=str)
    players.to_csv(PLAYERS_PATH, index=False)


def load_snapshot():
    if not os.path.exists(SNAPSHOT_PATH) or not os.path.exists(PLAYERS_PATH):
        raise FileNotFoundError("No league snapshot yet: run `python -m trade.league_data` "
                                "(or step 12 of run_all.py) first")
    with open(SNAPSHOT_PATH) as fh:
        snapshot = json.load(fh)
    return snapshot, pd.read_csv(PLAYERS_PATH)


if __name__ == "__main__":
    snap, players = fetch_snapshot()
    save_snapshot(snap, players)
    rostered = players[players["fantasy_team_id"] != 0]
    print(f"{len(snap['teams'])} teams, {len(rostered)} rostered players, "
          f"{len(players) - len(rostered)} free agents")
    print(f"Lineup slots: {snap['slot_counts']}")
    print(f"Regular season weeks {snap['regular_season_weeks'][0]}-{snap['regular_season_weeks'][-1]}, "
          f"playoffs {snap['playoff_weeks']}, final week {snap['final_week']}")
    print(f"Saved {SNAPSHOT_PATH} and {PLAYERS_PATH}")
