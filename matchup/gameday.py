"""
Game-day player statuses from ESPN
==================================

Teams announce inactives about 90 minutes before kickoff, and ESPN marks
those players OUT within minutes. The NFL injury report (Friday) can't know
this, so a Questionable player who sits, or a surprise inactive, is only
caught by a run after inactives are out. Run `python gameday.py` on Sunday
morning (about 11:45 ET for the early games) to use these statuses.

This reads ESPN's public *status* field only (ACTIVE / QUESTIONABLE / OUT ...),
never ESPN's projections.
"""

import json

import pandas as pd
import requests

POOL_URL = ("https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
            "/segments/0/leaguedefaults/3")


def fetch_espn_statuses(season, limit=1500):
    """{espn_id: injuryStatus} for the most-owned players (offense, K)."""
    flt = {"players": {"limit": limit, "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
                       "filterSlotIds": {"value": [0, 2, 4, 6, 17]}}}
    response = requests.get(POOL_URL.format(season=season), params={"view": "kona_player_info"},
                            headers={"X-Fantasy-Filter": json.dumps(flt)}, timeout=60)
    response.raise_for_status()
    out = {}
    for entry in response.json().get("players", []):
        player = entry.get("player", {})
        out[str(player.get("id"))] = (player.get("injuryStatus") or "ACTIVE").upper()
    return out


def gameday_statuses(season, rosters, say=print):
    """{gsis_id: ESPN status}, matched through nflverse roster espn_id. Empty dict on failure."""
    try:
        espn = fetch_espn_statuses(season)
    except Exception as exc:      # noqa: BLE001  (network problems: fall back to the injury report)
        say(f"    ! game-day statuses unavailable ({exc}); using the injury report")
        return {}
    ros = rosters[rosters["season"] == season].dropna(subset=["espn_id"])
    ros = ros.sort_values("week").drop_duplicates("gsis_id", keep="last")
    ids = dict(zip(ros["espn_id"].astype(str).str.replace(r"\.0$", "", regex=True), ros["gsis_id"]))
    statuses = {ids[e]: s for e, s in espn.items() if e in ids}
    n_out = sum(s in ("OUT", "DOUBTFUL", "INJURY_RESERVE", "SUSPENSION") for s in statuses.values())
    say(f"    game-day statuses: {len(statuses)} players from ESPN, {n_out} out")
    return statuses
