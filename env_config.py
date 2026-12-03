"""
League settings and ESPN login, read from the environment
==========================================================

Nothing league-specific or secret lives in the code. Everything comes from
environment variables, which can also be put in a `.env` file in the project
folder (copy `.env.example` to `.env` and fill it in; `.env` is git-ignored).

The easiest setup is to paste your league URL from the browser:

    ESPN_LEAGUE_URL=https://fantasy.espn.com/football/team?leagueId=123456&seasonId=2026&teamId=4

or set the pieces one by one (these win over the URL):

    ESPN_LEAGUE_ID=123456
    ESPN_SEASON=2026        # optional, defaults to the current NFL season
    ESPN_TEAM_ID=4          # optional, found from your ESPN login if left out

Private leagues also need the two login cookies:

    ESPN_S2=...
    ESPN_SWID={...}

Variables already set in your shell win over the `.env` file.
"""

import os
from datetime import date
from urllib.parse import parse_qs, urlparse

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(PROJECT_DIR, ".env")


def load_dotenv(path=ENV_PATH):
    """Read KEY=value lines from a .env file into os.environ (no extra package needed)."""
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8-sig") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and value:
                os.environ.setdefault(key, value)   # shell variables win
    return True


def parse_league_url(url):
    """
    Pull leagueId / seasonId / teamId out of any ESPN fantasy football URL, e.g.
    https://fantasy.espn.com/football/team?leagueId=123456&seasonId=2026&teamId=4
    """
    query = parse_qs(urlparse((url or "").strip()).query)
    params = {key.lower(): values[0] for key, values in query.items() if values}
    result = {}
    for param, name in (("leagueid", "league_id"), ("seasonid", "season_id"), ("teamid", "team_id")):
        value = params.get(param, "").strip()
        if value.isdigit():
            result[name] = int(value)
    return result


def default_season(today=None):
    """NFL seasons run Sept-Feb, so January and February still belong to last year's season."""
    today = today or date.today()
    return today.year if today.month >= 3 else today.year - 1


def _int_env(name):
    value = os.environ.get(name, "").strip()
    return int(value) if value.isdigit() else None


def league_settings():
    """League ID, season, team ID and cookies from the environment (None when not set)."""
    from_url = parse_league_url(os.environ.get("ESPN_LEAGUE_URL", ""))
    return {
        "league_id": _int_env("ESPN_LEAGUE_ID") or from_url.get("league_id"),
        "season_id": _int_env("ESPN_SEASON") or from_url.get("season_id") or default_season(),
        "team_id": _int_env("ESPN_TEAM_ID") or from_url.get("team_id"),
        "espn_s2": os.environ.get("ESPN_S2") or None,
        "swid": os.environ.get("ESPN_SWID") or None,
    }


load_dotenv()
_SETTINGS = league_settings()

LEAGUE_ID = _SETTINGS["league_id"]
SEASON_ID = _SETTINGS["season_id"]
TEAM_ID = _SETTINGS["team_id"]
ESPN_S2 = _SETTINGS["espn_s2"]
ESPN_SWID = _SETTINGS["swid"]


if __name__ == "__main__":
    def _mask(value):
        return f"set ({len(value)} characters)" if value else "not set"

    print(f".env file:  {'found' if os.path.exists(ENV_PATH) else 'not found'} ({ENV_PATH})")
    print(f"League ID:  {LEAGUE_ID or 'not set'}")
    print(f"Season:     {SEASON_ID}")
    print(f"Team ID:    {TEAM_ID or 'not set (will be found from your ESPN login)'}")
    print(f"ESPN_S2:    {_mask(ESPN_S2)}")
    print(f"ESPN_SWID:  {_mask(ESPN_SWID)}")
