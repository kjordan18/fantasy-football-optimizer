"""
Do our data sources have the most recent games yet?
===================================================

    python data_freshness.py                 # check the latest finished game day
    python data_freshness.py --date 2026-12-14

nflverse publishes box scores, play-by-play and snap counts some hours after a
game ends (usually overnight), and ESPN posts fantasy points as the game is
played. Projections built before those land would miss the newest game, so
auto_refresh.py only re-projects after every check below passes.

For the latest game day whose games have all finished (kickoff + 4.5 hours),
it checks, game by game:

  schedule      nflverse schedule has the final score
  player_stats  nflverse weekly player stats have rows for the game
  pbp           nflverse play-by-play has the game
  snap_counts   nflverse snap counts have the game
  espn          your ESPN league shows actual fantasy points for players
                on both teams (skipped without the ESPN login)

Fresh downloads are written to matchup/cache/ so the projection run that
follows doesn't download them again.
"""

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GAME_LENGTH = timedelta(hours=4, minutes=30)   # kickoff to "certainly over"
CHECKS = ("schedule", "player_stats", "pbp", "snap_counts", "espn")

try:
    from zoneinfo import ZoneInfo
    EASTERN = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001  (no tz database: assume EST, off by an hour in early season)
    EASTERN = timezone(timedelta(hours=-5))


def now_utc():
    return datetime.now(timezone.utc)


def kickoff_utc(gameday, gametime):
    """nflverse lists kickoffs in US Eastern time."""
    hour, minute = (int(x) for x in str(gametime or "13:00").split(":")[:2])
    day = datetime.strptime(str(gameday)[:10], "%Y-%m-%d")
    return day.replace(hour=hour, minute=minute, tzinfo=EASTERN).astimezone(timezone.utc)


def schedule_with_kickoffs(schedule):
    """Regular-season games with a timezone-aware kickoff column."""
    sched = schedule[schedule["game_type"] == "REG"].copy() if "game_type" in schedule else schedule.copy()
    sched["kickoff"] = [kickoff_utc(d, t) for d, t in zip(sched["gameday"], sched["gametime"])]
    return sched.sort_values("kickoff").reset_index(drop=True)


def cached_schedule(season):
    """Schedule from the 6-hour cache: fine for kickoff times, not for scores."""
    from matchup.common import load_schedules
    return schedule_with_kickoffs(load_schedules([season], current_season=season))


def latest_finished_gameday(schedule, now=None):
    """The games of the most recent ET calendar day on which every game is over."""
    now = now or now_utc()
    sched = schedule.copy()
    sched["et_date"] = [k.astimezone(EASTERN).date().isoformat() for k in sched["kickoff"]]
    for et_date in sorted(sched["et_date"].unique(), reverse=True):
        day = sched[sched["et_date"] == et_date]
        if (day["kickoff"] + GAME_LENGTH <= now).all():
            return et_date, day
    return None, sched.iloc[0:0]


# ---------------------------------------------------------------------------
# individual checks: each returns (ok, detail, games_missing)
# ---------------------------------------------------------------------------
def _cache_path(name, season):
    from matchup.common import CACHE_DIR, ensure_dirs
    ensure_dirs()
    return os.path.join(CACHE_DIR, f"{name}_{season}.parquet")


def _save_cache(frame, name, season, columns=None):
    try:
        if columns is not None:
            frame = frame[[c for c in columns if c in frame.columns]]
        frame.to_parquet(_cache_path(name, season), index=False)
    except Exception:  # noqa: BLE001
        pass


def check_schedule(season, games):
    import nflreadpy as nfl
    fresh = nfl.load_schedules([season]).to_pandas()
    _save_cache(fresh, "schedules", season)
    scored = fresh.set_index("game_id")["home_score"].reindex(games["game_id"])
    missing = scored[scored.isna()].index.tolist()
    return not missing, f"final scores for {len(games) - len(missing)}/{len(games)} games", missing


def check_player_stats(season, games):
    import nflreadpy as nfl
    stats = nfl.load_player_stats([season]).to_pandas()
    _save_cache(stats, "player_stats", season)
    have = set(stats["game_id"].dropna()) if "game_id" in stats else set()
    if not have:   # older releases had no game_id: fall back to team + week
        have = {gid for gid, wk, a, h in zip(games["game_id"], games["week"], games["away_team"], games["home_team"])
                if ((stats["week"] == wk) & stats["team"].isin([a, h])).any()}
    missing = [g for g in games["game_id"] if g not in have]
    return not missing, f"player stats for {len(games) - len(missing)}/{len(games)} games", missing


def check_pbp(season, games):
    import nflreadpy as nfl
    from matchup.common import PBP_COLUMNS
    pbp = nfl.load_pbp([season]).to_pandas()
    _save_cache(pbp, "pbp", season, columns=PBP_COLUMNS)
    have = set(pbp["game_id"].dropna())
    missing = [g for g in games["game_id"] if g not in have]
    return not missing, f"play-by-play for {len(games) - len(missing)}/{len(games)} games", missing


def check_snap_counts(season, games):
    import nflreadpy as nfl
    snaps = nfl.load_snap_counts([season]).to_pandas()
    _save_cache(snaps, "snap_counts", season)
    missing = []
    for gid, wk, away, home in zip(games["game_id"], games["week"], games["away_team"], games["home_team"]):
        if "game_id" in snaps and (snaps["game_id"] == gid).any():
            continue
        if not ((snaps["week"] == wk) & snaps["team"].isin([away, home])).any():
            missing.append(gid)
    return not missing, f"snap counts for {len(games) - len(missing)}/{len(games)} games", missing


def check_espn(season, games):
    """Actual fantasy points in your league for players on both teams of each game."""
    if not (os.environ.get("ESPN_S2") and os.environ.get("ESPN_SWID")):
        return None, "skipped (no ESPN login in .env)", []
    import espn_league_config as elc
    from matchup.common import to_nflverse_team
    league = elc.fetch_league()
    week = int(games["week"].max())
    with_points, seen = set(), set()
    for box in league.box_scores(week):
        for lineup in (box.home_lineup, box.away_lineup):
            for p in lineup:
                team = to_nflverse_team(p.proTeam)
                seen.add(team)
                if "points" in (p.stats.get(week) or {}):
                    with_points.add(team)
    missing, unchecked = [], 0
    for gid, away, home in zip(games["game_id"], games["away_team"], games["home_team"]):
        teams = [t for t in (away, home) if t in seen]
        if not teams:
            unchecked += 1
        elif not all(t in with_points for t in teams):
            missing.append(gid)
    checked = len(games) - unchecked
    if checked == 0:
        return None, "skipped (no rostered players from these games in this week's matchups)", []
    detail = f"fantasy points for {checked - len(missing)}/{checked} games"
    if unchecked:
        detail += f" ({unchecked} had no rostered players to check)"
    return not missing, detail, missing


CHECK_FUNCS = {
    "schedule": check_schedule, "player_stats": check_player_stats, "pbp": check_pbp,
    "snap_counts": check_snap_counts, "espn": check_espn,
}


def check_freshness(season, games, checks=CHECKS, say=print):
    """Run each check; a check that errors (no network, ESPN down) counts as not ready."""
    results = {}
    for name in checks:
        try:
            ok, detail, missing = CHECK_FUNCS[name](season, games)
        except Exception as exc:  # noqa: BLE001
            ok, detail, missing = False, f"check failed: {exc}", []
        results[name] = {"ok": ok, "detail": detail, "missing": missing}
        mark = "ok  " if ok else ("skip" if ok is None else "WAIT")
        say(f"  [{mark}] {name:<12} {detail}" + (f"  missing: {', '.join(missing)}" if missing else ""))
    ready = all(r["ok"] is not False for r in results.values())
    return ready, results


def main():
    import env_config  # noqa: F401  (loads ESPN login from .env)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--date", help="ET game date to check (default: latest finished game day)")
    parser.add_argument("--checks", nargs="*", default=list(CHECKS), choices=CHECKS)
    args = parser.parse_args()

    from matchup.common import DEFAULT_SEASON
    season = args.season or DEFAULT_SEASON
    schedule = cached_schedule(season)
    if args.date:
        schedule["et_date"] = [k.astimezone(EASTERN).date().isoformat() for k in schedule["kickoff"]]
        et_date, games = args.date, schedule[schedule["et_date"] == args.date]
    else:
        et_date, games = latest_finished_gameday(schedule)
    if games.empty:
        print("No finished games to check.")
        return 0
    print(f"Games on {et_date} (week {int(games['week'].max())}): "
          + ", ".join(f"{a}@{h}" for a, h in zip(games["away_team"], games["home_team"])))
    ready, _ = check_freshness(season, games, args.checks)
    print("All sources have these games." if ready else "Not every source has these games yet.")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
