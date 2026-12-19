"""
Re-run the weekly projections around NFL game days (no model training)
=======================================================================

    python auto_refresh.py               # decide whether a run is due, and do it
    python auto_refresh.py --dry-run     # only say what it would do
    python auto_refresh.py --status      # show the next runs and the latest checks
    python auto_refresh.py --force pre   # run a pre-game refresh now (or: --force post)

Windows Task Scheduler runs this every 15 minutes (install it with
schedule_refresh.ps1). Most of the time it finds nothing to do and exits in a
second or two. It does two kinds of runs, both with the saved models
(run_all.py --projections-only: no retraining, no backtest, no benchmark):

  pre-game   60-80 minutes before each kickoff slot (Thursday night, Saturday,
             Sunday 1:00 / 4:05-4:25 / night, Monday night), after inactives
             come out. Game-day mode: ESPN's live statuses replace the
             Friday injury report (same as gameday.py).

  post-game  once every game of a day is over, and only after
             data_freshness.py confirms nflverse (scores, player stats,
             play-by-play, snap counts) and your ESPN league have all of that
             day's games. It checks at most once an hour; if a source is
             still missing 36 hours after the last game ended it runs anyway
             and the log says what was missing. It projects the next week
             once half of the current week's games have kicked off.

Logs:  logs/auto_refresh/history.log  (one line per decision)
       logs/auto_refresh/runs/        (full output of each run)
State: logs/auto_refresh/state.json   (which runs are done; delete it to reset)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

LOG_DIR = os.path.join(HERE, "logs", "auto_refresh")
RUN_LOG_DIR = os.path.join(LOG_DIR, "runs")
STATE_PATH = os.path.join(LOG_DIR, "state.json")
HISTORY_PATH = os.path.join(LOG_DIR, "history.log")
LOCK_PATH = os.path.join(LOG_DIR, "running.lock")

PRE_WINDOW = (timedelta(minutes=80), timedelta(minutes=15))   # run between kickoff-80m and kickoff-15m
SLOT_MERGE = timedelta(minutes=45)       # 4:05 and 4:25 kickoffs share one pre-game run
CHECK_EVERY = timedelta(minutes=55)      # freshness checks for one game day, at most hourly
GIVE_UP_AFTER = timedelta(hours=36)      # run post-game anyway if a source is still missing
RUN_TIMEOUT = 3 * 3600                   # seconds
KEEP_RUN_LOGS = 80


def utcnow():
    return datetime.now(timezone.utc)


def say(message):
    os.makedirs(LOG_DIR, exist_ok=True)
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M')}  {message}"
    if sys.stdout is not None:
        print(line, flush=True)
    with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_state():
    try:
        with open(STATE_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_state(state):
    os.makedirs(LOG_DIR, exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, default=str)
    os.replace(tmp, STATE_PATH)


# ---------------------------------------------------------------------------
# what is due
# ---------------------------------------------------------------------------
def kickoff_slots(schedule):
    """[(slot_kickoff, games)] with kickoffs less than SLOT_MERGE apart merged into one slot."""
    slots = []
    for kickoff, game in zip(schedule["kickoff"], schedule.itertuples()):
        if slots and kickoff - slots[-1][0] < SLOT_MERGE:
            slots[-1][1].append(game)
        else:
            slots.append((kickoff, [game]))
    return slots


def due_pregame(schedule, state, now):
    done = set(state.get("pre_done", []))
    for kickoff, games in kickoff_slots(schedule):
        if kickoff - PRE_WINDOW[0] <= now <= kickoff - PRE_WINDOW[1] and kickoff.isoformat() not in done:
            return kickoff, games
    return None, None


def next_pregame(schedule, now):
    for kickoff, games in kickoff_slots(schedule):
        if kickoff - PRE_WINDOW[1] > now:
            return kickoff, games
    return None, None


def target_week(schedule, now):
    """The first week in which fewer than half of the games have kicked off."""
    for week, games in schedule.groupby("week"):
        if (games["kickoff"] <= now).mean() < 0.5:
            return int(week)
    return int(schedule["week"].max())


def local(dt):
    if hasattr(dt, "to_pydatetime"):
        dt = dt.to_pydatetime()
    return dt.astimezone().strftime("%a %b %d %I:%M %p").replace(" 0", " ")


# ---------------------------------------------------------------------------
# running the pipeline
# ---------------------------------------------------------------------------
def mark_caches_stale(season, keep_newer_than=timedelta(minutes=30)):
    """
    Make the current season's cached nflverse tables look old, so run_all.py
    downloads them again (the caches otherwise last 4-12 hours, long enough to
    miss a game that was published an hour ago). Files fetched in the last
    30 minutes, like the ones data_freshness.py just saved, are kept as they are.
    If a download fails the old copy is still used.
    """
    from matchup.common import CACHE_DIR
    cutoff = time.time() - keep_newer_than.total_seconds()
    old = time.time() - 7 * 86400
    for name in os.listdir(CACHE_DIR):
        if name.endswith(f"_{season}.parquet") or name.endswith(f"_{season}.pkl") and name.startswith("base_features_"):
            path = os.path.join(CACHE_DIR, name)
            if os.path.getmtime(path) < cutoff:
                os.utime(path, (old, old))


def run_pipeline(kind, season, week, push=False):
    """run_all.py --projections-only (pre-game adds game-day statuses). Returns the exit code."""
    mark_caches_stale(season)
    os.makedirs(RUN_LOG_DIR, exist_ok=True)
    log_path = os.path.join(RUN_LOG_DIR, f"{datetime.now().strftime('%Y-%m-%d_%H%M')}_{kind}_wk{week}.log")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", FF_PROJECTIONS_ONLY="1",
               LOKY_MAX_CPU_COUNT=os.environ.get("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4)))
    if kind == "pre":
        env["FF_GAMEDAY"] = "1"
    python = sys.executable
    if python.lower().endswith("pythonw.exe"):          # pythonw has no console; run_all wants one for output
        python = python[:-len("pythonw.exe")] + "python.exe"
    command = [python, "-u", os.path.join(HERE, "run_all.py"), "--season", str(season), "--week", str(week),
               "--projections-only"]
    say(f"{kind}-game run for {season} week {week} started (log: {os.path.relpath(log_path, HERE)})")
    started = time.time()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            code = subprocess.call(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=RUN_TIMEOUT, creationflags=flags)
        except subprocess.TimeoutExpired:
            code = -1
            log.write(f"\n!! stopped after {RUN_TIMEOUT // 60} minutes\n")
    minutes = (time.time() - started) / 60
    say(f"{kind}-game run for week {week} {'finished' if code == 0 else f'FAILED (exit {code})'} "
        f"in {minutes:.1f} min")
    if code == 0 and push:
        push_web_data(kind)
    prune_run_logs()
    return code


def push_web_data(kind):
    data = os.path.join("web", "ffweb", "data", "projections.json")
    try:
        subprocess.check_call(["git", "add", data], cwd=HERE)
        if subprocess.call(["git", "diff", "--cached", "--quiet"], cwd=HERE) != 0:
            subprocess.check_call(["git", "commit", "-m", f"Auto-refresh projections ({kind}-game)"], cwd=HERE)
            subprocess.check_call(["git", "push"], cwd=HERE)
            say("pushed web/ffweb/data/projections.json")
    except Exception as exc:  # noqa: BLE001
        say(f"push failed: {exc}")


def prune_run_logs():
    logs = sorted(os.listdir(RUN_LOG_DIR))
    for name in logs[:-KEEP_RUN_LOGS]:
        try:
            os.remove(os.path.join(RUN_LOG_DIR, name))
        except OSError:
            pass


class RunLock:
    """Only one refresh at a time (a run can outlast the 15-minute trigger)."""

    def __enter__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        if os.path.exists(LOCK_PATH) and time.time() - os.path.getmtime(LOCK_PATH) < RUN_TIMEOUT + 600:
            return None
        with open(LOCK_PATH, "w") as fh:
            fh.write(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        try:
            os.remove(LOCK_PATH)
        except OSError:
            pass


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="say what would run, run nothing")
    parser.add_argument("--status", action="store_true", help="show upcoming runs and recent decisions")
    parser.add_argument("--force", choices=["pre", "post"], help="run now regardless of the schedule")
    parser.add_argument("--push", action="store_true",
                        help="after a run, commit + push web/ffweb/data/projections.json (redeploys the web app)")
    args = parser.parse_args()

    import env_config  # noqa: F401  (ESPN login for the freshness check and the pipeline)
    from data_freshness import EASTERN, cached_schedule, check_freshness, latest_finished_gameday
    from matchup.common import DEFAULT_SEASON

    season = DEFAULT_SEASON
    now = utcnow()
    state = load_state()
    schedule = cached_schedule(season)
    if schedule.empty:
        say(f"no {season} schedule available; nothing to do")
        return 0

    if args.status:
        if state.get("last_poll"):
            print(f"last scheduled check: {local(datetime.fromisoformat(state['last_poll']))}")
        kickoff, games = next_pregame(schedule, now)
        if kickoff is not None:
            print(f"next pre-game run: about {local(kickoff - PRE_WINDOW[0])} "
                  f"(before {', '.join(f'{g.away_team}@{g.home_team}' for g in games)})")
        et_date, _ = latest_finished_gameday(schedule, now)
        print(f"latest finished game day: {et_date} "
              f"({'post-game run done' if et_date in state.get('post_done', []) else 'post-game run pending'})")
        print(f"post-game runs project week {target_week(schedule, now)}")
        if os.path.exists(HISTORY_PATH):
            print("\nrecent decisions:")
            with open(HISTORY_PATH, encoding="utf-8") as fh:
                for line in fh.readlines()[-12:]:
                    print("  " + line.rstrip())
        return 0

    if not args.dry_run and not args.force:
        state["last_poll"] = now.isoformat()      # heartbeat for --status
        save_state(state)

    with RunLock() as lock:
        if lock is None:
            say("another refresh is still running; skipping")
            return 0

        # ---- pre-game: game-day statuses, shortly before kickoff
        kickoff, games = due_pregame(schedule, state, now)
        if args.force == "pre" or kickoff is not None:
            week = int(games[0].week) if games else target_week(schedule, now)
            label = (f"before {', '.join(f'{g.away_team}@{g.home_team}' for g in games)} "
                     f"({local(kickoff)})") if games else "(forced)"
            if args.dry_run:
                say(f"[dry run] would do a pre-game run for week {week} {label}")
                return 0
            say(f"pre-game refresh {label}")
            code = run_pipeline("pre", season, week, push=args.push)
            if kickoff is not None:
                state.setdefault("pre_done", []).append(kickoff.isoformat())
                state["pre_done"] = state["pre_done"][-60:]
                save_state(state)
            return code

        # ---- post-game: once every source has the latest game day
        et_date, day_games = latest_finished_gameday(schedule, now)
        if et_date is None or (et_date in state.get("post_done", []) and args.force != "post"):
            return 0
        if not state.get("post_done") and args.force != "post" and not state.get("installed_after"):
            # first run ever: don't re-project for a game day that finished before this was set up
            state["installed_after"] = et_date
            state["post_done"] = [et_date]
            save_state(state)
            say(f"set up: post-game runs start after the games following {et_date}")
            return 0
        last_check = state.get("post_checks", {}).get(et_date)
        if (args.force != "post" and last_check
                and now - datetime.fromisoformat(last_check) < CHECK_EVERY):
            return 0

        finished = max(day_games["kickoff"]) + timedelta(hours=4, minutes=30)
        matchups = ", ".join(f"{a}@{h}" for a, h in zip(day_games["away_team"], day_games["home_team"]))
        say(f"checking data for {et_date} ({matchups})")
        ready, results = check_freshness(season, day_games, say=say)
        overdue = now - finished > GIVE_UP_AFTER
        if not ready and not overdue and args.force != "post":
            state.setdefault("post_checks", {})[et_date] = now.isoformat()
            state["post_checks"] = dict(list(state["post_checks"].items())[-10:])
            save_state(state)
            waiting = [name for name, r in results.items() if r["ok"] is False]
            say(f"waiting on {', '.join(waiting)}; will check again in about an hour")
            return 0
        if not ready:
            missing = [name for name, r in results.items() if r["ok"] is False]
            say(f"still missing {', '.join(missing)} {GIVE_UP_AFTER.total_seconds() / 3600:.0f}h after the games; "
                "running anyway" if overdue else "forced run despite missing data")

        week = target_week(schedule, now)
        if args.dry_run:
            say(f"[dry run] would do a post-game run for week {week}")
            return 0
        code = run_pipeline("post", season, week, push=args.push)
        failures = state.setdefault("post_failures", {})
        failures[et_date] = 0 if code == 0 else failures.get(et_date, 0) + 1
        if code == 0 or overdue or failures[et_date] >= 3:      # a failed run is retried hourly, 3 tries
            state.setdefault("post_done", []).append(et_date)
            state["post_done"] = state["post_done"][-60:]
        state.setdefault("post_checks", {})[et_date] = utcnow().isoformat()
        save_state(state)
        return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001  (Task Scheduler shows nothing: leave a trace in the log)
        import traceback
        say(f"auto_refresh crashed: {exc}")
        with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
            traceback.print_exc(file=fh)
        sys.exit(1)
