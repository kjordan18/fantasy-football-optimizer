"""
Run the whole weekly pipeline, one step at a time
=================================================

Two ways to use this file:

  A) Step through it in VS Code (recommended the first few times)
     Open run_all.py, then click "Run Cell" above each "# %%" line, top to
     bottom (or Shift+Enter inside a cell). Each step prints what it did,
     checks that its output looks right, and shows a small table.
     (VS Code asks to install "ipykernel" the first time; say yes.)

  B) Run everything from a terminal
       python run_all.py                     # next week, every step
       python run_all.py --week 13           # a specific week
       python run_all.py --backtest          # also re-pick the matchup features (~2 min)
       python run_all.py --skip espn weather # skip steps by name
       python run_all.py --benchmark         # also compare our past projections with ESPN's
       python run_all.py --projections-only  # re-project with the saved models: no training at all

Steps
  1  setup     packages, ESPN login, files
  2  espn      pull league scoring + your roster from ESPN
  3  scoring   check our point math against ESPN's real scores from last week
  4  main      weekly_projection_model.py (per-channel projections, D/ST, waivers)
  5  weather   weather forecast multipliers for this week's games
  6  matchup   Vegas, usage, teammates, unit ratings, rest/travel for this week
  7  backtest  (optional) which matchup groups help each position
  8  project   projections with the chosen matchup features
  9  final     apply weather, blend with ESPN, optimize the lineup, save final files
 10  league    league power rankings and top waiver pickups
 11  benchmark (optional) our projections vs ESPN's on past weeks (espn_benchmark.py)
 12  ros       rest-of-season projections for every rostered player + free agents
 13  trades    ROS power rankings, positional scarcity, trade ideas
             (then try trades yourself: streamlit run trade/app.py)
 14  web       export projections for the web app (web/ffweb/data/projections.json)

Final files (project folder):
  final_roster_projection.csv   every rostered player: floor / median / ceiling + notes
  final_lineup.csv              the optimized starting lineup
  trade/output/ros_players.csv  every player's projected points for each remaining week
  trade/output/trade_ideas.csv  trades that raise your lineup without lowering theirs
"""

# %% ------------------------------------------------------------------------
# SETTINGS  (edit these, then run the cells below in order)
SEASON = 2026
WEEK = None              # None = the next week that hasn't been played yet
RUN_BACKTEST = "auto"    # "auto" = only when the saved choice is missing or 7+ days old; True / False to force
SKIP = []                # e.g. ["espn", "weather"]
RUN_BENCHMARK = False    # True = also run step 11 (ours vs ESPN on finished weeks; first run downloads ESPN history)
USE_ESPN_BLEND = False   # True = blend our projections with ESPN's (shelved: ESPN is a diagnostic, not an input)
RUN_ROS = True           # step 12 (rest-of-season projections, ~1-2 min) and step 13 (trade ideas)
RUN_WEB_EXPORT = True    # step 14 (projections for the whole player pool, for the web app; ~2-4 min)
PROJECTIONS_ONLY = False # True = never retrain: reuse the saved models however old (auto_refresh.py sets this)

import json
import os
import subprocess
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import env_config   # loads .env (league URL / ID and ESPN cookies) into the environment

import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from report import (bold, check, done, fail, info, ok, show_table, step, summary_of_warnings, warn)

if __name__ == "__main__" and "ipykernel" not in sys.modules:
    import argparse
    parser = argparse.ArgumentParser(description="Run the weekly fantasy pipeline")
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--week", type=int, default=WEEK)
    parser.add_argument("--backtest", action="store_true", help="re-run the matchup backtest")
    parser.add_argument("--no-backtest", action="store_true")
    parser.add_argument("--skip", nargs="*", default=SKIP)
    parser.add_argument("--benchmark", action="store_true", help="also compare past projections with ESPN's")
    parser.add_argument("--no-espn-blend", action="store_true", help="don't blend our projections with ESPN's")
    parser.add_argument("--espn-blend", action="store_true", help="blend our projections with ESPN's (off by default)")
    parser.add_argument("--projections-only", action="store_true",
                        help="reuse the saved models however old: no training, no backtest, no benchmark")
    args = parser.parse_args()
    PROJECTIONS_ONLY = PROJECTIONS_ONLY or args.projections_only
    SEASON, WEEK, SKIP = args.season, args.week, args.skip
    RUN_BACKTEST = True if args.backtest else (False if args.no_backtest else RUN_BACKTEST)
    RUN_BENCHMARK = RUN_BENCHMARK or args.benchmark
    if args.espn_blend:
        USE_ESPN_BLEND = True
    if args.no_espn_blend:
        USE_ESPN_BLEND = False

PROJECTIONS_ONLY = PROJECTIONS_ONLY or os.environ.get("FF_PROJECTIONS_ONLY") == "1"
if PROJECTIONS_ONLY:
    RUN_BACKTEST, RUN_BENCHMARK = False, False
    os.environ["FF_PROJECTIONS_ONLY"] = "1"   # read by matchup.project_week (reuse last week's matchup models)

RUN_START = time.time()
STATE = {}   # things later steps reuse


def run_script(command):
    """Run a script and stream its output here (works in a terminal and in VS Code cells)."""
    process = subprocess.Popen(
        [sys.executable, "-u"] + command, cwd=PROJECT_DIR,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    for line in process.stdout:
        if "Warning" in line and "warnings.warn" not in line:
            continue
        print("    │ " + line.rstrip())
    return process.wait()


def skipped(name):
    if name in SKIP:
        info(f"skipped ({name} is in SKIP)")
        return True
    return False


# %% ------------------------------------------------------------------------
step(1, "Setup checks", "packages, ESPN login cookies, project files")

missing = []
for package in ("nflreadpy", "pandas", "numpy", "sklearn", "scipy", "espn_api", "pyarrow"):
    try:
        __import__(package)
    except ImportError:
        missing.append(package)
check(not missing, "All packages installed",
      f"Missing packages: {', '.join(missing)}  ->  pip install {' '.join(missing).replace('sklearn', 'scikit-learn')}")

has_login = bool(os.environ.get("ESPN_S2")) and bool(os.environ.get("ESPN_SWID"))
check(has_login, "ESPN_S2 and ESPN_SWID are set",
      "ESPN_S2 / ESPN_SWID not set: ESPN steps will use the saved my_roster.csv")
check(bool(env_config.LEAGUE_ID), f"League {env_config.LEAGUE_ID} set",
      "No league set: copy .env.example to .env and paste your league URL into ESPN_LEAGUE_URL")

for path in ("weekly_projection_model.py", "custom_scoring.py", "espn_league_config.py",
             "matchup/features.py", "weather/apply_weather.py"):
    check(os.path.exists(path), f"found {path}", f"missing {path}")

import nflreadpy as nfl
from matchup.common import load_schedules

schedule = load_schedules([SEASON], current_season=SEASON)
unplayed = schedule[schedule["home_score"].isna()]
if WEEK is None:
    WEEK = int(unplayed["week"].min()) if not unplayed.empty else int(schedule["week"].max())
games_this_week = schedule[schedule["week"] == WEEK]
ok(f"Projecting {bold(f'{SEASON} week {WEEK}')}  ({len(games_this_week)} games, "
   f"{games_this_week['gameday'].min()} to {games_this_week['gameday'].max()})")
done(1)


# %% ------------------------------------------------------------------------
step(2, "ESPN league pull", "scoring rules + your roster -> league_scoring_settings.csv, my_roster.csv")

league = None
if not skipped("espn"):
    if not has_login:
        warn("No ESPN login: keeping the existing my_roster.csv")
    else:
        try:
            import contextlib
            import io

            import espn_league_config as elc
            league = elc.fetch_league()
            with contextlib.redirect_stdout(io.StringIO()):   # elc prints full tables; we show a summary
                scoring_df = elc.dump_scoring_settings(league)
                team = elc.find_my_team(league)
                roster_df = elc.dump_my_roster(league, team.team_id)
                elc.write_league_config(scoring_df, roster_df, team.team_id)
            ok(f"Connected to league {elc.LEAGUE_ID}: {len(league.teams)} teams; you are {bold(team.team_name)}")
            ok(f"{len(scoring_df)} scoring rules saved")
            ok(f"{len(roster_df)} players saved to my_roster.csv")
        except Exception as exc:
            fail(f"ESPN pull failed ({exc}); using the existing my_roster.csv")

roster = pd.read_csv("my_roster.csv")
check(len(roster) >= 10, f"my_roster.csv has {len(roster)} players", f"my_roster.csv only has {len(roster)} players")
show_table(roster, ["name", "position", "pro_team", "lineup_slot", "injury_status"], title="Your roster",
           headers={"pro_team": "team", "lineup_slot": "slot", "injury_status": "status"})
done(2)


# %% ------------------------------------------------------------------------
step(3, "Scoring check", "our league-points math vs ESPN's actual scores for last week")

if not skipped("scoring"):
    from custom_scoring import score_components
    from matchup.project_week import name_key

    last_week = WEEK - 1
    stats = nfl.load_player_stats([SEASON]).to_pandas()
    stats = stats[(stats["week"] == last_week) & (stats["season_type"] == "REG")]
    check(not stats.empty, f"nflverse has stats for week {last_week} ({len(stats):,} player rows)",
          f"nflverse has no stats for week {last_week} yet")
    if league is not None and not stats.empty:
        try:
            espn_rows = []
            for box in league.box_scores(last_week):
                for lineup in (box.home_lineup, box.away_lineup):
                    for p in lineup:
                        if p.position in ("QB", "RB", "WR", "TE", "K"):
                            espn_rows.append({"name": p.name, "position": p.position, "espn_points": p.points})
            espn_df = pd.DataFrame(espn_rows).drop_duplicates("name")
            stats["key"] = stats["player_display_name"].map(name_key)
            stats["our_points"] = stats.apply(lambda r: round(sum(score_components(r).values()), 2), axis=1)
            espn_df["key"] = espn_df["name"].map(name_key)
            both = espn_df.merge(stats[["key", "our_points"]], on="key", how="inner")
            both["diff"] = (both["our_points"] - both["espn_points"]).round(2)
            exact = (both["diff"].abs() <= 0.1).mean()
            check(exact >= 0.9, f"{exact:.0%} of {len(both)} rostered players match ESPN within 0.1 pts",
                  f"only {exact:.0%} of {len(both)} players match ESPN within 0.1 pts (check custom_scoring.py)")
            off = both[both["diff"].abs() > 0.1].sort_values("diff", key=abs, ascending=False)
            if not off.empty:
                show_table(off, ["name", "position", "espn_points", "our_points", "diff"],
                           title="Biggest mismatches", max_rows=10)
        except Exception as exc:
            warn(f"Could not read ESPN box scores ({exc})")
    elif league is None:
        info("No ESPN connection: skipping the ESPN comparison")
done(3)


# %% ------------------------------------------------------------------------
step(4, "Main projection model", "weekly_projection_model.py: per-channel projections, D/ST, waivers")

if not skipped("main"):
    # Point the main model at this week without editing the file
    main_argv = ["weekly_projection_model.py"] + (["--max-age-days", "36500"] if PROJECTIONS_ONLY else [])
    code = (
        "import sys, weekly_projection_model as m; "
        f"m.PROJECTED_SEASON = {SEASON}; m.PROJECTED_WEEK = {WEEK}; sys.argv = {main_argv!r}; m.main()"
    )
    if PROJECTIONS_ONLY:
        info("projections only: using the saved models in model_cache/ however old")
    started = time.time()
    status = run_script(["-c", code])
    check(status == 0, "weekly_projection_model.py finished", f"weekly_projection_model.py exited with code {status}")

    if os.path.exists("roster_projection.csv"):
        fresh = os.path.getmtime("roster_projection.csv") >= started - 5
        check(fresh, "roster_projection.csv was rewritten", "roster_projection.csv is from an earlier run")
        main_proj = pd.read_csv("roster_projection.csv")
        filled = pd.to_numeric(main_proj.get("pred_median"), errors="coerce").notna().sum()
        check(filled >= len(main_proj) - 3, f"{filled}/{len(main_proj)} players have a projection",
              f"only {filled}/{len(main_proj)} players have a projection")
    if os.path.exists("component_backtest_metrics.csv"):
        show_table(pd.read_csv("component_backtest_metrics.csv"),
                   ["position", "n_player_weeks", "mae_player_form_only", "mae_with_opponent_profiles"],
                   title="Main model backtest (2025, average miss in points; lower is better)",
                   headers={"n_player_weeks": "player-weeks", "mae_player_form_only": "form only",
                            "mae_with_opponent_profiles": "with opponent"},
                   formats={"mae_player_form_only": "{:.2f}", "mae_with_opponent_profiles": "{:.2f}"})
done(4)


# %% ------------------------------------------------------------------------
step(5, "Weather", "forecast multipliers for this week's outdoor games")

if not skipped("weather"):
    factors = os.path.join("weather", "output", "weather_position_factors.csv")
    if not os.path.exists(factors):
        info("No trained weather model yet: training it (first time only, ~5-10 min)")
        run_script([os.path.join("weather", "weather_impact_model.py")])
    status = run_script([os.path.join("weather", "weather_impact_model.py"),
                         "--forecast", "--season", str(SEASON), "--week", str(WEEK)])
    adj_path = os.path.join("weather", "output", "weekly_weather_adjustments.csv")
    if status == 0 and os.path.exists(adj_path):
        adj = pd.read_csv(adj_path)
        ok(f"weather multipliers for {len(adj)} teams")
        moved = adj[[c for c in adj.columns if c.endswith("_mult")]].sub(1).abs().max(axis=1) > 0.01
        show_table(adj[moved], ["team", "conditions", "temp_f", "wind_mph", "QB_mult", "WR_mult", "RB_mult", "K_mult"],
                   title="Games where weather moves projections",
                   formats={c: "{:.3f}" for c in ("QB_mult", "WR_mult", "RB_mult", "K_mult")})
    else:
        warn("No weather forecast this week (Open-Meteo unreachable or forecast window too far out)")
done(5)


# %% ------------------------------------------------------------------------
step(6, "Matchup data", "Vegas lines, usage, teammate availability, unit ratings, rest/travel")

from matchup.common import FIRST_SEASON
from matchup.evaluate import build_base_features
from matchup.features import build_context
from matchup.unit_ratings import unit_rankings

ctx = build_context(range(FIRST_SEASON, SEASON + 1), current_season=SEASON)
base = build_base_features(range(FIRST_SEASON, SEASON + 1))
STATE.update(ctx=ctx, base=base)

last_stats_week = int(base[base["season"] == SEASON]["week"].max())
check(last_stats_week >= WEEK - 1, f"player stats are current through week {last_stats_week}",
      f"player stats only go through week {last_stats_week} (nflverse usually updates by Tuesday)")
ok(f"{len(base):,} player-weeks of history ({FIRST_SEASON}-{SEASON})")

lines = ctx["vegas"][(ctx["vegas"]["season"] == SEASON) & (ctx["vegas"]["week"] == WEEK)]
have_lines = lines["vegas_implied_total"].notna().sum()
check(have_lines >= len(lines) - 2, f"Vegas lines for {have_lines}/{len(lines)} teams",
      f"Vegas lines only for {have_lines}/{len(lines)} teams (lines post early in the week)")

from matchup.common import to_nflverse_team
my_teams = set(roster["pro_team"].map(to_nflverse_team))
show_table(lines[lines["team"].isin(my_teams)].sort_values("vegas_implied_total", ascending=False),
           ["team", "vegas_implied_total", "vegas_opp_implied_total", "vegas_spread", "vegas_game_total"],
           title="Vegas: your players' teams",
           headers={"vegas_implied_total": "implied pts", "vegas_opp_implied_total": "opp implied",
                    "vegas_spread": "spread", "vegas_game_total": "O/U"},
           formats={c: "{:.1f}" for c in ("vegas_implied_total", "vegas_opp_implied_total", "vegas_spread", "vegas_game_total")})

ranks = unit_rankings(ctx["ratings"], SEASON, WEEK)
check(len(ranks) == 32, "unit ratings for all 32 teams", f"unit ratings for {len(ranks)} teams")
show_table(ranks[ranks["team"].isin(my_teams)],
           ["team", "Pass offense", "Pass protection (OL)", "Run blocking (OL)", "WR room", "TE room",
            "Pass rush", "Pass defense", "Run defense"],
           title="Unit ranks for your players' teams (1 = best in the NFL)")
done(6)


# %% ------------------------------------------------------------------------
step(7, "Matchup backtest", "which feature groups lower the error for each position (2024 picks, 2025 test)")

from matchup.common import OUTPUT_DIR
from matchup.evaluate import run_backtest, summary_table

selection_path = os.path.join(OUTPUT_DIR, "selected_feature_groups.json")
needs = (not os.path.exists(selection_path)
         or time.time() - os.path.getmtime(selection_path) > 7 * 86400)
do_backtest = needs if RUN_BACKTEST == "auto" else bool(RUN_BACKTEST)
if "backtest" in SKIP:
    do_backtest = False

if do_backtest:
    results, selected, influence = run_backtest(base, ctx)
    show_table(summary_table(results), title="2025 average miss (points per player-week; lower is better)",
               formats={p: "{:.3f}" for p in ("QB", "RB", "WR", "TE", "K")})
    sig = influence[influence["significant"]].copy()
    sig = sig.reindex(sig["points_per_sd"].abs().sort_values(ascending=False).index)
    show_table(sig, ["position", "label", "points_per_sd", "ci95_low", "ci95_high"],
               title="What moves players beyond their recent form (points per 1 SD; significant only)",
               headers={"label": "factor", "points_per_sd": "pts / SD", "ci95_low": "low", "ci95_high": "high"},
               formats={"points_per_sd": "{:+.2f}", "ci95_low": "{:+.2f}", "ci95_high": "{:+.2f}"}, max_rows=20)
else:
    info(f"using the saved choice from {time.strftime('%Y-%m-%d', time.localtime(os.path.getmtime(selection_path)))}"
         " (set RUN_BACKTEST = True to redo it)")
    if os.path.exists(selection_path):
        selected = json.load(open(selection_path))
    else:
        warn("no saved feature choice yet: every matchup group will be used (set RUN_BACKTEST = True)")
        selected = {}
for position, groups in selected.items():
    ok(f"{position}: {', '.join(groups) or 'current model only'}")
done(7)


# %% ------------------------------------------------------------------------
step(8, "Matchup projections", "per-channel projections with the chosen matchup features")

from matchup.project_week import project_week

projection, _ = project_week(SEASON, WEEK, roster=roster, ctx=ctx, base=base, retrain=do_backtest)
scored = pd.to_numeric(projection["pred_median"], errors="coerce").notna().sum()
check(scored >= len(projection) - 2, f"{scored}/{len(projection)} players projected",
      f"only {scored}/{len(projection)} players projected")
unmatched = projection[projection["projection_note"].astype(str).str.contains("no nflverse|no game")]
check(unmatched.empty, "every player matched to nflverse",
      f"no match for: {', '.join(unmatched['name'])}")
big = projection[pd.to_numeric(projection.get("matchup_change"), errors="coerce").abs() >= 3]
if not big.empty:
    info(f"{len(big)} player(s) moved 3+ points vs the main model; worth a look: {', '.join(big['name'])}")
show_table(projection.sort_values("pred_median", ascending=False),
           ["name", "position", "nfl_team", "opponent_team", "pred_floor", "pred_median", "pred_ceiling",
            "main_model_points", "matchup_change", "matchup_notes"],
           title="Roster projections with matchup features",
           headers={"nfl_team": "team", "opponent_team": "opp", "pred_floor": "floor", "pred_median": "proj",
                    "pred_ceiling": "ceiling", "main_model_points": "main", "matchup_change": "change",
                    "matchup_notes": "why"},
           formats={"pred_floor": "{:.1f}", "pred_median": "{:.1f}", "pred_ceiling": "{:.1f}",
                    "main_model_points": "{:.1f}", "matchup_change": "{:+.1f}"}, max_width=60)
done(8)


# %% ------------------------------------------------------------------------
step(9, "Final lineup", "weather applied, lineup optimized, files saved")

import weekly_projection_model as wpm
from weather.apply_weather import apply_weather_adjustments

final = projection.copy()
if "weather" not in SKIP:
    final = apply_weather_adjustments(final)
    if "weather_mult" in final:
        touched = (final["weather_mult"].sub(1).abs() > 0.005).sum()
        ok(f"weather applied ({touched} player(s) adjusted)")
if USE_ESPN_BLEND and "espnblend" not in SKIP:
    from espn_blend import apply_espn_blend
    final = apply_espn_blend(final, SEASON, WEEK)
elif "espn" not in SKIP:
    # ESPN's number shown next to ours for comparison only; it never changes our projection
    try:
        from espn_benchmark import name_key
        from espn_blend import espn_week_projections
        _espn = espn_week_projections(SEASON, WEEK).dropna(subset=["espn_proj"])
        _espn = _espn.assign(position=_espn["position"].str.upper()).drop_duplicates(["key", "position"])
        _lookup = _espn.set_index(["key", "position"])["espn_proj"]
        final["espn_proj"] = [round(float(_lookup.get((name_key(n), str(p).upper()), float("nan"))), 2)
                              for n, p in zip(final["name"], final["position"])]
    except Exception as exc:  # noqa: BLE001
        info(f"ESPN comparison column skipped ({exc})")
lineup = wpm.optimize_lineup(final)
check(len(lineup) == 10, f"filled all {len(lineup)} lineup slots", f"only filled {len(lineup)} of 10 slots")

slot_order = ["QB", "RB1", "RB2", "WR1", "WR2", "TE", "FLEX", "OP", "D/ST", "K"]
lineup["_order"] = lineup["optimized_slot"].map({s: i for i, s in enumerate(slot_order)})
lineup = lineup.sort_values("_order")
show_table(lineup, ["optimized_slot", "name", "position", "opponent_team", "pred_floor", "pred_median", "pred_ceiling"]
           + (["espn_proj"] if "espn_proj" in lineup else []) + ["matchup_notes"],
           title=f"Optimized lineup, week {WEEK}",
           headers={"optimized_slot": "slot", "opponent_team": "opp", "pred_floor": "floor",
                    "pred_median": "proj", "pred_ceiling": "ceiling", "espn_proj": "ESPN", "matchup_notes": "why"},
           formats={"pred_floor": "{:.1f}", "pred_median": "{:.1f}", "pred_ceiling": "{:.1f}", "espn_proj": "{:.1f}"},
           max_width=60)
print(f"\n  {bold('Projected starters total:')} {lineup['pred_median'].sum():.1f} points")

bench = final[~final["name"].isin(lineup["name"])].sort_values("pred_median", ascending=False)
show_table(bench, ["name", "position", "pred_median", "projection_note"], title="Bench",
           headers={"pred_median": "proj", "projection_note": "note"}, formats={"pred_median": "{:.1f}"})

final.drop(columns=[c for c in final.columns if c.startswith("_")]).to_csv("final_roster_projection.csv", index=False)
lineup.drop(columns=["_order"]).to_csv("final_lineup.csv", index=False)
ok("saved final_roster_projection.csv and final_lineup.csv")
done(9)


# %% ------------------------------------------------------------------------
step(10, "League rankings and waivers", "every team's best lineup this week, and the top free agents")

if os.path.exists("team_projection_rankings.csv") and os.path.getsize("team_projection_rankings.csv") > 5:
    rankings = pd.read_csv("team_projection_rankings.csv")
    rankings.insert(0, "rank", range(1, len(rankings) + 1))
    my_team_id = env_config.TEAM_ID
    try:
        my_team_id = my_team_id or json.load(open("league_config.json")).get("team_id")
    except Exception:
        pass
    if my_team_id and "team_id" in rankings:
        mine = rankings["team_id"] == my_team_id
        rankings.loc[mine, "team"] = rankings.loc[mine, "team"] + "  <- you"
    show_table(rankings, ["rank", "team", "projected_starter_points", "projected_roster_points"],
               title=f"League power rankings, week {WEEK} (projected starting lineup)",
               headers={"projected_starter_points": "starters", "projected_roster_points": "whole roster"},
               formats={"projected_starter_points": "{:.1f}", "projected_roster_points": "{:.1f}"})
else:
    info("No team rankings this run (needs the ESPN login)")

waivers = pd.read_csv("waiver_pickups.csv") if os.path.exists("waiver_pickups.csv") and os.path.getsize("waiver_pickups.csv") > 5 else pd.DataFrame()
if not waivers.empty:
    # Re-project free agents with the same matchup model as your roster
    # (Vegas, usage shifts when teammates are out, unit ratings) plus weather.
    try:
        fa_roster = pd.DataFrame({
            "name": waivers["name"], "position": waivers["position"], "pro_team": waivers["nfl_team"],
            "lineup_slot": "BE", "eligible_slots": "", "injury_status": waivers.get("injury_status", ""),
            "expected_return_this_week": False,
        })
        fa_proj, _ = project_week(SEASON, WEEK, roster=fa_roster, ctx=ctx, base=base,
                                  verbose=False, retrain=False, write_outputs=False)
        if "weather" not in SKIP:
            fa_proj = apply_weather_adjustments(fa_proj)
        fa_proj = fa_proj.set_index("name")
        for col in ("pred_floor", "pred_median", "pred_ceiling", "usage_boost_points", "matchup_notes"):
            if col in fa_proj:
                new_values = waivers["name"].map(fa_proj[col])
                waivers[col] = new_values.where(new_values.notna(), waivers.get(col)) if col in waivers else new_values
        waivers = waivers.sort_values("pred_median", ascending=False)
        waivers.to_csv("final_waiver_pickups.csv", index=False)
        ok("free agents re-projected with matchup, usage-shift and weather adjustments (final_waiver_pickups.csv)")
    except Exception as exc:
        warn(f"could not re-project free agents with the matchup model ({exc}); showing the main model's numbers")
    show_table(waivers, ["name", "position", "nfl_team", "opponent_team", "pred_floor", "pred_median",
                         "pred_ceiling", "snap_share_last3", "matchup_notes"],
               title="Top waiver pickups (on an active roster, on the depth chart, playing real snaps)",
               headers={"nfl_team": "team", "opponent_team": "opp", "pred_floor": "floor", "pred_median": "proj",
                        "pred_ceiling": "ceiling", "snap_share_last3": "snap %", "matchup_notes": "why"},
               formats={"pred_floor": "{:.1f}", "pred_median": "{:.1f}", "pred_ceiling": "{:.1f}",
                        "snap_share_last3": "{:.0%}"}, max_width=50)
else:
    info("No waiver pickups this run (needs the ESPN login)")
done(10)


# %% ------------------------------------------------------------------------
step(11, "ESPN benchmark", "our projections vs ESPN's on finished weeks, by position and stat category")

if not RUN_BENCHMARK or skipped("benchmark"):
    info("not run (set RUN_BENCHMARK = True or pass --benchmark); or run: python espn_benchmark.py")
else:
    code = run_script(["espn_benchmark.py"])
    check(code == 0, "benchmark finished; tables saved in benchmark/output/",
          f"espn_benchmark.py exited with code {code}")
    summary_path = os.path.join("benchmark", "output", "espn_benchmark_by_position.csv")
    if code == 0 and os.path.exists(summary_path):
        bench = pd.read_csv(summary_path)
        bench = bench[bench["sample"] == "relevant"]
        show_table(bench, ["position", "n", "mae_ours", "mae_espn", "mae_gap", "winner"],
                   title="Ours vs ESPN (fantasy-relevant player-weeks; negative gap = we're better)",
                   headers={"mae_ours": "MAE ours", "mae_espn": "MAE ESPN", "mae_gap": "gap"},
                   formats={"mae_ours": "{:.2f}", "mae_espn": "{:.2f}", "mae_gap": "{:+.2f}"})
done(11)


# %% ------------------------------------------------------------------------
step(12, "Rest of season", "every player's projected points for each remaining week, all teams + free agents")

STATE["ros"] = None
if not RUN_ROS or skipped("ros"):
    info("not run")
else:
    try:
        from trade.pipeline import ros_step
        ros_league = league if "league" in globals() and league is not None else None
        snapshot, ros_weekly, ros_players = ros_step(
            SEASON, WEEK, league=ros_league, ctx=globals().get("ctx"), base=globals().get("base"),
            use_weather="weather" not in SKIP, say=info)
        STATE["ros"] = (snapshot, ros_weekly)
        weeks_left = sorted(ros_weekly["week"].unique())
        ok(f"projected {ros_players.shape[0]} players for weeks {weeks_left[0]}-{weeks_left[-1]} "
           f"(trade/output/ros_players.csv)")
        mine = ros_players[ros_players["fantasy_team_id"] == snapshot.get("my_team_id")]
        week_cols = [c for c in ros_players.columns if c.startswith("wk")]
        show_table(mine, ["name", "position", "ros_points", "ros_ppg", "games_left", "playoff_points"] + week_cols + ["note"],
                   title="Your team, rest of season",
                   headers={"ros_points": "ROS", "ros_ppg": "per game", "games_left": "games",
                            "playoff_points": "playoffs"},
                   formats={c: "{:.1f}" for c in ["ros_points", "ros_ppg", "playoff_points"] + week_cols})
        fa = ros_players[ros_players["fantasy_team_id"] == 0].head(10)
        show_table(fa, ["name", "position", "nfl_team", "ros_points", "ros_ppg", "note"],
                   title="Best free agents, rest of season",
                   headers={"ros_points": "ROS", "ros_ppg": "per game"},
                   formats={"ros_points": "{:.1f}", "ros_ppg": "{:.1f}"})
    except Exception as exc:
        fail(f"ROS projections failed: {exc}")
done(12)


# %% ------------------------------------------------------------------------
step(13, "Trade ideas", "ROS power rankings and trades that raise your starting lineup")

if STATE.get("ros") is None or skipped("trades"):
    info("not run (needs step 12)")
else:
    from trade.pipeline import trade_step
    snapshot, ros_weekly = STATE["ros"]
    trade_model, ideas = trade_step(snapshot, ros_weekly)
    rank = trade_model.power_rankings()
    rank.loc[rank["team_id"] == trade_model.my_team_id, "team"] += "  <- you"
    show_table(rank, ["rank", "team", "ros_lineup_points", "per_week", "playoff_points"],
               title="ROS power rankings (best lineup every remaining week)",
               headers={"ros_lineup_points": "ROS starters", "per_week": "per week", "playoff_points": "playoffs"},
               formats={"ros_lineup_points": "{:.1f}", "per_week": "{:.1f}", "playoff_points": "{:.1f}"})
    show_table(trade_model.scarcity, ["position", "replacement", "avg_starter", "starter_edge", "scarcity_index"],
               title="Positional scarcity (replacement = best free agent)",
               formats={"replacement": "{:.1f}", "avg_starter": "{:.1f}", "starter_edge": "{:.1f}",
                        "scarcity_index": "{:.2f}"})
    if ideas.empty:
        info("no trades found that raise your lineup without lowering theirs")
    else:
        show_table(ideas.head(10), ["partner", "you_send", "you_get", "your_gain", "their_gain", "vor_balance"],
                   title="Trade ideas (both lineups improve; full list in trade/output/trade_ideas.csv)",
                   headers={"your_gain": "you +", "their_gain": "them +", "vor_balance": "VOR bal"},
                   formats={"your_gain": "{:+.1f}", "their_gain": "{:+.1f}", "vor_balance": "{:+.0f}"},
                   max_width=40)
    info("Try your own trades: streamlit run trade/app.py")
done(13)


# %% ------------------------------------------------------------------------
step(14, "Web app export", "our projections for the whole player pool -> web/ffweb/data/projections.json")

if not RUN_WEB_EXPORT or skipped("web"):
    info("not run")
else:
    try:
        from export_web_data import export
        exported = export(SEASON, WEEK, ctx=globals().get("ctx"), base=globals().get("base"),
                          use_weather="weather" not in SKIP)
        ok(f"{len(exported['players'])} players exported; redeploy the web app to publish them")
    except Exception as exc:
        fail(f"web export failed: {exc}")
done(14)


# %% ------------------------------------------------------------------------
print()
print(bold(f"Finished in {(time.time() - RUN_START) / 60:.1f} minutes"))
summary_of_warnings()
