"""
Do eliminated or clinched teams play their regulars less, and do those players score less?
==========================================================================================

Regular = his team's usual starter by snaps (matchup/stakes.py REGULAR_SNAPS) over its
last three games, who played in the most recent one. For weeks 14 on, 2018 to now:

  1. playing time by team status (still alive, eliminated, clinched, seed locked)
  2. the same team before vs after it was eliminated / clinched
  3. the last week of the season: points vs projection, and the locked-team rule tested
     on each season with its size set by the other seasons

    python stakes_benchmark.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

from matchup import stakes, teammates, usage  # noqa: E402
from matchup.common import DEFAULT_SEASON, cached_load, load_pbp, load_schedules, team_game_table  # noqa: E402
from report import done, info, show_table, step  # noqa: E402

FIRST, FIRST_WEEK_SHOWN = 2018, 14
OUT_DIR = os.path.join(PROJECT_DIR, "benchmark", "output")


def load_panel():
    """One row per regular per team game, including the games he missed."""
    import nflreadpy as nfl
    import weekly_projection_model as wpm

    seasons = list(range(FIRST, DEFAULT_SEASON + 1))
    schedules = load_schedules(seasons)
    stats = cached_load("player_stats", nfl.load_player_stats, seasons)
    stats = stats[stats["season_type"] == "REG"]
    snaps, rosters, opportunity = usage.load_usage_sources(seasons, DEFAULT_SEASON)
    injuries = teammates.load_injuries(seasons, DEFAULT_SEASON)
    raw = usage.build_raw_usage(stats, load_pbp(seasons), snaps, rosters, opportunity)
    raw = raw[["player_id", "season", "week", "team", "snap_share"]].dropna()

    games = team_game_table(schedules).sort_values("week")
    games["n"] = games.groupby(["team", "season"]).cumcount()
    games["spread"] = np.where(games["listed_home"] == 1, games["spread_line"], -games["spread_line"])
    played = raw.merge(games[["team", "season", "week", "n"]], on=["team", "season", "week"])
    lags = pd.concat([played.assign(n=played["n"] + k, lag=k) for k in (1, 2, 3)])
    panel = lags.groupby(["player_id", "season", "team", "n"], as_index=False).agg(
        usual=("snap_share", "mean"), last=("lag", "min"))
    panel = panel[panel["last"] == 1].merge(games[["team", "season", "n", "week", "spread"]], on=["team", "season", "n"])
    panel = panel.merge(played[["player_id", "season", "team", "n", "snap_share"]],
                        on=["player_id", "season", "team", "n"], how="left")
    finished = set(map(tuple, raw[["season", "week"]].drop_duplicates().to_numpy()))
    panel = panel[[key in finished for key in zip(panel["season"], panel["week"])]]

    ros = rosters.dropna(subset=["gsis_id"])
    panel["position"] = panel["player_id"].map(ros.drop_duplicates("gsis_id", keep="last").set_index("gsis_id")["position"])
    panel = panel[panel["usual"] >= panel["position"].map(stakes.REGULAR_SNAPS)]
    week_ros = ros.drop_duplicates(["season", "week", "gsis_id"]).rename(
        columns={"gsis_id": "player_id", "team": "roster_team"})
    panel = panel.merge(week_ros[["season", "week", "player_id", "roster_team", "status"]],
                        on=["season", "week", "player_id"], how="left")
    traded = panel["roster_team"].notna() & (panel["roster_team"] != panel["team"]) & panel["snap_share"].isna()
    report = injuries.rename(columns={"gsis_id": "player_id"}).drop_duplicates(["season", "week", "player_id"], keep="last")
    panel = panel[~traded].merge(report[["season", "week", "player_id", "report_status"]],
                                 on=["season", "week", "player_id"], how="left")

    scored = wpm.add_player_component_targets(stats.copy())[["player_id", "season", "week", "league_points"]]
    panel = panel.merge(scored, on=["player_id", "season", "week"], how="left")
    history = {k: g.sort_values("week") for k, g in scored.groupby(["player_id", "season"])}

    def usual_points(row):
        g = history.get((row.player_id, row.season))
        return np.nan if g is None else g.loc[g["week"] < row.week, "league_points"].tail(6).mean()

    panel["played"] = panel["snap_share"].notna().astype(float)
    panel["points"] = np.where(panel["played"] == 1, panel["league_points"].fillna(0), 0.0)
    ruled_out = panel["report_status"].isin(["Out", "Doubtful"]) | (panel["status"] == "RES")
    panel["hurt"] = ((panel["played"] == 0) & ruled_out).astype(float)
    panel["sat"] = ((panel["played"] == 0) & ~ruled_out).astype(float)
    panel["snaps"] = panel["snap_share"].fillna(0)
    panel = stakes.attach_stakes(panel, schedules)
    panel["last_week"] = panel["week"] == panel["season"].map(schedules.groupby("season")["week"].max())
    panel["status"] = np.select(
        [panel["stk_locked"] == 1, panel["stk_clinched"] == 1, panel["stk_eliminated"] == 1],
        ["seed locked", "clinched", "eliminated"], "still alive")
    late = panel["last_week"]
    panel.loc[late, "usual_points"] = [usual_points(r) for r in panel[late].itertuples()]
    return panel


def within_team(panel, column):
    """Change in `column` after elimination / clinching, vs the same team earlier (weeks 10 on, not the last)."""
    g = panel[(panel["week"] >= stakes.FIRST_WEEK) & ~panel["last_week"]].dropna(subset=["spread"]).reset_index(drop=True)
    team = (g["team"] + g["season"].astype(str)).astype("category").cat.codes.to_numpy()
    X = pd.concat([g[["stk_eliminated", "stk_clinched", "usual", "spread"]],
                   pd.get_dummies(g["week"]), pd.get_dummies(g["position"])], axis=1).to_numpy(float)
    y = g[column].to_numpy(float)
    counts = np.bincount(team)
    X = X - np.stack([np.bincount(team, X[:, j]) / counts for j in range(X.shape[1])], axis=1)[team]
    y = y - (np.bincount(team, y) / counts)[team]
    beta = np.linalg.pinv(X) @ y
    score = X * (y - X @ beta)[:, None]
    by_team = np.stack([np.bincount(team, score[:, j]) for j in range(X.shape[1])], axis=1)
    bread = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(bread @ (by_team.T @ by_team) @ bread))
    return [{"measure": column, "status": label, "change": beta[j], "low": beta[j] - 1.96 * se[j],
             "high": beta[j] + 1.96 * se[j]} for j, label in enumerate(["eliminated", "clinched"])]


def locked_rule_test(panel):
    """Points in the last week for regulars on locked teams, sized on the other seasons."""
    g = panel[panel["last_week"] & (panel["status"] == "seed locked")].dropna(subset=["usual_points"])
    rows = []
    for season in sorted(g["season"].unique()):
        rest, test = g[g["season"] != season], g[g["season"] == season]
        ratio = rest["points"].sum() / rest["usual_points"].sum()
        rows.append({"season": season, "teams": test["team"].nunique(), "players": len(test),
                     "played": test["played"].mean(), "usual": test["usual_points"].mean(),
                     "actual": test["points"].mean(),
                     "miss_before": (test["points"] - test["usual_points"]).abs().mean(),
                     "miss_with_rule": (test["points"] - ratio * test["usual_points"]).abs().mean()})
    return pd.DataFrame(rows)


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    step(1, "Data", "regular starters and team playoff status, week by week")
    panel = load_panel()
    info(f"{len(panel):,} starter games, {FIRST}-{int(panel['season'].max())}")
    done(1)

    step(2, "Playing time by team status", f"week {FIRST_WEEK_SHOWN} on")
    late = panel[panel["week"] >= FIRST_WEEK_SHOWN]
    table = late.groupby(["last_week", "status"]).agg(
        starters=("played", "size"), played=("played", "mean"), hurt=("hurt", "mean"), sat=("sat", "mean"),
        snaps=("snaps", "mean")).reset_index()
    pct = {c: "{:.1%}" for c in ["played", "hurt", "sat", "snaps"]}
    show_table(table, title="Share who played, were ruled out hurt, or sat without being ruled out", formats=pct)
    done(2)

    step(3, "Same team, before vs after", "weeks 10 to second-to-last, 95% CI")
    change = pd.DataFrame([r for c in ("played", "hurt", "sat", "snaps") for r in within_team(panel, c)])
    show_table(change, formats={c: "{:+.1%}" for c in ["change", "low", "high"]})
    done(3)

    step(4, "Last week of the season", "points vs each starter's own six-game average")
    final = panel[panel["last_week"]].dropna(subset=["usual_points"])
    points = final.groupby("status").agg(starters=("points", "size"), played=("played", "mean"),
                                         usual=("usual_points", "mean"), actual=("points", "mean")).reset_index()
    show_table(points, formats={"played": "{:.0%}", "usual": "{:.1f}", "actual": "{:.1f}"})
    rule = locked_rule_test(panel)
    show_table(rule, title="Locked teams: average miss with and without the cut (sized on the other seasons)",
               formats={"played": "{:.0%}", **{c: "{:.1f}" for c in ["usual", "actual", "miss_before", "miss_with_rule"]}})
    done(4)
    for name, frame in {"status": table, "within_team": change, "last_week": points, "locked_rule": rule}.items():
        frame.to_csv(os.path.join(OUT_DIR, f"stakes_{name}.csv"), index=False)
    return {"panel": panel, "table": table, "change": change, "points": points, "rule": rule}


if __name__ == "__main__":
    run()
