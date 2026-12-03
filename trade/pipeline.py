"""
The two run_all.py steps for rest-of-season projections and trades, kept
here so run_all.py only needs a few lines per step.
"""

import os

import pandas as pd

from trade import league_data, ros
from trade.engine import LeagueModel


def next_week_matchup_points(players, season, week, ctx, base, use_weather=True):
    """Next week's matchup-model (+ weather) projection for every player in the league.

    Uses the same project_week() as your own roster, so next week is scored the
    same way for every team. Returns {(name, position): points}.
    """
    from matchup.project_week import project_week

    roster = pd.DataFrame({
        "name": players["name"], "position": players["position"], "pro_team": players["pro_team"],
        "lineup_slot": players["lineup_slot"].fillna("BE"), "eligible_slots": players["eligible_slots"].fillna(""),
        "injury_status": players["injury_status"].fillna(""), "expected_return_this_week": False,
    })
    roster = roster[roster["position"].isin(["QB", "RB", "WR", "TE", "K"])].reset_index(drop=True)
    projection, _ = project_week(season, week, roster=roster, ctx=ctx, base=base,
                                 verbose=False, retrain=False, write_outputs=False)
    if use_weather:
        try:
            from weather.apply_weather import apply_weather_adjustments
            projection = apply_weather_adjustments(projection)
        except Exception:
            pass
    points = pd.to_numeric(projection["pred_median"], errors="coerce")
    return {(n, p): v for n, p, v in zip(projection["name"], projection["position"], points) if pd.notna(v)}


def ros_step(season, week, league=None, ctx=None, base=None, use_weather=True, say=print):
    """Pull every roster, project every remaining week, save the ROS files."""
    snapshot, players = league_data.fetch_snapshot(league=league, verbose=False)
    league_data.save_snapshot(snapshot, players)
    rostered = players[players["fantasy_team_id"] != 0]
    say(f"{len(snapshot['teams'])} teams, {len(rostered)} rostered players, "
        f"{len(players) - len(rostered)} free agents; fantasy season ends week {snapshot['final_week']}")

    next_week = {}
    if ctx is not None and base is not None:
        try:
            next_week = next_week_matchup_points(players, season, week, ctx, base, use_weather)
            say(f"week {week} uses the matchup + weather projections for {len(next_week)} players")
        except Exception as exc:
            say(f"could not run the matchup model on every roster ({exc}); week {week} uses the main model")

    # Your own D/ST and anyone already in final_roster_projection.csv keep their final numbers
    if os.path.exists("final_roster_projection.csv"):
        final = pd.read_csv("final_roster_projection.csv")
        for _, row in final.iterrows():
            value = pd.to_numeric(row.get("pred_median"), errors="coerce")
            if pd.notna(value):
                next_week[(row["name"], str(row["position"]).upper())] = float(value)

    weekly, wide = ros.build_ros(season, week, players, int(snapshot["final_week"]),
                                 snapshot.get("playoff_weeks", []), next_week=next_week, verbose=False)
    ros.save_ros(weekly, wide)
    return snapshot, weekly, wide


def trade_step(snapshot, weekly, playoff_weight=1.0, top_n=6):
    """Build every team's ROS lineup value and search for trades that help you."""
    model = LeagueModel(weekly, snapshot, playoff_weight=playoff_weight)
    ideas = pd.DataFrame()
    if model.my_team_id in model.rosters:
        ideas = model.find_trades(model.my_team_id, top_n=top_n, min_my_gain=3.0, their_tolerance=0.0)
        if not ideas.empty:
            ideas.drop(columns=["send_ids", "get_ids"]).to_csv(
                os.path.join(league_data.OUTPUT_DIR, "trade_ideas.csv"), index=False)
    return model, ideas
