"""
Apply weather multipliers to the optimizer's projections
=========================================================

Reads weather/output/weekly_weather_adjustments.csv (made by
`weather_impact_model.py --forecast`) and adjusts each player's projection.

Per scoring channel when it can: if the projection has pred_<channel>
columns (the per-category model writes them) and the forecast has
pass_yds_mult / rush_yds_mult / team_points_mult, then
  passing yards, receptions, receiving yards  x pass_yds_mult
  rushing yards                               x rush_yds_mult
  passing / rushing / receiving TDs, 2-pt     x team_points_mult
  field goals, extra points (kickers)         x K_mult
  interceptions, fumbles, yardage bonuses     unchanged
and the total is re-summed. Otherwise it falls back to scaling the whole
projection by the team x position multiplier (QB_mult, WR_mult, ...).
weather_mult is the resulting overall change, and floor / ceiling are scaled
by the same ratio.

Standalone (does not change any existing file):

    python weather/apply_weather.py

  -> weather/output/roster_projection_weather.csv
  -> weather/output/optimized_lineup_weather.csv   (lineup re-optimized)

From weekly_projection_model.py (optional two-line hookup, right after
`roster_projection = project_roster_components(...)` in main()):

    from weather.apply_weather import apply_weather_adjustments
    roster_projection = apply_weather_adjustments(roster_projection)

D/ST projections are left unchanged; the forecast file's team_points_mult
column shows how much scoring the weather is expected to suppress if you
want to factor that in by hand.
"""

import os
import sys

import pandas as pd

WEATHER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(WEATHER_DIR)
DEFAULT_ADJUSTMENTS = os.path.join(WEATHER_DIR, "output", "weekly_weather_adjustments.csv")
ADJUSTED_COLUMNS = ("pred_median", "pred_floor", "pred_ceiling", "predicted_points", "pred_baseline")
POSITIONS = ("QB", "RB", "WR", "TE", "K")

# scoring channel -> forecast column that scales it
CHANNEL_MULTIPLIERS = {
    "passing_yards_points": "pass_yds_mult",
    "reception_points": "pass_yds_mult",
    "receiving_yards_points": "pass_yds_mult",
    "rushing_yards_points": "rush_yds_mult",
    "passing_td_points": "team_points_mult",
    "rushing_td_points": "team_points_mult",
    "receiving_td_points": "team_points_mult",
    "two_point_points": "team_points_mult",
    "field_goal_points": "K_mult",
    "extra_point_points": "K_mult",
}


def apply_weather_adjustments(
    projection,
    adjustments_path=DEFAULT_ADJUSTMENTS,
    team_col="nfl_team",
    position_col="position",
    columns=ADJUSTED_COLUMNS,
):
    """
    Return a copy of `projection` with weather-scaled point columns.

    Adds weather_mult and weather_conditions, and keeps each original value
    as <column>_pre_weather so you can see the change.
    """
    if not os.path.exists(adjustments_path):
        print(f"No weather adjustments at {adjustments_path}; projections unchanged.")
        return projection

    adj = pd.read_csv(adjustments_path)
    long = adj.melt(
        id_vars=["team", "conditions", "temp_f", "wind_mph"],
        value_vars=[f"{p}_mult" for p in POSITIONS if f"{p}_mult" in adj.columns],
        var_name="position_key",
        value_name="weather_mult",
    )
    long["position_key"] = long["position_key"].str.replace("_mult", "", regex=False)
    long = long.rename(columns={"conditions": "weather_conditions",
                                "temp_f": "forecast_temp_f", "wind_mph": "forecast_wind_mph"})

    out = projection.copy()
    out["_team_key"] = out[team_col].astype(str).str.upper()
    out["_pos_key"] = out[position_col].astype(str).str.upper()
    out = out.merge(
        long, left_on=["_team_key", "_pos_key"], right_on=["team", "position_key"], how="left"
    ).drop(columns=["team", "position_key", "_pos_key"])
    out["weather_mult"] = out["weather_mult"].fillna(1.0)

    # ---- per-channel adjustment where possible
    team_mults = [c for c in ("pass_yds_mult", "rush_yds_mult", "team_points_mult", "K_mult") if c in adj.columns]
    channel_cols = [c for c in (f"pred_{ch}" for ch in CHANNEL_MULTIPLIERS) if c in out.columns]
    per_channel = {"pass_yds_mult", "rush_yds_mult", "team_points_mult"}.issubset(team_mults) and channel_cols
    out["weather_method"] = "position"
    if per_channel:
        team_table = adj.drop_duplicates("team").set_index("team")[team_mults]
        median = pd.to_numeric(out.get("pred_median"), errors="coerce")
        adjusted_total = median.copy()
        has_channels = out[channel_cols].notna().any(axis=1) & median.notna() & (median != 0)
        for col in channel_cols:
            mult_col = CHANNEL_MULTIPLIERS[col[len("pred_"):]]
            if mult_col not in team_table.columns:
                continue
            mult = out["_team_key"].map(team_table[mult_col]).fillna(1.0)
            original = pd.to_numeric(out[col], errors="coerce")
            values = original.fillna(0.0)
            out[f"{col}_pre_weather"] = original
            adjusted = values * mult
            write = has_channels & original.notna()   # leave channels a position doesn't use blank
            out.loc[write, col] = adjusted[write].round(3)
            adjusted_total = adjusted_total + (adjusted - values).where(has_channels, 0.0)
        ratio = (adjusted_total / median).where(has_channels)
        out.loc[has_channels, "weather_mult"] = ratio[has_channels].round(4)
        out.loc[has_channels, "weather_method"] = "per channel"
    out = out.drop(columns=["_team_key"])

    for col in columns:
        if col in out.columns:
            values = pd.to_numeric(out[col], errors="coerce")
            out[f"{col}_pre_weather"] = values
            out[col] = (values * out["weather_mult"]).round(2)
    return out


def main():
    sys.path.insert(0, PROJECT_DIR)
    roster_path = os.path.join(PROJECT_DIR, "roster_projection.csv")
    if not os.path.exists(roster_path):
        sys.exit("roster_projection.csv not found; run weekly_projection_model.py first.")

    roster = pd.read_csv(roster_path)
    adjusted = apply_weather_adjustments(roster)
    out_dir = os.path.join(WEATHER_DIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    adjusted.to_csv(os.path.join(out_dir, "roster_projection_weather.csv"), index=False)

    if "weather_mult" in adjusted.columns:
        changed = adjusted[adjusted["weather_mult"].round(3) != 1.0]
        if not changed.empty:
            print("Weather-adjusted players:")
            cols = ["name", "position", "nfl_team", "weather_conditions", "weather_mult",
                    "pred_median_pre_weather", "pred_median"]
            print(changed[[c for c in cols if c in changed.columns]]
                  .sort_values("weather_mult").to_string(index=False))

    try:
        from weekly_projection_model import optimize_lineup

        lineup = optimize_lineup(adjusted)
        lineup.to_csv(os.path.join(out_dir, "optimized_lineup_weather.csv"), index=False)
        print("\nWeather-adjusted lineup:")
        print(lineup[["optimized_slot", "name", "position", "nfl_team", "pred_median"]].to_string(index=False))
    except Exception as exc:
        print(f"Could not re-optimize lineup: {exc}")
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()
