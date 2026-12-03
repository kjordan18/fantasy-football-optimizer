# Weather Impact Model

Estimates how game-day weather changes fantasy output by position, then
turns the forecast for an upcoming week into per-team, per-position
multipliers for the lineup optimizer.

## Run it

From the main project folder:

```bash
# 1. Train on 2012 to last season (first run ~5-10 min, mostly Open-Meteo downloads; cached after)
python weather/weather_impact_model.py

# 2. Each week (Open-Meteo forecasts go 16 days out)
python weather/weather_impact_model.py --forecast --season 2026 --week 13

# 3. Apply to your roster and re-optimize (after weekly_projection_model.py has run)
python weather/apply_weather.py
```

No new packages are needed. Open-Meteo is free and needs no API key. If it's
unreachable, add `--no-open-meteo` to step 1 to train only on nflverse's
reported temperature, wind and weather descriptions.

## Data

- **Games:** nflverse schedules (roof, stadium, kickoff, reported temp/wind)
  plus the play-by-play `weather` text ("Light Snow Temp: 33° F...") for
  rain/snow flags.
- **Measured weather:** Open-Meteo historical archive, hourly temperature,
  wind, rain and snowfall at the stadium from kickoff through the next 3
  hours. Training uses the same source as the weekly forecast, so the model
  learns from the same kind of numbers it's fed later.
- **Fantasy points:** nflverse weekly stats scored with your league's rules
  via `../custom_scoring.py`.

## Model

Each player's expected output is the average of his previous 8 games. Per
position, the model measures how far actual points land from that
expectation in each condition, relative to a mild (45-84°F), calm
(under 10 mph), dry outdoor game. It controls for early season (weeks 1-3)
and late season (week 13+) so "hot" and "cold" don't just mean September and
December.

Conditions: `indoor`, `hot` (85°F+), `cold` (33-44°F), `freezing` (21-32°F),
`frigid` (20°F or colder), `wind_10_15`, `wind_15_20`, `wind_20plus`, `rain`,
`snow`.

Standard errors are clustered by game. Each effect is shrunk toward zero in
proportion to its uncertainty. That's why snow (about 35 games since 2012)
moves projections much less than its raw effect would suggest. When several
conditions apply, their effects add up (for example, cold plus 15 mph wind).

## Outputs (`weather/output/`)

| File | What's in it |
|---|---|
| `weather_position_factors.csv` | Position x condition: raw % effect, 95% CI, z-score, sample size, shrunk `multiplier` |
| `weather_team_effects.csv` | Same model for team points, passing yards, rushing yards, fantasy points |
| `game_weather_history.csv` | Every game with its resolved weather and condition flags (usable as model features) |
| `weekly_weather_adjustments.csv` | Forecast mode: one row per team with `QB_mult` ... `K_mult`, `team_points_mult` |
| `roster_projection_weather.csv`, `optimized_lineup_weather.csv` | From `apply_weather.py` |

## Hooking into weekly_projection_model.py (optional)

`apply_weather.py` works on its own and leaves the existing files alone. To
make weather part of every run, add these two lines in `main()` right after
`roster_projection = project_roster_components(...)`:

```python
from weather.apply_weather import apply_weather_adjustments
roster_projection = apply_weather_adjustments(roster_projection)
```

A deeper option is to join `game_weather_history.csv` on `game_id` and add
the condition flags as features to the per-position models.

## Caveats

- The Vegas total already includes weather. If you later add implied team
  totals as a feature, drop or shrink these multipliers to avoid counting
  weather twice.
- D/ST isn't adjusted automatically. `team_points_mult` shows how much
  scoring the weather should suppress.
- Unknown retractable-roof status is treated as closed.
