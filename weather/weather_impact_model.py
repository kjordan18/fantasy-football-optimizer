"""
Weather Impact Model
====================

Measures how game-day weather changes fantasy output, by position, and turns
that into multipliers the weekly projection model can use.

Pipeline
--------
1. Load every regular-season game since 2012 from nflverse (via nflreadpy):
   roof type, stadium, kickoff time, and the reported temperature / wind.
2. Attach weather to each game:
     - nflverse's reported temp + wind, plus the play-by-play "weather"
       description ("Snow Temp: 30° F, Wind: N 12 mph") for rain/snow flags
     - (default) Open-Meteo's free historical archive for the actual hourly
       temperature, wind, rain and snowfall at the stadium during the game
       window. This is the same source used for the forecast in step 6, so
       the model trains on the same kind of numbers it is later fed.
3. Load player-weeks (QB/RB/WR/TE/K) scored with YOUR league's rules from
   ../custom_scoring.py, and give each player a "normal" expectation: the
   average of his previous 8 games (never the current one).
4. Fit, per position, how much actual points move away from that baseline
   in each weather condition:

       points = a + b*baseline + b*baseline*(effect_1*cond_1 + ...)

   so each effect reads directly as "% change vs. a mild, calm, dry outdoor
   game". Standard errors are clustered by game, and every effect is shrunk
   toward zero in proportion to its uncertainty, so a condition seen in only
   a handful of games (snow, frigid cold) can't produce a wild number.
5. Same model at the team-game level for points scored, passing yards,
   rushing yards and fantasy points, which shows *why* (e.g. snow moves
   volume from passing to rushing).
6. Forecast mode: pull Open-Meteo's forecast for each game in a given week
   and write per-team, per-position multipliers ready for the optimizer.

Usage
-----
    # From the project folder (one time, or once a season):
    python weather/weather_impact_model.py

    # Every week once the forecast is reasonable (Open-Meteo goes 16 days out):
    python weather/weather_impact_model.py --forecast --season 2026 --week 13

Options
-------
    --no-open-meteo   Skip Open-Meteo and use only nflverse's weather fields
    --start 2012      First season to train on (default 2012)
    --end 2025        Last season to train on (default: last full season)

Outputs (weather/output/)
-------------------------
    game_weather_history.csv       one row per game with all weather fields
    weather_position_factors.csv   multiplier per position x condition
    weather_team_effects.csv       team-level effects (points, pass/rush yards)
    weekly_weather_adjustments.csv (forecast mode) team x position multipliers
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

WEATHER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(WEATHER_DIR)
OUTPUT_DIR = os.path.join(WEATHER_DIR, "output")
CACHE_DIR = os.path.join(WEATHER_DIR, "cache")

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DEFAULT_START_SEASON = 2012
POSITIONS = ["QB", "RB", "WR", "TE", "K"]
BASELINE_WINDOW = 8          # prior games used for a player's "normal" output
MIN_PRIOR_GAMES = 3          # need at least this many prior games for a baseline
MIN_BASELINE_POINTS = 2.0    # drop deep backups whose baseline is near zero
GAME_WINDOW_HOURS = 3        # kickoff through kickoff + 3h for weather averages
LATE_SEASON_WEEK = 13        # control so "cold" isn't just "December"
EARLY_SEASON_WEEK = 3        # control so "hot" isn't just "September, stale baselines"

# Shrinkage prior: we expect most real weather effects to be within about
# +/-10% of normal. Effects measured with a standard error much larger than
# that get pulled toward zero.
PRIOR_EFFECT_SD = 0.10

# Condition definitions. Reference game = outdoors, 45-84°F, wind < 10 mph, dry.
CONDITIONS = [
    ("indoor", "Dome or closed roof"),
    ("hot", "Outdoor, 85°F or warmer"),
    ("cold", "Outdoor, 33-44°F"),
    ("freezing", "Outdoor, 21-32°F"),
    ("frigid", "Outdoor, 20°F or colder"),
    ("wind_10_15", "Outdoor, wind 10-14 mph"),
    ("wind_15_20", "Outdoor, wind 15-19 mph"),
    ("wind_20plus", "Outdoor, wind 20+ mph"),
    ("rain", "Outdoor, rain during the game"),
    ("snow", "Outdoor, snow during the game"),
]
CONDITION_NAMES = [name for name, _ in CONDITIONS]

# Stadium coordinates by nflverse stadium_id (outdoor/retractable venues only;
# fixed domes never need weather). Used for Open-Meteo lookups.
STADIUM_COORDS = {
    "ATL97": (33.7554, -84.4008), "BAL00": (39.2780, -76.6227),
    "BOS00": (42.0909, -71.2643), "BUF00": (42.7738, -78.7870),
    "CAR00": (35.2258, -80.8528), "CHI98": (41.8623, -87.6167),
    "CIN00": (39.0955, -84.5161), "CLE00": (41.5061, -81.6995),
    "DAL00": (32.7473, -97.0945), "DEN00": (39.7439, -105.0201),
    "GNB00": (44.5013, -88.0622), "HOU00": (29.6847, -95.4107),
    "IND00": (39.7601, -86.1639), "JAX00": (30.3239, -81.6373),
    "KAN00": (39.0489, -94.4839), "LAX97": (33.8644, -118.2611),
    "LAX99": (34.0141, -118.2879), "MIA00": (25.9580, -80.2389),
    "MIN98": (44.9765, -93.2246), "NAS00": (36.1665, -86.7713),
    "NYC01": (40.8135, -74.0745), "OAK00": (37.7516, -122.2005),
    "PHI00": (39.9008, -75.1675), "PHO00": (33.5276, -112.2626),
    "PIT00": (40.4468, -80.0158), "SDG00": (32.7831, -117.1196),
    "SEA00": (47.5952, -122.3316), "SFO00": (37.7136, -122.3861),
    "SFO01": (37.4030, -121.9700), "TAM00": (27.9759, -82.5033),
    "WAS00": (38.9078, -76.8645), "LON00": (51.5560, -0.2796),
    "LON01": (51.4560, -0.3415), "LON02": (51.6043, -0.0664),
    "GER00": (48.2188, 11.6247), "FRA00": (50.0686, 8.6455),
    "MEX00": (19.3029, -99.1505), "SAO00": (-23.5453, -46.4742),
}

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = "temperature_2m,wind_speed_10m,precipitation,rain,snowfall"


# --------------------------------------------------------------------------
# 1. GAMES + NFLVERSE WEATHER
# --------------------------------------------------------------------------
def load_schedule(seasons):
    import nflreadpy as nfl

    sched = nfl.load_schedules(seasons).to_pandas()
    return sched[sched["game_type"] == "REG"].reset_index(drop=True)


def fill_roof(sched, reference):
    """Future games often have a blank roof; use the stadium's usual roof."""
    usual = (
        reference.dropna(subset=["roof"])
        .groupby("stadium_id")["roof"]
        .agg(lambda r: r.mode().iloc[0])
    )
    sched = sched.copy()
    missing = sched["roof"].isna()
    sched.loc[missing, "roof"] = sched.loc[missing, "stadium_id"].map(usual)
    # Retractable roofs that are usually "open" in the data are rare; when
    # unknown, treat a retractable stadium as closed (teams close them in bad weather).
    sched["roof"] = sched["roof"].replace({"open": "outdoors"}).fillna("outdoors")
    return sched


def load_pbp_weather_text(seasons):
    """One 'weather' description per game from play-by-play (has rain/snow words)."""
    import nflreadpy as nfl

    frames = []
    for season in seasons:
        try:
            pbp = nfl.load_pbp([season])
        except Exception as exc:  # older/unavailable seasons shouldn't kill the run
            print(f"  play-by-play weather unavailable for {season}: {exc}")
            continue
        cols = [c for c in ("game_id", "weather", "temp", "wind") if c in pbp.columns]
        frames.append(pbp.select(cols).unique(subset=["game_id"]).to_pandas())
    if not frames:
        return pd.DataFrame(columns=["game_id", "weather"])
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"temp": "pbp_temp", "wind": "pbp_wind"})


def parse_weather_text(text):
    """Return (rain, snow, temp_f, wind_mph) parsed from an nflverse weather string."""
    if not isinstance(text, str) or not text.strip():
        return 0, 0, np.nan, np.nan
    lower = text.lower()
    # Only look at the condition words before "Temp:" so "Wind:" etc. can't match.
    condition = lower.split("temp")[0]
    snow = int(any(k in condition for k in ("snow", "flurr", "sleet", "wintry", "blizzard")))
    rain = int(not snow and any(k in condition for k in ("rain", "shower", "drizzle", "storm", "thunder")))
    if "no rain" in condition or "chance" in condition or "possible" in condition:
        rain = snow = 0
    temp = wind = np.nan
    import re

    m = re.search(r"temp:\s*(-?\d+)", lower)
    if m:
        temp = float(m.group(1))
    m = re.search(r"wind:\s*[a-z]*\s*(\d+)\s*mph", lower)
    if m:
        wind = float(m.group(1))
    elif "calm" in lower:
        wind = 0.0
    return rain, snow, temp, wind


# --------------------------------------------------------------------------
# 2. OPEN-METEO
# --------------------------------------------------------------------------
def _fetch_json(url, params, retries=3):
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{url}?{query}", headers={"User-Agent": "fantasy-weather-model/1.0 (python urllib)"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Open-Meteo explains 4xx errors in the response body; show it.
            try:
                body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                body = ""
            if exc.code != 429 and exc.code < 500 or attempt == retries - 1:
                raise RuntimeError(f"HTTP {exc.code} from {url}: {body or exc.reason}") from None
            wait = 10 * (attempt + 1)
            print(f"    Open-Meteo HTTP {exc.code}; retrying in {wait}s")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"could not reach {url}: {exc}") from None
            wait = 5 * (attempt + 1)
            print(f"    Open-Meteo request failed ({exc}); retrying in {wait}s")
            time.sleep(wait)


def check_open_meteo(forecast=True):
    """Quick connectivity test: python weather/weather_impact_model.py --check"""
    url = OPEN_METEO_FORECAST if forecast else OPEN_METEO_ARCHIVE
    params = {"latitude": 42.09, "longitude": -71.26, "hourly": "temperature_2m",
              "temperature_unit": "fahrenheit", "forecast_days": 1}
    if not forecast:
        params = {**{k: v for k, v in params.items() if k != "forecast_days"},
                  "start_date": "2024-12-01", "end_date": "2024-12-01"}
    try:
        payload = _fetch_json(url, params, retries=1)
        temps = payload.get("hourly", {}).get("temperature_2m", [])
        print(f"OK   {url}  ({len(temps)} hourly values, first = {temps[0] if temps else 'n/a'}°F)")
        return True
    except Exception as exc:
        print(f"FAIL {url}\n     {exc}")
        return False


def _hourly_frame(payload):
    hourly = payload.get("hourly", {})
    if not hourly:
        return pd.DataFrame()
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"])
    return frame


def fetch_open_meteo_hourly(stadium_id, start_date, end_date, forecast=False):
    """Hourly weather at a stadium, in US Eastern time (nflverse kickoffs are ET)."""
    lat, lon = STADIUM_COORDS[stadium_id]
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": HOURLY_VARS,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "America/New_York",
    }
    url = OPEN_METEO_FORECAST if forecast else OPEN_METEO_ARCHIVE
    return _hourly_frame(_fetch_json(url, params))


def summarize_game_window(hourly, kickoff):
    """Average temp/wind and total rain/snow from kickoff through the game."""
    window = hourly[
        (hourly["time"] >= kickoff.floor("h"))
        & (hourly["time"] < kickoff.floor("h") + pd.Timedelta(hours=GAME_WINDOW_HOURS + 1))
    ]
    if window.empty or window["temperature_2m"].isna().all():
        return None
    return {
        "om_temp": window["temperature_2m"].mean(),
        "om_wind": window["wind_speed_10m"].mean(),
        "om_precip_in": window["precipitation"].sum(),
        "om_rain_in": window["rain"].sum(),
        "om_snow_in": window["snowfall"].sum(),
    }


def kickoff_times(games):
    gametime = games["gametime"].fillna("13:00").astype(str)
    return pd.to_datetime(games["gameday"].astype(str) + " " + gametime, errors="coerce")


def attach_open_meteo(games, forecast=False):
    """Add om_* columns for outdoor games, cached on disk for history runs."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, "open_meteo_games.csv")
    cache = pd.DataFrame()
    if not forecast and os.path.exists(cache_path):
        cache = pd.read_csv(cache_path)

    games = games.copy()
    games["kickoff"] = kickoff_times(games)
    need = games[
        (games["roof"] == "outdoors")
        & games["stadium_id"].isin(STADIUM_COORDS)
        & games["kickoff"].notna()
    ]
    if not cache.empty:
        need = need[~need["game_id"].isin(cache["game_id"])]

    rows = []
    failures = 0
    for stadium_id, group in need.groupby("stadium_id"):
        start = group["kickoff"].min().strftime("%Y-%m-%d")
        end = (group["kickoff"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        print(f"  Open-Meteo {'forecast' if forecast else 'history'}: {stadium_id} "
              f"({len(group)} games, {start} to {end})")
        try:
            hourly = fetch_open_meteo_hourly(stadium_id, start, end, forecast=forecast)
        except Exception as exc:
            print(f"    skipped {stadium_id}: {exc}")
            failures += 1
            if failures >= 3 and not rows:
                print("  Open-Meteo is failing for every stadium; stopping. Run with --check to test the "
                      "connection. Games without weather keep a 1.0 multiplier.")
                break
            continue
        if hourly.empty:
            continue
        for _, game in group.iterrows():
            summary = summarize_game_window(hourly, game["kickoff"])
            if summary:
                rows.append({"game_id": game["game_id"], **summary})
        time.sleep(0.5)  # be polite to the free API

    fetched = pd.DataFrame(rows)
    if not forecast and not fetched.empty:
        cache = pd.concat([cache, fetched], ignore_index=True)
        cache.to_csv(cache_path, index=False)
    combined = fetched if forecast else cache
    if combined.empty:
        return games.drop(columns=["kickoff"])
    return games.drop(columns=["kickoff"]).merge(combined, on="game_id", how="left")


# --------------------------------------------------------------------------
# 3. RESOLVE ONE SET OF WEATHER FIELDS PER GAME
# --------------------------------------------------------------------------
def resolve_game_weather(games):
    """
    Final temp / wind / rain / snow per game.
    Open-Meteo values win when present (they match what the forecast gives us);
    otherwise use nflverse's reported values and the weather description.
    """
    g = games.copy()
    parsed = g.get("weather", pd.Series(index=g.index, dtype=object)).apply(parse_weather_text)
    g["text_rain"] = [p[0] for p in parsed]
    g["text_snow"] = [p[1] for p in parsed]
    text_temp = pd.Series([p[2] for p in parsed], index=g.index)
    text_wind = pd.Series([p[3] for p in parsed], index=g.index)

    nfl_temp = g["temp"].combine_first(g.get("pbp_temp", pd.Series(index=g.index))).combine_first(text_temp)
    nfl_wind = g["wind"].combine_first(g.get("pbp_wind", pd.Series(index=g.index))).combine_first(text_wind)

    for col in ("om_temp", "om_wind", "om_precip_in", "om_rain_in", "om_snow_in"):
        if col not in g.columns:
            g[col] = np.nan

    g["temp_f"] = g["om_temp"].combine_first(nfl_temp)
    g["wind_mph"] = g["om_wind"].combine_first(nfl_wind)
    om_snow = (g["om_snow_in"] >= 0.1) | ((g["om_snow_in"] > 0) & (g["om_temp"] <= 34))
    om_rain = (g["om_rain_in"] >= 0.04) & ~om_snow
    g["snow"] = ((g["text_snow"] == 1) | om_snow.fillna(False)).astype(int)
    g["rain"] = (((g["text_rain"] == 1) | om_rain.fillna(False)) & (g["snow"] == 0)).astype(int)
    g["weather_source"] = np.where(g["om_temp"].notna(), "open_meteo", np.where(nfl_temp.notna(), "nflverse", "none"))

    indoor = g["roof"].isin(["dome", "closed"])
    g.loc[indoor, ["rain", "snow"]] = 0
    return add_condition_flags(g)


def add_condition_flags(g):
    """Turn temp/wind/precip into the binary condition columns used by the model."""
    g = g.copy()
    indoor = g["roof"].isin(["dome", "closed"])
    out = ~indoor
    t, w = g["temp_f"], g["wind_mph"]
    g["indoor"] = indoor.astype(int)
    g["hot"] = (out & (t >= 85)).astype(int)
    g["cold"] = (out & (t > 32) & (t < 45)).astype(int)
    g["freezing"] = (out & (t > 20) & (t <= 32)).astype(int)
    g["frigid"] = (out & (t <= 20)).astype(int)
    g["wind_10_15"] = (out & (w >= 10) & (w < 15)).astype(int)
    g["wind_15_20"] = (out & (w >= 15) & (w < 20)).astype(int)
    g["wind_20plus"] = (out & (w >= 20)).astype(int)
    g["rain"] = (out & (g["rain"] == 1)).astype(int)
    g["snow"] = (out & (g["snow"] == 1)).astype(int)
    # Outdoor games with no temperature/wind at all can't be classified; mark them.
    g["weather_known"] = (indoor | t.notna()).astype(int)
    return g


def build_game_weather(seasons, use_open_meteo=True):
    print("Loading schedules...")
    sched = load_schedule(seasons)
    sched = fill_roof(sched, sched)
    print("Loading play-by-play weather descriptions...")
    text = load_pbp_weather_text(seasons)
    games = sched.merge(text, on="game_id", how="left")
    if use_open_meteo:
        print("Fetching historical stadium weather from Open-Meteo (cached after first run)...")
        games = attach_open_meteo(games)
    return resolve_game_weather(games)


# --------------------------------------------------------------------------
# 4. PLAYER-WEEKS WITH LEAGUE SCORING + BASELINES
# --------------------------------------------------------------------------
def load_scored_player_weeks(seasons):
    import nflreadpy as nfl

    print("Loading player stats...")
    df = nfl.load_player_stats(seasons).to_pandas()
    df = df[(df["season_type"] == "REG") & df["position"].isin(POSITIONS)].copy()

    config_path = os.path.join(PROJECT_DIR, "league_config.json")
    if os.path.exists(config_path):
        sys.path.insert(0, PROJECT_DIR)
        from custom_scoring import compute_points, load_league_scoring_rules

        rules = load_league_scoring_rules(config_path)
        numeric = df.select_dtypes(include="number").fillna(0)
        print(f"Scoring {len(df):,} player-weeks with your league rules...")
        df["points"] = [compute_points(row, rules) for row in numeric.to_dict("records")]
        scoring = "league_points"
    else:
        df["points"] = df["fantasy_points_ppr"]
        scoring = "fantasy_points_ppr"
    print(f"  scoring: {scoring}")
    return df.reset_index(drop=True)


def add_baseline(df, group_col, value_col, out_col):
    """Mean of the previous BASELINE_WINDOW games for each group (no leakage)."""
    df = df.sort_values([group_col, "season", "week"]).copy()
    grouped = df.groupby(group_col)[value_col]
    df[out_col] = grouped.transform(
        lambda s: s.shift(1).rolling(BASELINE_WINDOW, min_periods=MIN_PRIOR_GAMES).mean()
    )
    return df


# --------------------------------------------------------------------------
# 5. MODEL
# --------------------------------------------------------------------------
def fit_multiplier_model(data, outcome, baseline, cluster):
    """
    OLS of outcome on baseline, baseline x early/late season, and baseline x
    each weather condition, with game-clustered standard errors.

    Each condition's effect is reported as the % change in expected output for
    a typical player (average baseline) in a mid-season game, which keeps the
    numbers honest for noisy positions like K where baselines are weakly
    predictive. Returns one row per condition with the % effect, CI, and a
    multiplier shrunk toward 1.0 in proportion to its uncertainty.
    """
    data = data.dropna(subset=[outcome, baseline]).copy()
    base = data[baseline].to_numpy(float)
    early = (data["week"] <= EARLY_SEASON_WEEK).to_numpy(float)
    late = (data["week"] >= LATE_SEASON_WEEK).to_numpy(float)
    conds = [c for c in CONDITION_NAMES if data[c].sum() > 0]
    n_controls = 4

    X = np.column_stack(
        [np.ones(len(data)), base, base * early, base * late]
        + [base * data[c].to_numpy(float) for c in conds]
    )
    y = data[outcome].to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

    # Cluster-robust (by game) sandwich covariance
    scores = pd.DataFrame(X * resid[:, None]).groupby(data[cluster].to_numpy()).sum().to_numpy()
    n, k, n_clusters = len(y), X.shape[1], scores.shape[0]
    adj = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k)) if n_clusters > 1 else 1.0
    cov = adj * XtX_inv @ (scores.T @ scores) @ XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))

    mean_base = base.mean()
    reference = beta[0] + beta[1] * mean_base  # typical player, mid-season, neutral weather
    rows = []
    for i, cond in enumerate(conds):
        j = n_controls + i
        effect = beta[j] * mean_base / reference
        effect_se = se[j] * mean_base / reference
        weight = PRIOR_EFFECT_SD ** 2 / (PRIOR_EFFECT_SD ** 2 + effect_se ** 2)
        mask = data[cond] == 1
        z = effect / effect_se if effect_se > 0 else np.nan
        rows.append({
            "condition": cond,
            "n_obs": int(mask.sum()),
            "n_games": int(data.loc[mask, cluster].nunique()),
            "avg_actual": data.loc[mask, outcome].mean(),
            "avg_baseline": data.loc[mask, baseline].mean(),
            "effect_pct": 100 * effect,
            "ci_low_pct": 100 * (effect - 1.96 * effect_se),
            "ci_high_pct": 100 * (effect + 1.96 * effect_se),
            "z_score": z,
            "significant_95": bool(abs(z) >= 1.96) if np.isfinite(z) else False,
            "shrink_weight": weight,
            "multiplier": 1 + weight * effect,
        })
    return pd.DataFrame(rows)


def fit_position_factors(players, games):
    cols = ["game_id", "week"] + CONDITION_NAMES + ["weather_known"]
    merged = players.merge(games[cols].drop(columns=["week"]), on="game_id", how="inner")
    merged = merged[(merged["weather_known"] == 1) & (merged["baseline"] >= MIN_BASELINE_POINTS)]

    out = []
    for pos in POSITIONS:
        sub = merged[merged["position"] == pos]
        if len(sub) < 500:
            continue
        res = fit_multiplier_model(sub, "points", "baseline", "game_id")
        res.insert(0, "position", pos)
        out.append(res)
        print(f"  {pos}: {len(sub):,} player-weeks")
    return pd.concat(out, ignore_index=True)


def build_team_games(players, games):
    """Team-game totals (points scored from the schedule, yards from player stats)."""
    sched_rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        part = games[["game_id", "season", "week", f"{side}_team", f"{side}_score"]].copy()
        part.columns = ["game_id", "season", "week", "team", "team_points"]
        sched_rows.append(part)
    teams = pd.concat(sched_rows, ignore_index=True).dropna(subset=["team_points"])

    agg = players.groupby(["game_id", "team"], as_index=False).agg(
        passing_yards=("passing_yards", "sum"),
        rushing_yards=("rushing_yards", "sum"),
        fantasy_points=("points", "sum"),
    )
    teams = teams.merge(agg, on=["game_id", "team"], how="left")
    teams["team_key"] = teams["team"]
    return teams.merge(games[["game_id"] + CONDITION_NAMES + ["weather_known"]], on="game_id")


def fit_team_effects(team_games):
    out = []
    for outcome in ("team_points", "passing_yards", "rushing_yards", "fantasy_points"):
        df = add_baseline(team_games, "team_key", outcome, "baseline")
        df = df[df["weather_known"] == 1]
        res = fit_multiplier_model(df, outcome, "baseline", "game_id")
        res.insert(0, "outcome", outcome)
        out.append(res)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------
# 6. FORECAST -> PER-TEAM MULTIPLIERS
# --------------------------------------------------------------------------
def combine_multipliers(row, factors, position):
    """Combine active conditions additively: 1 + sum(multiplier_k - 1)."""
    table = factors[factors["position"] == position].set_index("condition")["multiplier"]
    total = 1.0
    for cond in CONDITION_NAMES:
        if row.get(cond, 0) == 1 and cond in table.index:
            total += table[cond] - 1
    return round(total, 4)


def describe_conditions(row):
    active = [c for c in CONDITION_NAMES if row.get(c, 0) == 1]
    return "|".join(active) if active else "neutral"


def forecast_week(season, week, history_seasons):
    factors_path = os.path.join(OUTPUT_DIR, "weather_position_factors.csv")
    team_path = os.path.join(OUTPUT_DIR, "weather_team_effects.csv")
    if not os.path.exists(factors_path):
        sys.exit("Run the training step first (python weather/weather_impact_model.py).")
    factors = pd.read_csv(factors_path)
    team_effects = pd.read_csv(team_path) if os.path.exists(team_path) else pd.DataFrame()

    sched = load_schedule([season])
    reference = load_schedule(history_seasons[-4:] + [season])
    games = sched[sched["week"] == week]
    if games.empty:
        sys.exit(f"No regular-season games found for {season} week {week}.")
    games = fill_roof(games, reference)

    print(f"Fetching Open-Meteo forecast for {season} week {week}...")
    games = attach_open_meteo(games, forecast=True)
    if "om_temp" not in games.columns:
        games["om_temp"] = np.nan
    games["weather"] = np.nan
    games = resolve_game_weather(games)

    def team_effect(outcome):
        if team_effects.empty:
            return pd.Series(dtype=float)
        return team_effects[team_effects["outcome"] == outcome].set_index("condition")["multiplier"]

    def game_mult(g, table):
        return round(1.0 + sum(table[c] - 1 for c in CONDITION_NAMES if g[c] == 1 and c in table.index), 4)

    team_points = team_effect("team_points")
    pass_yards = team_effect("passing_yards")
    rush_yards = team_effect("rushing_yards")

    rows = []
    for _, g in games.iterrows():
        pts_mult = 1.0 + sum(
            team_points[c] - 1 for c in CONDITION_NAMES if g[c] == 1 and c in team_points.index
        )
        for team, opp, home in ((g["home_team"], g["away_team"], 1), (g["away_team"], g["home_team"], 0)):
            row = {
                "season": season, "week": week, "game_id": g["game_id"],
                "team": team, "opponent_team": opp, "is_home": home,
                "kickoff_et": f"{g['gameday']} {g['gametime']}",
                "roof": g["roof"],
                "temp_f": round(g["temp_f"], 1) if pd.notna(g["temp_f"]) else np.nan,
                "wind_mph": round(g["wind_mph"], 1) if pd.notna(g["wind_mph"]) else np.nan,
                "precip_in": g.get("om_precip_in", np.nan),
                "snow_in": g.get("om_snow_in", np.nan),
                "conditions": describe_conditions(g),
                "forecast_available": int(g["weather_known"] == 1),
            }
            for pos in POSITIONS:
                row[f"{pos}_mult"] = combine_multipliers(g, factors, pos) if g["weather_known"] == 1 else 1.0
            # Expected change in points scored by each offense in this game.
            # (Lower = good for both D/STs; not applied to D/ST automatically.)
            row["team_points_mult"] = round(pts_mult, 4)
            # Per-scoring-channel multipliers used by apply_weather.py:
            # passing/receiving channels scale with passing yards, rushing
            # channels with rushing yards, touchdowns with points scored.
            known = g["weather_known"] == 1
            row["pass_yds_mult"] = game_mult(g, pass_yards) if known else 1.0
            row["rush_yds_mult"] = game_mult(g, rush_yards) if known else 1.0
            rows.append(row)

    out = pd.DataFrame(rows)
    path = os.path.join(OUTPUT_DIR, "weekly_weather_adjustments.csv")
    out.to_csv(path, index=False)
    print(f"Saved {path}")
    flagged = out[out["conditions"] != "neutral"].drop_duplicates("game_id")
    if not flagged.empty:
        print("\nGames with notable weather:")
        print(flagged[["game_id", "temp_f", "wind_mph", "precip_in", "snow_in", "conditions"]].to_string(index=False))
    missing = out[out["forecast_available"] == 0].drop_duplicates("game_id")
    if not missing.empty:
        print(f"\nNo forecast yet for {len(missing)} outdoor game(s); they keep a 1.0 multiplier: "
              + ", ".join(missing["game_id"]))
    return out


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def last_full_season(today=None):
    today = today or pd.Timestamp.today()
    # A season is complete after its Super Bowl in February.
    return today.year - 1 if today.month >= 3 else today.year - 2


def train(start, end, use_open_meteo):
    seasons = list(range(start, end + 1))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    games = build_game_weather(seasons, use_open_meteo)
    games.to_csv(os.path.join(OUTPUT_DIR, "game_weather_history.csv"), index=False)
    known = games["weather_known"].mean()
    print(f"  {len(games):,} games, weather known for {known:.0%}; "
          f"{games['snow'].sum()} snow games, {games['rain'].sum()} rain games")

    players = load_scored_player_weeks(seasons)
    players = add_baseline(players, "player_id", "points", "baseline")

    print("Fitting per-position weather factors...")
    factors = fit_position_factors(players, games)
    descriptions = dict(CONDITIONS)
    factors.insert(2, "description", factors["condition"].map(descriptions))
    factors = factors.round(4)
    factors.to_csv(os.path.join(OUTPUT_DIR, "weather_position_factors.csv"), index=False)

    print("Fitting team-level effects...")
    team_effects = fit_team_effects(build_team_games(players, games)).round(4)
    team_effects.to_csv(os.path.join(OUTPUT_DIR, "weather_team_effects.csv"), index=False)

    pivot = factors.pivot(index="condition", columns="position", values="multiplier")
    pivot = pivot.reindex([c for c in CONDITION_NAMES if c in pivot.index])[[p for p in POSITIONS if p in pivot.columns]]
    print("\nWeather multipliers (shrunk) vs. a mild, calm, dry outdoor game:")
    print(pivot.round(3).to_string())
    print("\nTeam-level effects (% change, raw):")
    print(team_effects.pivot(index="condition", columns="outcome", values="effect_pct").round(1).to_string())
    print(f"\nSaved outputs to {OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=int, default=DEFAULT_START_SEASON)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--no-open-meteo", action="store_true")
    parser.add_argument("--forecast", action="store_true", help="write multipliers for an upcoming week")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--check", action="store_true", help="test the Open-Meteo connection and exit")
    args = parser.parse_args()

    if args.check:
        ok = check_open_meteo(forecast=True) & check_open_meteo(forecast=False)
        sys.exit(0 if ok else 1)

    end = args.end or last_full_season()
    if args.forecast:
        if args.week is None:
            sys.exit("--forecast needs --week (and optionally --season).")
        season = args.season or end + 1
        forecast_week(season, args.week, list(range(args.start, end + 1)))
    else:
        train(args.start, end, not args.no_open_meteo)


if __name__ == "__main__":
    main()
