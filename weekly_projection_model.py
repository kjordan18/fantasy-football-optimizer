"""
Weekly Fantasy Points Projection Model
========================================

Predicts a player's fantasy points for a given week using their recent form
(rolling averages) and matchup strength (opponent defense vs. position).

Pipeline:
  1. Pull historical weekly stats from nflverse (via nflreadpy)
  2. Engineer lagged/rolling features (no data leakage - only uses PAST games)
  3. Train one model per scoring channel (passing yards, receiving TDs,
     D/ST sacks, ...) and sum the channels into a total projection
  4. Backtest on a held-out season vs. a naive baseline
  5. Project your roster, pick the best lineup, rank waiver pickups and
     rank every team in the league

Speed: trained models are cached
--------------------------------
Training and backtesting are the slow part, so they only run when the saved
models in `model_cache/` are missing, more than MODEL_MAX_AGE_DAYS (7) days
old, or your league's scoring rules changed. Every other run loads the saved
models, downloads only the current season's stats, and goes straight to the
weekly projections.

Usage:
    pip install -r requirements.txt
    python weekly_projection_model.py              # fast run (uses cached models)
    python weekly_projection_model.py --retrain    # force a full train + backtest
    python weekly_projection_model.py --week 14    # project a specific week

Edit the CONFIG block below to change seasons, positions, or scoring format.
"""

import argparse
import hashlib
import json
import os
import pickle
import re
import time
import warnings
from datetime import datetime, timedelta

# Silence joblib/loky's "Could not find the number of physical cores" warning
# on Windows. Must be set before sklearn/joblib are imported.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
TRAIN_SEASONS = list(range(2018, 2024))   # 2018-2023 to train
VAL_SEASON = 2024                          # 2024 to validate/tune
TEST_SEASON = 2025                         # 2025 held out as the real test
PROJECTED_SEASON = 2026
PROJECTED_WEEK = None                      # None = detect the upcoming NFL week automatically
POSITIONS = ["QB", "RB", "WR", "TE", "K"]
SCORING = "league_points"                    # use the league's custom ESPN rules
                                            # below; falls back to PPR if no league config
ROLLING_WINDOWS = [3, 6]                   # games of trailing form to use
MIN_GAMES_PLAYED = 3                       # skip players with too little history

CACHE_DIR = "model_cache"                  # saved models + historical data live here
MODEL_MAX_AGE_DAYS = 7                     # retrain when the saved models are older than this
MODEL_VERSION = 3                          # bump to force a retrain after code changes
WAIVER_PER_POSITION = 3                    # waiver suggestions kept per position

# ESPN injury statuses that mean the player will not play this week
INACTIVE_STATUSES = {"OUT", "INJURY_RESERVE", "IR", "SUSPENSION", "SUSPENDED"}

# ESPN team abbreviations that differ from nflverse's
ESPN_TO_NFLVERSE_TEAM = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX", "OAK": "LV", "SD": "LAC"}
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def load_league_config():
    try:
        with open("league_config.json") as config_file:
            return json.load(config_file)
    except FileNotFoundError:
        return {}


def nflverse_team(espn_team):
    team = str(espn_team or "").strip().upper()
    return ESPN_TO_NFLVERSE_TEAM.get(team, team)


# --------------------------------------------------------------------------
# 1. LOAD DATA (historical seasons are cached locally)
# --------------------------------------------------------------------------
def load_weekly_data(seasons):
    """Pull weekly player stats from nflverse via nflreadpy."""
    import nflreadpy as nfl

    df = nfl.load_player_stats(seasons).to_pandas()  # nflreadpy returns Polars; convert to pandas
    # Keep regular-season fantasy positions; D/ST units are built from play-by-play.
    df = df[df["position"].isin(POSITIONS)]
    df = df[df["season_type"] == "REG"]
    # nflverse's player_name is abbreviated ("J.Love"); ESPN uses full names
    # ("Jordan Love"). Match on the full display name instead.
    if "player_display_name" in df.columns:
        df["player_short_name"] = df["player_name"]
        df["player_name"] = df["player_display_name"].fillna(df["player_name"])
    return df.reset_index(drop=True)


def load_player_stats_cached(seasons, current_season, refresh_history):
    """Past seasons come from a local cache; the current season is always fresh."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    history_path = os.path.join(CACHE_DIR, "player_stats_history.pkl")
    past_seasons = [season for season in seasons if season < current_season]

    history = None
    if not refresh_history and os.path.exists(history_path):
        history = pd.read_pickle(history_path)
        if sorted(history["season"].unique().tolist()) != sorted(past_seasons):
            history = None
    if history is None:
        log(f"Downloading historical player stats for {past_seasons[0]}-{past_seasons[-1]}...")
        history = load_weekly_data(past_seasons)
        history.to_pickle(history_path)

    if current_season in seasons:
        log(f"Downloading current {current_season} player stats...")
        current = load_weekly_data([current_season])
        return pd.concat([history, current], ignore_index=True)
    return history


# --------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------------------------------
def grouped_lagged_rolling(df, group_column, columns, windows):
    """Vectorized shift(1)+rolling mean per group (no leakage of the current week)."""
    shifted = df.groupby(group_column, sort=False)[columns].shift(1)
    shifted[group_column] = df[group_column]
    features = {}
    for window in windows:
        rolled = (
            shifted.groupby(group_column, sort=False)[columns]
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(df.index)
        )
        for column in columns:
            features[(column, window)] = rolled[column]
    return features


def add_rolling_features(df):
    """
    For each player, compute rolling averages of usage/production using only
    PRIOR games (shift(1) before rolling so the current week's own stats
    never leak into that week's features).
    """
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    feature_cols = [
        SCORING, "targets", "receptions", "carries",
        "passing_yards", "rushing_yards", "receiving_yards",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    rolled = grouped_lagged_rolling(df, "player_id", feature_cols, ROLLING_WINDOWS)
    new_columns = {
        f"{column}_avg{window}": values for (column, window), values in rolled.items()
    }
    df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)

    # Games played so far (prior weeks only) - helps the model discount
    # small-sample rolling averages early in the year
    df["games_played_prior"] = df.groupby("player_id").cumcount()
    return df


def add_opponent_defense_strength(df):
    """
    For each team-position-week, compute how many fantasy points that
    defense has allowed to the position on average this season so far
    (shifted so we never use the current week's result).
    """
    df = df.sort_values(["opponent_team", "position", "season", "week"]).copy()

    def_allowed = (
        df.groupby(["opponent_team", "position", "season", "week"])[SCORING]
        .sum()
        .reset_index()
        .rename(columns={SCORING: "points_allowed_week", "opponent_team": "_def_team"})
    )
    def_allowed = def_allowed.sort_values(["_def_team", "position", "season", "week"])
    def_allowed["def_points_allowed_avg"] = (
        def_allowed.groupby(["_def_team", "position"])["points_allowed_week"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )

    df = df.merge(
        def_allowed[["_def_team", "position", "season", "week", "def_points_allowed_avg"]],
        left_on=["opponent_team", "position", "season", "week"],
        right_on=["_def_team", "position", "season", "week"],
        how="left",
    ).drop(columns=["_def_team"])

    return df


def build_features(df):
    df = add_rolling_features(df)
    df = add_opponent_defense_strength(df)
    df = df[df["games_played_prior"] >= MIN_GAMES_PLAYED]
    return df


# --------------------------------------------------------------------------
# 3. TRAIN MODELS
# --------------------------------------------------------------------------
def get_feature_columns(df):
    return [c for c in df.columns if c.endswith(("_avg3", "_avg6")) or c == "def_points_allowed_avg"] + [
        "games_played_prior"
    ]


PLAYER_COMPONENTS = [
    "passing_yards_points", "passing_td_points", "interception_points",
    "rushing_yards_points", "rushing_td_points", "reception_points",
    "receiving_yards_points", "receiving_td_points", "yardage_bonus_points", "fumble_points",
    "two_point_points", "field_goal_points", "missed_field_goal_points",
    "extra_point_points",
]
DST_COMPONENTS = [
    "dst_sack_points", "dst_interception_points", "dst_fumble_recovery_points",
    "dst_touchdown_points", "dst_safety_points", "dst_blocked_kick_points",
    "dst_yards_allowed_points", "dst_points_allowed_points",
]
POSITION_COMPONENTS = {
    "QB": ["passing_yards_points", "passing_td_points", "interception_points",
            "rushing_yards_points", "rushing_td_points", "yardage_bonus_points", "fumble_points", "two_point_points"],
    "RB": ["rushing_yards_points", "rushing_td_points", "reception_points",
            "receiving_yards_points", "receiving_td_points", "yardage_bonus_points", "fumble_points", "two_point_points"],
    "WR": ["reception_points", "receiving_yards_points", "receiving_td_points",
            "rushing_yards_points", "rushing_td_points", "yardage_bonus_points", "fumble_points", "two_point_points"],
    "TE": ["reception_points", "receiving_yards_points", "receiving_td_points",
            "rushing_yards_points", "rushing_td_points", "yardage_bonus_points", "fumble_points", "two_point_points"],
    "K": ["field_goal_points", "missed_field_goal_points", "extra_point_points"],
    "D/ST": DST_COMPONENTS,
}
USAGE_FEATURES = [
    "targets", "carries", "receptions", "passing_yards", "passing_tds",
    "passing_interceptions", "rushing_yards", "rushing_tds", "receiving_yards",
    "receiving_tds", "rushing_fumbles_lost", "receiving_fumbles_lost",
    "fg_att", "fg_made", "fg_missed", "pat_att", "pat_made",
]


def add_player_component_targets(df):
    """Attach fantasy-point contributions by scoring channel."""
    from custom_scoring import score_components_frame

    components = score_components_frame(df)
    result = pd.concat([df.drop(columns=[c for c in components.columns if c in df.columns]), components], axis=1)
    result["league_points"] = components.sum(axis=1)
    return result


def add_player_component_features(df, window=6):
    """Add lagged player form and rolling opponent component allowances."""
    result = add_player_component_targets(df)
    result = result.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    history_columns = [
        column for column in PLAYER_COMPONENTS + USAGE_FEATURES
        if column in result.columns
    ]
    rolled = grouped_lagged_rolling(result, "player_id", history_columns, (3, 6))
    own_features = pd.DataFrame(
        {f"own_{column}_avg{w}": values for (column, w), values in rolled.items()},
        index=result.index,
    )
    result = pd.concat([result, own_features], axis=1)
    result["games_played_prior"] = result.groupby("player_id", sort=False).cumcount()

    allowed = (
        result.groupby(["opponent_team", "position", "season", "week"], as_index=False)[PLAYER_COMPONENTS + ["league_points"]]
        .sum()
        .sort_values(["opponent_team", "position", "season", "week"])
    )
    allowed_group = allowed.groupby(["opponent_team", "position"], sort=False)
    allowed_features = []
    for column in PLAYER_COMPONENTS + ["league_points"]:
        feature = f"opp_allowed_{column}_avg{window}"
        allowed[feature] = allowed_group[column].transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).mean()
        )
        allowed_features.append(feature)
    allowed = allowed.rename(columns={"opponent_team": "_profile_team"})
    result = result.merge(
        allowed[["_profile_team", "position", "season", "week"] + allowed_features],
        left_on=["opponent_team", "position", "season", "week"],
        right_on=["_profile_team", "position", "season", "week"],
        how="left",
    ).drop(columns=["_profile_team"])
    result["opponent_defense_score"] = result[f"opp_allowed_league_points_avg{window}"]
    result[f"opponent_defense_score_avg{window}"] = result[f"opp_allowed_league_points_avg{window}"]
    result["opponent_kicker_points_allowed_avg6"] = np.where(
        result["position"] == "K",
        result[f"opp_allowed_league_points_avg{window}"],
        np.nan,
    )
    # Precomputed name keys so roster/free-agent matching is fast
    result["_name_norm"] = result["player_name"].map(normalize_name)
    result["_name_key"] = result["player_name"].map(roster_player_name_key)
    return result.copy()


def add_dst_component_features(dst_weekly):
    """Add rolling D/ST scoring channels and opponent-offense form features."""
    result = dst_weekly.sort_values(["team", "season", "week"]).reset_index(drop=True)
    history_columns = DST_COMPONENTS + [
        "opponent_offense_points", "opponent_offense_pass_yards",
        "opponent_offense_rush_yards", "opponent_offense_turnovers",
        "opponent_offense_sacks_allowed",
    ]
    for column in history_columns:
        if column not in result.columns:
            result[column] = 0.0
    rolled = grouped_lagged_rolling(result, "team", history_columns, (3, 6))
    own_features = pd.DataFrame(
        {f"own_{column}_avg{w}": values for (column, w), values in rolled.items()},
        index=result.index,
    )
    result = pd.concat([result, own_features], axis=1)
    result["games_played_prior"] = result.groupby("team", sort=False).cumcount()
    return result


def component_feature_columns(df, include_matchup=True):
    columns = [
        column for column in df.columns
        if column.endswith(("_avg3", "_avg6"))
        and (
            include_matchup
            or (
                not column.startswith("opp_allowed_")
                and "opponent_offense_" not in column
            )
        )
    ]
    if "games_played_prior" in df.columns:
        columns.append("games_played_prior")
    return columns


def train_component_models(df, position, train_seasons, include_matchup=True):
    """Fit one model per scoring channel; total points are summed afterward."""
    position_df = df[df["position"] == position]
    target_columns = POSITION_COMPONENTS[position]
    feature_columns = component_feature_columns(position_df, include_matchup)
    if position != "K":
        feature_columns = [
            column for column in feature_columns
            if column != "opponent_kicker_points_allowed_avg6"
        ]
    train = position_df[position_df["season"].isin(train_seasons)]
    if len(train) < 50:
        return None

    X_train = train[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_fill_values = X_train.median().fillna(0.0)
    X_train = X_train.fillna(feature_fill_values)

    models = {}
    for target in target_columns:
        if target not in train.columns:
            models[target] = None
            continue
        y_train = pd.to_numeric(train[target], errors="coerce").fillna(0.0)
        if y_train.nunique() <= 1:
            models[target] = None
            continue
        model = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=100, max_depth=3,
            l2_regularization=2.0, random_state=42,
        )
        model.fit(X_train, y_train)
        models[target] = model
    return {
        "target_columns": target_columns,
        "feature_columns": feature_columns,
        "feature_fill_values": feature_fill_values,
        "models": models,
    }


def component_feature_matrix(frame, models):
    columns = models["feature_columns"]
    X = frame.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    return X.fillna(models["feature_fill_values"])


def predict_component_frame(frame, models):
    """Predict every scoring channel for many rows at once; returns a DataFrame."""
    X = component_feature_matrix(frame, models)
    predictions = {
        target: (np.zeros(len(X)) if model is None else model.predict(X))
        for target, model in models["models"].items()
    }
    return pd.DataFrame(predictions, index=frame.index)


def predict_component_points(row, models):
    frame = pd.DataFrame([row])
    components = predict_component_frame(frame, models).iloc[0].astype(float).to_dict()
    return round(sum(components.values()), 2), components


def evaluate_component_models(featured, positions, train_seasons, test_season, bootstrap_samples=2000):
    """Compare component models with/without matchup profiles on held-out data."""
    rng = np.random.default_rng(42)
    results = []
    prediction_frames = []

    for position in positions:
        own_models = train_component_models(featured, position, train_seasons, include_matchup=False)
        matchup_models = train_component_models(featured, position, train_seasons, include_matchup=True)
        if own_models is None or matchup_models is None:
            continue

        test = featured[(featured["position"] == position) & (featured["season"] == test_season)].copy()
        if test.empty:
            continue

        own_predictions = predict_component_frame(test, own_models).sum(axis=1).round(2).to_numpy()
        matchup_predictions = predict_component_frame(test, matchup_models).sum(axis=1).round(2).to_numpy()

        actual = test["league_points"].to_numpy(dtype=float)
        own_errors = np.abs(actual - own_predictions)
        matchup_errors = np.abs(actual - matchup_predictions)
        per_week = pd.DataFrame({
            "week": test["week"].to_numpy(),
            "improvement": own_errors - matchup_errors,
        }).groupby("week")["improvement"].mean()
        week_values = per_week.to_numpy()
        bootstrap_improvements = np.mean(
            rng.choice(week_values, size=(bootstrap_samples, len(week_values)), replace=True),
            axis=1,
        )

        results.append({
            "position": position,
            "test_season": test_season,
            "n_player_weeks": len(test),
            "mae_player_form_only": float(own_errors.mean()),
            "mae_with_opponent_profiles": float(matchup_errors.mean()),
            "mae_improvement_from_matchup": float(own_errors.mean() - matchup_errors.mean()),
            "improvement_ci_95_low": float(np.quantile(bootstrap_improvements, 0.025)),
            "improvement_ci_95_high": float(np.quantile(bootstrap_improvements, 0.975)),
        })

        prediction_frames.append(pd.DataFrame({
            "player_id": test["player_id"].to_numpy(),
            "player_name": test["player_name"].to_numpy(),
            "position": position,
            "team": test["team"].to_numpy(),
            "opponent_team": test["opponent_team"].to_numpy(),
            "season": test_season,
            "week": test["week"].to_numpy(),
            "actual_points": actual,
            "pred_points_form_only": own_predictions,
            "pred_points_with_matchup": matchup_predictions,
        }))

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    return pd.DataFrame(results), predictions


def train_position_models(df, position, train_seasons=None):
    """Older single-model approach; only used for backtest_metrics.csv now."""
    pos_df = df[df["position"] == position].copy()
    feature_cols = get_feature_columns(pos_df)
    pos_df = pos_df.dropna(subset=feature_cols + [SCORING])

    seasons = TRAIN_SEASONS if train_seasons is None else train_seasons
    train = pos_df[pos_df["season"].isin(seasons)]
    X_train, y_train = train[feature_cols], train[SCORING]

    if len(train) < 50:
        return None  # not enough data for this position, skip

    baseline = LinearRegression().fit(X_train, y_train)

    median_model = HistGradientBoostingRegressor(
        loss="squared_error", max_depth=4, random_state=42
    ).fit(X_train, y_train)

    floor_model = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.1, max_depth=4, random_state=42
    ).fit(X_train, y_train)

    ceiling_model = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.9, max_depth=4, random_state=42
    ).fit(X_train, y_train)

    return {
        "feature_cols": feature_cols,
        "baseline": baseline,
        "median": median_model,
        "floor": floor_model,
        "ceiling": ceiling_model,
    }


# --------------------------------------------------------------------------
# 4. BACKTEST ON HELD-OUT SEASON
# --------------------------------------------------------------------------
def backtest_position(df, position, models):
    pos_df = df[(df["position"] == position) & (df["season"] == TEST_SEASON)].copy()
    feature_cols = models["feature_cols"]
    pos_df = pos_df.dropna(subset=feature_cols + [SCORING])

    if pos_df.empty:
        return None

    X_test, y_test = pos_df[feature_cols], pos_df[SCORING]

    pos_df["pred_baseline"] = models["baseline"].predict(X_test)
    pos_df["pred_median"] = models["median"].predict(X_test)
    pos_df["pred_floor"] = models["floor"].predict(X_test)
    pos_df["pred_ceiling"] = models["ceiling"].predict(X_test)
    # Naive baseline: "you'll score what you scored on average last 3 games"
    pos_df["pred_naive"] = pos_df[f"{SCORING}_avg3"]

    metrics = {
        "position": position,
        "n_player_weeks": len(pos_df),
        "mae_naive": mean_absolute_error(y_test, pos_df["pred_naive"]),
        "mae_linear_baseline": mean_absolute_error(y_test, pos_df["pred_baseline"]),
        "mae_gbm_median": mean_absolute_error(y_test, pos_df["pred_median"]),
    }
    return metrics, pos_df


# --------------------------------------------------------------------------
# 5. D/ST DATA (historical seasons cached locally)
# --------------------------------------------------------------------------
PBP_COLUMNS = [
    "game_id", "season", "week", "season_type", "home_team", "away_team",
    "home_score", "away_score", "posteam", "defteam", "yards_gained",
    "sack", "interception", "safety", "touchdown", "td_team", "return_touchdown",
    "sack_player_name", "half_sack_1_player_name", "half_sack_2_player_name",
    "fumble_recovery_1_team", "fumble_recovery_2_team", "fumbled_1_team",
    "blocked_player_name",
]


def load_pbp_slim(seasons):
    """Play-by-play with only the ~25 columns D/ST scoring needs (much less memory)."""
    import nflreadpy as nfl

    pbp = nfl.load_pbp(seasons)
    columns = [column for column in PBP_COLUMNS if column in pbp.columns]
    return pbp.select(columns).to_pandas()


def build_team_offense_history(player_stats):
    """Create prior-game team offensive profiles for D/ST matchup features."""
    offense = player_stats[player_stats["position"].isin(["QB", "RB", "WR", "TE"])].copy()
    offense["offense_turnovers"] = (
        offense.get("passing_interceptions", 0)
        + offense.get("rushing_fumbles_lost", 0)
        + offense.get("receiving_fumbles_lost", 0)
        + offense.get("sack_fumbles_lost", 0)
    )
    if "sacks_suffered" not in offense.columns:
        offense["sacks_suffered"] = 0

    weekly = offense.groupby(["team", "season", "week"], as_index=False).agg(
        offense_points=("league_points", "sum"),
        offense_pass_yards=("passing_yards", "sum"),
        offense_rush_yards=("rushing_yards", "sum"),
        offense_turnovers=("offense_turnovers", "sum"),
        offense_sacks_allowed=("sacks_suffered", "sum"),
    ).sort_values(["team", "season", "week"])

    for column in [
        "offense_points", "offense_pass_yards", "offense_rush_yards",
        "offense_turnovers", "offense_sacks_allowed",
    ]:
        weekly[f"opponent_{column}_avg6"] = weekly.groupby("team", sort=False)[column].transform(
            lambda values: values.shift(1).rolling(6, min_periods=1).mean()
        )
    weekly["opponent_offense_score"] = weekly["offense_points"]
    weekly["opponent_offense_score_avg6"] = weekly["opponent_offense_points_avg6"]
    return weekly


def score_dst_games(seasons):
    """Score every D/ST team-game in these seasons from play-by-play."""
    import nflreadpy as nfl
    from custom_scoring import compute_dst_points, SCORING_RULES

    schedules = nfl.load_schedules(seasons).to_pandas()
    schedules = schedules[schedules["game_type"] == "REG"]
    pbp = load_pbp_slim(seasons)
    pbp_by_game = dict(tuple(pbp.groupby("game_id", sort=False)))
    rows = []

    for _, game in schedules.iterrows():
        game_pbp = pbp_by_game.get(game["game_id"])
        if game_pbp is None or game_pbp.empty:
            continue
        season = int(game["season"])
        week = int(game["week"])

        for team, opponent in (
            (game["home_team"], game["away_team"]),
            (game["away_team"], game["home_team"]),
        ):
            points, detail = compute_dst_points(
                game_pbp, team, season, week, SCORING_RULES
            )
            if points is None:
                continue
            rows.append({
                "player_id": f"DST_{team}",
                "player_name": f"{team} D/ST",
                "position": "D/ST",
                "team": team,
                "opponent_team": opponent,
                "season": season,
                "week": week,
                "league_points": points,
                **detail["scoring_components"],
            })
    return pd.DataFrame(rows)


def load_dst_weekly_data(seasons, player_stats, current_season=None, refresh_history=False):
    """Build component-scored D/ST history and prior-offense matchup profiles.

    Seasons before `current_season` are cached in model_cache/dst_history.pkl.
    With current_season=None every season counts as history.
    """
    if current_season is None:
        current_season = max(seasons) + 1
    os.makedirs(CACHE_DIR, exist_ok=True)
    history_path = os.path.join(CACHE_DIR, "dst_history.pkl")
    past_seasons = [season for season in seasons if season < current_season]

    history = None
    if not refresh_history and os.path.exists(history_path):
        history = pd.read_pickle(history_path)
        if sorted(history["season"].unique().tolist()) != sorted(past_seasons):
            history = None
    if history is None:
        log(f"Scoring historical D/ST games from play-by-play for {past_seasons}...")
        history = score_dst_games(past_seasons)
        history.to_pickle(history_path)

    frames = [history]
    if current_season in seasons:
        log(f"Scoring {current_season} D/ST games from play-by-play...")
        frames.append(score_dst_games([current_season]))
    dst = pd.concat(frames, ignore_index=True)

    offense_history = build_team_offense_history(player_stats)
    offense_history = offense_history.rename(columns={
        "team": "opponent_team",
        "offense_points": "opponent_offense_points",
        "offense_pass_yards": "opponent_offense_pass_yards",
        "offense_rush_yards": "opponent_offense_rush_yards",
        "offense_turnovers": "opponent_offense_turnovers",
        "offense_sacks_allowed": "opponent_offense_sacks_allowed",
    })
    dst = dst.merge(
        offense_history[
            ["opponent_team", "season", "week", "opponent_offense_points_avg6",
             "opponent_offense_pass_yards_avg6", "opponent_offense_rush_yards_avg6",
             "opponent_offense_turnovers_avg6", "opponent_offense_sacks_allowed_avg6",
             "opponent_offense_score_avg6",
             "opponent_offense_points", "opponent_offense_pass_yards",
             "opponent_offense_rush_yards", "opponent_offense_turnovers",
             "opponent_offense_sacks_allowed", "opponent_offense_score"]
        ],
        on=["opponent_team", "season", "week"],
        how="left",
    )
    return dst


def build_dst_projection_data(dst_weekly):
    """Create component features and fit channel-specific D/ST models."""
    featured = add_dst_component_features(dst_weekly)
    models = train_component_models(
        featured[featured["games_played_prior"] >= MIN_GAMES_PLAYED],
        "D/ST", sorted(featured["season"].unique().tolist()),
    )
    return featured, models


def predict_dst_unit(dst_features, models, team, opponent_team, season, week):
    """Predict D/ST scoring channels using its form and opponent offense profile."""
    if models is None or dst_features is None:
        return None

    team_rows = dst_features[
        (dst_features["team"] == team)
        & (
            (dst_features["season"] < season)
            | ((dst_features["season"] == season) & (dst_features["week"] < week))
        )
    ].sort_values(["season", "week"])
    if team_rows.empty:
        return None

    feature_row = team_rows.iloc[-1].copy()
    prior_opponent_rows = dst_features[
        (dst_features["opponent_team"] == opponent_team)
        & (
            (dst_features["season"] < season)
            | ((dst_features["season"] == season) & (dst_features["week"] < week))
        )
    ].sort_values(["season", "week"])
    if not prior_opponent_rows.empty:
        for metric in ("points", "score", "pass_yards", "rush_yards", "turnovers", "sacks_allowed"):
            raw_column = f"opponent_offense_{metric}"
            feature_column = f"{raw_column}_avg6"
            if raw_column in prior_opponent_rows.columns:
                feature_row[feature_column] = prior_opponent_rows[raw_column].tail(6).mean()

    for column in models["feature_columns"]:
        if column.startswith("own_dst_"):
            component = column[len("own_"):-len("_avg3")] if column.endswith("_avg3") else column[len("own_"):-len("_avg6")]
            window = 3 if column.endswith("_avg3") else 6
            if component in team_rows:
                feature_row[column] = team_rows[component].tail(window).mean()
    feature_row["games_played_prior"] = len(team_rows)
    total, components = predict_component_points(feature_row, models)
    return {
        "pred_baseline": total,
        "pred_median": total,
        "pred_floor": np.nan,
        "pred_ceiling": np.nan,
        **components,
    }


# --------------------------------------------------------------------------
# 6. LINEUP OPTIMIZER
# --------------------------------------------------------------------------
def optimize_lineup(roster_projection):
    """Maximize projected points across the league's active lineup slots."""
    from scipy.optimize import linear_sum_assignment

    slots = ["QB", "RB1", "RB2", "WR1", "WR2", "TE", "FLEX", "OP", "D/ST", "K"]
    if roster_projection.empty or "pred_median" not in roster_projection.columns:
        return pd.DataFrame()
    eligible = roster_projection.copy().reset_index(drop=True)
    eligible = eligible[pd.to_numeric(eligible["pred_median"], errors="coerce").notna()]

    def can_fill(player, slot):
        position = str(player["position"]).upper()
        slot_types = set(str(player.get("eligible_slots", "")).upper().split("|"))
        if slot in {"RB1", "RB2"}:
            return position == "RB" or "RB" in slot_types
        if slot in {"WR1", "WR2"}:
            return position == "WR" or "WR" in slot_types
        if slot in {"QB", "TE", "K", "D/ST"}:
            return position == slot or slot in slot_types
        if slot == "FLEX":
            return position in {"RB", "WR", "TE"} and bool(
                slot_types.intersection({"RB/WR", "WR/TE", "RB/WR/TE"})
                or not slot_types
            )
        if slot == "OP":
            return position in {"QB", "RB", "WR", "TE"} and (
                "OP" in slot_types or not slot_types
            )
        return False

    scores = eligible["pred_median"].astype(float).to_numpy()
    cost = np.full((len(eligible), len(slots)), 1e9)
    for player_index, (_, player) in enumerate(eligible.iterrows()):
        for slot_index, slot in enumerate(slots):
            if can_fill(player, slot):
                cost[player_index, slot_index] = -scores[player_index]

    player_indexes, slot_indexes = linear_sum_assignment(cost)
    selected = []
    for player_index, slot_index in zip(player_indexes, slot_indexes):
        if cost[player_index, slot_index] >= 1e9:
            continue
        player = eligible.iloc[player_index].to_dict()
        player["optimized_slot"] = slots[slot_index]
        selected.append(player)
    return pd.DataFrame(selected)


# --------------------------------------------------------------------------
# 7. ROSTER PROJECTION
# --------------------------------------------------------------------------
def normalize_name(name):
    """'D.J. Moore Jr.' -> 'dj moore' so ESPN and nflverse names line up."""
    text = str(name).casefold().replace(".", "").replace("'", "").replace("’", "")
    parts = re.sub(r"[^a-z0-9\- ]", " ", text).split()
    while len(parts) > 1 and parts[-1] in NAME_SUFFIXES:
        parts.pop()
    return " ".join(parts)


def roster_player_name_key(name):
    parts = str(name).strip().replace(".", " ").replace(",", " ").split()
    while len(parts) > 1 and parts[-1].casefold() in NAME_SUFFIXES:
        parts.pop()
    if len(parts) < 2:
        return (str(name).casefold(), "")
    return (parts[0][0].casefold(), parts[-1].casefold())


def match_player_id(player_features, name, position, espn_team):
    """Find the nflverse player for an ESPN name, using team to break ties."""
    candidates = player_features[player_features["position"] == position]
    matches = candidates[candidates["_name_norm"] == normalize_name(name)]
    if matches.empty:
        # Fallback: first initial + last name (handles nicknames like "Hollywood")
        matches = candidates[candidates["_name_key"] == roster_player_name_key(name)]
    if matches.empty:
        return None

    latest_by_player = matches.sort_values(["season", "week"]).groupby("player_id").tail(1)
    if len(latest_by_player) == 1:
        return latest_by_player.iloc[0]["player_id"]
    same_team = latest_by_player[latest_by_player["team"] == espn_team]
    if len(same_team) == 1:
        return same_team.iloc[0]["player_id"]
    # Still ambiguous (e.g. two "T. Etienne"s and neither on the ESPN team):
    # an exact full-name match wins, otherwise leave unmatched rather than guess.
    exact = latest_by_player[latest_by_player["_name_norm"] == normalize_name(name)]
    if len(exact) == 1:
        return exact.iloc[0]["player_id"]
    return None


def get_opponent_allowance_profile(featured, opponent_team, position, season, week, window=6):
    prior = featured[
        (featured["opponent_team"] == opponent_team)
        & (featured["position"] == position)
        & (
            (featured["season"] < season)
            | ((featured["season"] == season) & (featured["week"] < week))
        )
    ]
    if prior.empty:
        return {}
    weekly = (
        prior.groupby(["season", "week"])[PLAYER_COMPONENTS + ["league_points"]]
        .sum()
        .sort_index()
        .tail(window)
        .mean()
    )
    profile = {
        f"opp_allowed_{component}_avg{window}": float(weekly[component])
        for component in PLAYER_COMPONENTS
    }
    profile[f"opp_allowed_league_points_avg{window}"] = float(weekly["league_points"])
    profile[f"opponent_defense_score_avg{window}"] = float(weekly["league_points"])
    if position == "K":
        profile["opponent_kicker_points_allowed_avg6"] = float(weekly["league_points"])
    return profile


def find_opponent(schedule, team):
    game = schedule[(schedule["home_team"] == team) | (schedule["away_team"] == team)]
    if game.empty:
        return "BYE"
    return game.iloc[0]["away_team"] if game.iloc[0]["home_team"] == team else game.iloc[0]["home_team"]


# Depth-chart spots that actually get fantasy-relevant work. Only one QB
# plays, so a QB who isn't QB1 is projected at 0 even if his past games (as a
# fill-in starter) look good. RB/WR/TE beyond these spots are kept on your
# own roster with a note, but dropped from waiver suggestions.
DEPTH_CHART_LIMITS = {"QB": 1, "RB": 2, "WR": 3, "TE": 2}
_DEPTH_CACHE = {}


def load_depth_chart_ranks(season):
    """Latest nflverse (ESPN-sourced) depth chart, with injured/inactive players skipped.

    Returns {("espn", id) or ("gsis", id): (team, position, effective_rank)}.
    effective_rank counts only players on the active roster, so when QB1 is
    on IR or inactive, QB2 moves up to 1.
    """
    if season in _DEPTH_CACHE:
        return _DEPTH_CACHE[season]
    import nflreadpy as nfl

    ranks = {}
    try:
        depth = nfl.load_depth_charts([season]).to_pandas()
        depth = depth[(depth["dt"] == depth["dt"].max()) & depth["pos_abb"].isin(list(DEPTH_CHART_LIMITS))]
        try:
            rosters = nfl.load_rosters_weekly([season]).to_pandas()
            rosters = rosters[rosters["week"] == rosters["week"].max()]
            # A01 = on the 53-man roster (includes game-day inactives); R/P/W codes = IR, practice squad, waived
            status = dict(zip(rosters["gsis_id"], rosters["status_description_abbr"].astype(str)))
        except Exception:
            status = {}
        depth = depth.sort_values(["team", "pos_abb", "pos_rank"]).drop_duplicates(["team", "pos_abb", "gsis_id"])
        for (team, position), group in depth.groupby(["team", "pos_abb"]):
            effective = 0
            for _, row in group.iterrows():
                active = status.get(row["gsis_id"], "A01").startswith("A")
                if active:
                    effective += 1
                rank = effective if active else 99
                for key in (("espn", str(row["espn_id"]).split(".")[0]), ("gsis", row["gsis_id"])):
                    if key[1] and key[1] != "nan":
                        ranks[key] = (team, position, rank)
        log(f"Loaded depth charts from {depth['dt'].max()[:10]}")
    except Exception as exc:
        print(f"  Could not load depth charts ({exc}); depth-chart check skipped")
    _DEPTH_CACHE[season] = ranks
    return ranks


def depth_chart_rank(depth_ranks, position, espn_id=None, player_id=None):
    """Effective depth-chart rank at this position, or None if not on the chart."""
    for key in (("espn", str(espn_id).split(".")[0] if espn_id is not None else None), ("gsis", player_id)):
        if key[1] and key[1] != "nan" and key in depth_ranks and depth_ranks[key][1] == position:
            return depth_ranks[key][2]
    return None


def project_roster_components(
    player_features,
    dst_features,
    dst_models,
    season,
    week,
    roster=None,
    schedule=None,
    model_cache=None,
    allowance_cache=None,
):
    """Project roster players by scoring channel, then sum to league points.

    Players on a bye, OUT, on IR (unless expected back) or suspended are
    projected at 0 with a `projection_note`, so the optimizer won't start them.
    """
    import nflreadpy as nfl

    roster = pd.read_csv("my_roster.csv") if roster is None else roster
    schedule = nfl.load_schedules([season]).to_pandas() if schedule is None else schedule
    schedule = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
    model_cache = {} if model_cache is None else model_cache
    allowance_cache = {} if allowance_cache is None else allowance_cache
    output = []

    def is_true(value):
        return str(value).strip().casefold() in {"true", "1", "yes", "y"}

    def zero_out(record, note):
        record.update({"pred_baseline": 0.0, "pred_median": 0.0, "predicted_points": 0.0,
                       "projection_note": note})
        return record

    for _, roster_player in roster.iterrows():
        name = roster_player["name"]
        position = str(roster_player["position"]).upper()
        espn_team = nflverse_team(roster_player.get("pro_team", ""))
        injury_status = str(roster_player.get("injury_status", "") or "").upper()
        expected_return = is_true(roster_player.get("expected_return_this_week", False))
        is_ir = (
            str(roster_player.get("lineup_slot", "")).upper() == "IR"
            or injury_status in {"IR", "INJURY_RESERVE"}
        )
        record = {
            "name": name,
            "position": position,
            "lineup_slot": roster_player.get("lineup_slot", "BE"),
            "eligible_slots": roster_player.get("eligible_slots", ""),
            "injury_status": roster_player.get("injury_status", ""),
            "expected_return_this_week": expected_return,
            "nfl_team": espn_team,
            "opponent_team": "",
            "projection_note": "",
        }
        if is_ir and not expected_return:
            output.append(zero_out(record, "on IR"))
            continue
        if injury_status in INACTIVE_STATUSES - {"IR", "INJURY_RESERVE"}:
            output.append(zero_out(record, injury_status.lower()))
            continue

        if position == "D/ST":
            opponent = find_opponent(schedule, espn_team)
            record["opponent_team"] = opponent
            if opponent == "BYE":
                output.append(zero_out(record, "bye week"))
                continue
            prediction = predict_dst_unit(dst_features, dst_models, espn_team, opponent, season, week)
            if prediction:
                record.update(prediction)
                record["predicted_points"] = prediction["pred_median"]
            else:
                record["projection_note"] = "no D/ST history"
            output.append(record)
            continue

        if position not in POSITION_COMPONENTS:
            continue

        player_id = match_player_id(player_features, name, position, espn_team)
        if player_id is None:
            record["projection_note"] = "no nflverse match"
            output.append(record)
            continue

        history = player_features[
            (player_features["player_id"] == player_id)
            & (player_features["position"] == position)
            & (
                (player_features["season"] < season)
                | ((player_features["season"] == season) & (player_features["week"] < week))
            )
        ].sort_values(["season", "week"])
        if history.empty:
            record["projection_note"] = "no game history"
            output.append(record)
            continue

        latest = history.iloc[-1]
        # Prefer ESPN's current team (catches recent trades/signings)
        team = espn_team if espn_team and espn_team not in {"FA", "NONE", "NAN"} else latest["team"]
        opponent = find_opponent(schedule, team)
        record.update({"nfl_team": team, "opponent_team": opponent, "player_id": player_id})
        if opponent == "BYE":
            output.append(zero_out(record, "bye week"))
            continue

        depth_ranks = load_depth_chart_ranks(season)
        if depth_ranks and position in DEPTH_CHART_LIMITS:
            rank = depth_chart_rank(depth_ranks, position, roster_player.get("espn_id"), player_id)
            record["depth_rank"] = rank
            if position == "QB" and rank != 1:
                output.append(zero_out(record, "backup QB" if rank else "not on depth chart"))
                continue
            if rank is None or rank > DEPTH_CHART_LIMITS[position]:
                record["projection_note"] = f"depth chart {position}{rank}" if rank else "not on depth chart"

        row = latest.copy()
        row["opponent_team"] = opponent
        row["games_played_prior"] = len(history)
        for column in PLAYER_COMPONENTS + USAGE_FEATURES:
            if column not in history.columns:
                continue
            for rolling_window in (3, 6):
                row[f"own_{column}_avg{rolling_window}"] = history[column].tail(rolling_window).mean()
        profile_key = (opponent, position)
        if profile_key not in allowance_cache:
            allowance_cache[profile_key] = get_opponent_allowance_profile(
                player_features, opponent, position, season, week
            )
        for key, value in allowance_cache[profile_key].items():
            row[key] = value

        if position not in model_cache:
            # Only reached when no pre-trained models were passed in
            model_cache[position] = train_component_models(
                player_features, position, list(range(TRAIN_SEASONS[0], season)), include_matchup=True
            )
        models = model_cache[position]
        if models is None:
            record["projection_note"] = "no trained model"
            output.append(record)
            continue

        predicted_total, components = predict_component_points(row, models)
        record.update({f"pred_{name}": value for name, value in components.items()})
        record["predicted_points"] = predicted_total
        record["pred_median"] = predicted_total
        if injury_status == "DOUBTFUL":
            record["projection_note"] = "doubtful"
        output.append(record)

    return pd.DataFrame(output)


# --------------------------------------------------------------------------
# 8. ESPN LEAGUE (waivers + team rankings)
# --------------------------------------------------------------------------
def connect_espn_league(season):
    import env_config   # loads .env; league ID and cookies are never hardcoded

    s2, swid = env_config.ESPN_S2, env_config.ESPN_SWID
    league_id = env_config.LEAGUE_ID or load_league_config().get("league_id")
    if not s2 or not swid or not league_id:
        return None
    from espn_api.football import League

    return League(league_id=league_id, year=season, espn_s2=s2, swid=swid)


def espn_players_to_roster(players):
    return pd.DataFrame([
        {
            "name": player.name,
            "position": player.position,
            "pro_team": player.proTeam,
            "lineup_slot": getattr(player, "lineupSlot", "BE"),
            "eligible_slots": "|".join(getattr(player, "eligibleSlots", []) or []),
            "injury_status": getattr(player, "injuryStatus", "") or "",
            "expected_return_this_week": False,
            "espn_id": getattr(player, "playerId", None),
        }
        for player in players
    ])


# Minimum share of offensive snaps (average of the player's last 3 games) to
# count as someone who will actually play. Filters out backup QBs and
# depth RBs that the projection model can't tell apart from starters.
WAIVER_MIN_SNAP_SHARE = {"QB": 0.60, "RB": 0.25, "WR": 0.35, "TE": 0.35}
NO_TEAM_CODES = {"", "FA", "NONE", "NAN"}


def filter_waiver_candidates(projections, season, week):
    """Drop free agents who are off NFL rosters or not playing real snaps.

    Uses ESPN's team, nflverse's weekly rosters (must be on the 53-man active
    roster in the latest week) and nflverse snap counts. Adds roster_status
    and snap_share_last3 columns so you can see why someone stayed.
    """
    import nflreadpy as nfl

    if projections.empty:
        return projections
    out = projections.copy()
    out["roster_status"] = ""
    out["snap_share_last3"] = np.nan
    keep = ~out["nfl_team"].astype(str).str.upper().isin(NO_TEAM_CODES)

    try:
        rosters = nfl.load_rosters_weekly([season]).to_pandas()
        rosters = rosters[rosters["week"] <= week]
        latest_week = rosters["week"].max()
        current = rosters[rosters["week"] == latest_week]
        by_espn = current.dropna(subset=["espn_id"]).assign(
            espn_id=lambda d: pd.to_numeric(d["espn_id"], errors="coerce")
        ).drop_duplicates("espn_id").set_index("espn_id")
        by_gsis = current.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")
    except Exception as exc:
        print(f"  Could not load nflverse rosters ({exc}); waiver roster check skipped")
        rosters = None

    try:
        snaps = nfl.load_snap_counts([season]).to_pandas()
        snaps = snaps[(snaps["game_type"] == "REG") & (snaps["week"] < week)]
    except Exception as exc:
        print(f"  Could not load snap counts ({exc}); waiver snap check skipped")
        snaps = None

    for index, row in out.iterrows():
        position = str(row["position"]).upper()
        if position == "D/ST":
            continue
        if position in DEPTH_CHART_LIMITS and "depth_rank" in out.columns:
            rank = row.get("depth_rank")
            if pd.isna(rank) or rank > DEPTH_CHART_LIMITS[position]:
                keep[index] = False
                continue
        roster_row = None
        if rosters is not None:
            espn_id = pd.to_numeric(row.get("espn_id"), errors="coerce")
            if pd.notna(espn_id) and espn_id in by_espn.index:
                roster_row = by_espn.loc[espn_id]
            elif pd.notna(row.get("player_id")) and row.get("player_id") in by_gsis.index:
                roster_row = by_gsis.loc[row.get("player_id")]
            status = "" if roster_row is None else str(roster_row["status"])
            code = "" if roster_row is None else str(roster_row.get("status_description_abbr", ""))
            out.at[index, "roster_status"] = status or "not on a roster"
            if not code.startswith("A"):          # not on the 53-man roster (cut, IR, practice squad)
                keep[index] = False
                continue
        if snaps is not None and position in WAIVER_MIN_SNAP_SHARE and roster_row is not None:
            player_snaps = snaps[snaps["pfr_player_id"] == roster_row.get("pfr_id")].sort_values("week")
            share = player_snaps["offense_pct"].tail(3).mean() if not player_snaps.empty else 0.0
            out.at[index, "snap_share_last3"] = round(float(share), 2)
            if share < WAIVER_MIN_SNAP_SHARE[position]:
                keep[index] = False
    return out[keep]


def project_free_agent_candidates(league, player_features, dst_features, dst_models,
                                  season, week, schedule, model_cache, allowance_cache,
                                  per_position=WAIVER_PER_POSITION, pool_size=50):
    """Rank actual ESPN free agents with the same model used for your roster."""
    columns = ["name", "position", "nfl_team", "opponent_team", "pred_median", "injury_status",
               "depth_rank", "snap_share_last3", "projection_note"]
    if league is None:
        print("ESPN league or credentials not set (see .env.example); waiver_pickups.csv will be empty")
        return pd.DataFrame(columns=columns)

    players = {}
    for position in ("QB", "RB", "WR", "TE", "K", "D/ST"):
        try:
            for player in league.free_agents(week=week, size=pool_size, position=position):
                players[(player.name, player.position)] = player
        except Exception as exc:
            print(f"  Could not fetch {position} free agents: {exc}")
    if not players:
        return pd.DataFrame(columns=columns)

    projections = project_roster_components(
        player_features, dst_features, dst_models, season, week,
        roster=espn_players_to_roster(players.values()), schedule=schedule,
        model_cache=model_cache, allowance_cache=allowance_cache,
    )
    projections = projections[pd.to_numeric(projections.get("pred_median"), errors="coerce") > 0]
    projections = filter_waiver_candidates(projections, season, week)
    if projections.empty:
        return pd.DataFrame(columns=columns)
    ranked = (
        projections.sort_values("pred_median", ascending=False)
        .groupby("position", sort=False)
        .head(per_position)
        .sort_values("pred_median", ascending=False)
    )
    return ranked[[c for c in columns if c in ranked.columns]].reset_index(drop=True)


def project_team_rankings(league, player_features, dst_features, dst_models,
                          season, week, schedule, model_cache, allowance_cache):
    """Rank ESPN teams by the points in each optimized starting lineup."""
    if league is None:
        return pd.DataFrame()

    team_rows = []
    for team in league.teams:
        projections = project_roster_components(
            player_features, dst_features, dst_models, season, week,
            roster=espn_players_to_roster(team.roster), schedule=schedule,
            model_cache=model_cache, allowance_cache=allowance_cache,
        )
        starters = optimize_lineup(projections)
        team_rows.append({
            "team_id": team.team_id,
            "team": team.team_name.strip(),
            "projected_starter_points": round(float(starters["pred_median"].sum()), 2) if not starters.empty else 0.0,
            "projected_starter_count": len(starters),
            "projected_roster_points": round(float(pd.to_numeric(projections.get("pred_median"), errors="coerce").sum()), 2),
        })

    return pd.DataFrame(team_rows).sort_values(
        ["projected_starter_points", "projected_starter_count"],
        ascending=False,
    ).reset_index(drop=True)


# --------------------------------------------------------------------------
# 9. FLOOR / CEILING
# --------------------------------------------------------------------------
# Quantiles don't add up across scoring channels, so the floor (10th pct)
# and ceiling (90th pct) come from how far real scores landed from the
# model's projection in the held-out backtest season, bucketed by projection
# size (a 20-point QB has a wider range than an 8-point QB).
def residual_quantile_table(predictions, actuals, positions, n_buckets=4):
    frame = pd.DataFrame({
        "pred": np.asarray(predictions, dtype=float),
        "resid": np.asarray(actuals, dtype=float) - np.asarray(predictions, dtype=float),
        "position": np.asarray(positions),
    }).dropna()
    table = {}
    for position, group in frame.groupby("position"):
        if len(group) < 40:
            continue
        edges = np.unique(np.quantile(group["pred"], np.linspace(0, 1, n_buckets + 1)[1:-1])).tolist()
        buckets = np.searchsorted(edges, group["pred"].to_numpy(), side="right")
        table[position] = {
            "edges": edges,
            "q10": [float(np.quantile(group["resid"][buckets == b], 0.10)) for b in range(len(edges) + 1)],
            "q90": [float(np.quantile(group["resid"][buckets == b], 0.90)) for b in range(len(edges) + 1)],
        }
    return table


def add_floor_ceiling(projection, residual_quantiles):
    """Fill pred_floor / pred_ceiling from the backtest residual spread."""
    if projection.empty or "pred_median" not in projection.columns or not residual_quantiles:
        return projection
    projection = projection.copy()
    for column in ("pred_floor", "pred_ceiling"):
        if column not in projection.columns:
            projection[column] = np.nan
    medians = pd.to_numeric(projection["pred_median"], errors="coerce")
    for index, median in medians.items():
        if pd.isna(median):
            continue
        position = str(projection.at[index, "position"]).upper()
        spread = residual_quantiles.get(position)
        if median == 0 or spread is None:
            floor, ceiling = (0.0, 0.0) if median == 0 else (np.nan, np.nan)
        else:
            bucket = int(np.searchsorted(spread["edges"], median, side="right"))
            floor = median + spread["q10"][bucket]
            ceiling = median + spread["q90"][bucket]
            if position != "D/ST":          # only D/STs regularly score below zero
                floor = max(floor, 0.0)
            floor, ceiling = min(floor, median), max(ceiling, median)
        projection.at[index, "pred_floor"] = round(floor, 2)
        projection.at[index, "pred_ceiling"] = round(ceiling, 2)
    return projection


# --------------------------------------------------------------------------
# 10. MODEL CACHE
# --------------------------------------------------------------------------
def model_signature():
    """Changes whenever scoring rules or the model code version change."""
    rules = load_league_config().get("scoring_rules", [])
    payload = json.dumps({"rules": rules, "version": MODEL_VERSION,
                          "train": TRAIN_SEASONS, "val": VAL_SEASON, "test": TEST_SEASON},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_model_bundle():
    path = os.path.join(CACHE_DIR, "models.pkl")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as bundle_file:
            return pickle.load(bundle_file)
    except Exception as exc:
        print(f"Could not read saved models ({exc}); retraining")
        return None


def save_model_bundle(bundle):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, "models.pkl"), "wb") as bundle_file:
        pickle.dump(bundle, bundle_file)


def retrain_reason(bundle, force, max_age_days):
    if force:
        return "--retrain was passed"
    if bundle is None:
        return "no saved models yet"
    if bundle.get("signature") != model_signature():
        return "scoring rules or model code changed"
    age = datetime.now() - bundle["trained_at"]
    if age > timedelta(days=max_age_days):
        return f"saved models are {age.days} days old (limit {max_age_days})"
    return None


def run_full_training(raw, player_features, dst_features, season):
    """Train every model and write all backtest CSVs. This is the slow part."""
    log("Running component-model backtest (train 2018-2024, test 2025)...")
    component_metrics, component_predictions = evaluate_component_models(
        player_features, POSITIONS, TRAIN_SEASONS + [VAL_SEASON], TEST_SEASON,
    )
    component_metrics.to_csv("component_backtest_metrics.csv", index=False)
    component_predictions.to_csv("component_backtest_predictions.csv", index=False)

    log("Running D/ST backtest...")
    dst_test_features = dst_features[dst_features["season"].isin([VAL_SEASON, TEST_SEASON])]
    dst_metrics, dst_predictions = evaluate_component_models(
        dst_test_features, ["D/ST"], [VAL_SEASON], TEST_SEASON
    )
    if not dst_metrics.empty:
        dst_metrics.to_csv("dst_component_backtest_metrics.csv", index=False)
        dst_predictions.to_csv("dst_component_backtest_predictions.csv", index=False)

    log("Running naive vs. linear vs. gradient-boosting backtest...")
    df = build_features(raw)
    all_metrics, all_predictions = [], []
    for position in POSITIONS:
        models = train_position_models(df, position)
        result = None if models is None else backtest_position(df, position, models)
        if result is None:
            continue
        metrics, preds = result
        all_metrics.append(metrics)
        all_predictions.append(preds)
        print(f"  {position}: MAE naive {metrics['mae_naive']:.2f} | linear "
              f"{metrics['mae_linear_baseline']:.2f} | GBM {metrics['mae_gbm_median']:.2f}")
    pd.DataFrame(all_metrics).to_csv("backtest_metrics.csv", index=False)
    if all_predictions:
        preds_df = pd.concat(all_predictions, ignore_index=True)
        cols_to_keep = [
            "player_id", "player_name", "position", "team",
            "opponent_team", "season", "week", SCORING,
            "pred_naive", "pred_baseline", "pred_median", "pred_floor", "pred_ceiling",
        ]
        preds_df[[c for c in cols_to_keep if c in preds_df.columns]].to_csv("weekly_predictions.csv", index=False)

    log("Training projection models on all completed seasons...")
    player_models = {
        position: train_component_models(
            player_features, position, list(range(TRAIN_SEASONS[0], season)), include_matchup=True
        )
        for position in POSITIONS
    }
    dst_models = train_component_models(
        dst_features[dst_features["games_played_prior"] >= MIN_GAMES_PLAYED],
        "D/ST", list(range(TRAIN_SEASONS[0], season + 1)),
    )
    residual_quantiles = {}
    if not component_predictions.empty:
        residual_quantiles.update(residual_quantile_table(
            component_predictions["pred_points_with_matchup"],
            component_predictions["actual_points"],
            component_predictions["position"],
        ))
    if not dst_predictions.empty:
        residual_quantiles.update(residual_quantile_table(
            dst_predictions["pred_points_with_matchup"],
            dst_predictions["actual_points"],
            dst_predictions["position"],
        ))
    return {
        "trained_at": datetime.now(),
        "signature": model_signature(),
        "player_models": player_models,
        "dst_models": dst_models,
        "residual_quantiles": residual_quantiles,
    }


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Weekly fantasy projections")
    parser.add_argument("--retrain", action="store_true", help="Force a full retrain + backtest")
    parser.add_argument("--week", type=int, help="NFL week to project (default: upcoming week)")
    parser.add_argument("--max-age-days", type=float, default=MODEL_MAX_AGE_DAYS,
                        help="Retrain when saved models are older than this many days")
    return parser.parse_args()


def main():
    global SCORING
    args = parse_args()
    started = time.time()
    import nflreadpy as nfl

    season = PROJECTED_SEASON
    week = args.week or PROJECTED_WEEK or int(nfl.get_current_week())
    log(f"Projecting {season} week {week}")

    bundle = load_model_bundle()
    reason = retrain_reason(bundle, args.retrain, args.max_age_days)
    full_run = reason is not None
    if full_run:
        log(f"Full train + backtest will run: {reason}")
    else:
        age_days = (datetime.now() - bundle["trained_at"]).total_seconds() / 86400
        log(f"Using saved models from {bundle['trained_at']:%Y-%m-%d %H:%M} "
            f"({age_days:.1f} days old); pass --retrain to force a refresh")

    # Full runs need every season for training; fast runs only need recent form.
    all_seasons = list(dict.fromkeys(TRAIN_SEASONS + [VAL_SEASON, TEST_SEASON, season]))
    needed_seasons = all_seasons if full_run else [season - 1, season]
    raw = load_player_stats_cached(all_seasons, season, refresh_history=full_run)
    raw = raw[raw["season"].isin(needed_seasons)].reset_index(drop=True)

    if os.path.exists("league_config.json"):
        from custom_scoring import apply_custom_scoring
        raw = apply_custom_scoring(raw)
    else:
        SCORING = "fantasy_points_ppr"
        print("league_config.json not found; using nflverse PPR scoring")

    log("Engineering features...")
    player_features = add_player_component_features(raw)

    dst_seasons = list(range(max(TRAIN_SEASONS[0], season - 2), season + 1))
    dst_weekly = load_dst_weekly_data(dst_seasons, raw, season, refresh_history=full_run)
    dst_features = add_dst_component_features(dst_weekly)

    if full_run:
        bundle = run_full_training(raw, player_features, dst_features, season)
        save_model_bundle(bundle)
        log("Saved models to model_cache/models.pkl")

    model_cache = dict(bundle["player_models"])
    dst_models = bundle["dst_models"]
    schedule = nfl.load_schedules([season]).to_pandas()
    allowance_cache = {}

    log("Projecting your roster...")
    roster_projection = project_roster_components(
        player_features, dst_features, dst_models, season, week,
        schedule=schedule, model_cache=model_cache, allowance_cache=allowance_cache,
    )
    residual_quantiles = bundle.get("residual_quantiles", {})
    roster_projection = add_floor_ceiling(roster_projection, residual_quantiles)
    roster_projection.to_csv("roster_projection.csv", index=False)
    optimized_lineup = optimize_lineup(roster_projection)
    optimized_lineup.to_csv("optimized_lineup.csv", index=False)

    league = None
    try:
        league = connect_espn_league(season)
    except Exception as exc:
        print(f"Could not connect to ESPN ({exc}); skipping waivers and team rankings")

    log("Ranking free agents...")
    waiver_pickups = project_free_agent_candidates(
        league, player_features, dst_features, dst_models, season, week,
        schedule, model_cache, allowance_cache,
    )
    waiver_pickups = add_floor_ceiling(waiver_pickups, residual_quantiles)
    waiver_pickups.to_csv("waiver_pickups.csv", index=False)

    log("Ranking league teams...")
    team_rankings = project_team_rankings(
        league, player_features, dst_features, dst_models, season, week,
        schedule, model_cache, allowance_cache,
    )
    team_rankings.to_csv("team_projection_rankings.csv", index=False)

    summary_columns = ["optimized_slot", "name", "position", "opponent_team",
                       "pred_floor", "pred_median", "pred_ceiling", "projection_note"]
    if not optimized_lineup.empty:
        print("\nOptimized lineup:")
        print(optimized_lineup.sort_values("pred_median", ascending=False)
              [[c for c in summary_columns if c in optimized_lineup.columns]].to_string(index=False))
        print(f"Projected total: {optimized_lineup['pred_median'].sum():.2f}")
    bench = roster_projection[~roster_projection["name"].isin(optimized_lineup.get("name", []))]
    if not bench.empty:
        print("\nBench / inactive:")
        print(bench[[c for c in summary_columns if c in bench.columns]].to_string(index=False))
    if not waiver_pickups.empty:
        print("\nTop waiver pickups:")
        print(waiver_pickups.to_string(index=False))
    if not team_rankings.empty:
        print("\nTeam projection rankings:")
        print(team_rankings.to_string(index=False))
    log(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
