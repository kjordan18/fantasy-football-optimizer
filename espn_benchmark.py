"""
How do our projections stack up against ESPN's?
===============================================

    python espn_benchmark.py                      # last season + this season, every finished week
    python espn_benchmark.py --seasons 2026       # just this season
    python espn_benchmark.py --weeks 1-12         # only these weeks
    python espn_benchmark.py --main-only          # skip the matchup model (faster)
    python espn_benchmark.py --refresh-espn       # re-download ESPN projections

What it does
------------
1. Downloads ESPN's weekly projection for every player for each finished week
   (ESPN keeps past weeks' projections). It asks your own league first, so the
   totals use your league's scoring, with the ESPN_S2 / ESPN_SWID cookies from
   .env. If a season isn't available for your league, it falls back to ESPN's
   default projections and re-scores the projected stats with your rules.
   Downloads are cached in benchmark/cache/, so later runs are fast.
2. Makes our projections for the same weeks, walk-forward: each season is
   predicted by models trained only on earlier seasons (2025 with 2018-2024,
   2026 with 2018-2025), using
     main     weekly_projection_model.py's per-channel models
     matchup  the matchup/ add-on with the feature groups chosen per position
     D/ST     the main model's D/ST channel models
3. Scores everyone against what actually happened (nflverse stats run through
   custom_scoring.py, the same numbers the model trains on).

The comparison only uses player-weeks where the player actually played, both
sides had a projection, and at least one side projected 5+ points
("fantasy-relevant"); the "all" sample drops the 5-point rule.

Outputs (benchmark/output/)
---------------------------
  espn_benchmark_player_weeks.csv   one row per player-week: actual, ESPN, ours, by channel
  espn_benchmark_by_position.csv    MAE, bias, ranking accuracy, win rate per position
  espn_benchmark_by_category.csv    the same split by scoring channel (yards, TDs, receptions...)
  espn_benchmark_by_week.csv        week-by-week MAE, ours vs ESPN
  espn_benchmark_blend.csv          best ours/ESPN blend weight per position

Nothing here changes the model; it only measures it.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)                       # the model code reads league_config.json etc. from here
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

import env_config                           # noqa: E402  (loads .env: league + ESPN cookies)
from report import (bold, check, dim, done, info, ok, show_table, step,  # noqa: E402
                    summary_of_warnings, warn)

BENCH_DIR = os.path.join(PROJECT_DIR, "benchmark")
CACHE_DIR = os.path.join(BENCH_DIR, "cache")
OUTPUT_DIR = os.path.join(BENCH_DIR, "output")

FIRST_SEASON = 2018
POSITIONS = ["QB", "RB", "WR", "TE", "K"]
RELEVANT_POINTS = 5.0

ESPN_API = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl"
ESPN_SLOT_IDS = [0, 2, 4, 6, 17, 16]                 # QB, RB, WR, TE, K, D/ST
ESPN_POSITION = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "D/ST"}
ESPN_TEAM = {
    1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET",
    9: "GB", 10: "TEN", 11: "IND", 12: "KC", 13: "LV", 14: "LAR", 15: "MIA", 16: "MIN",
    17: "NE", 18: "NO", 19: "NYG", 20: "NYJ", 21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC",
    25: "SF", 26: "SEA", 27: "TB", 28: "WSH", 29: "CAR", 30: "JAX", 33: "BAL", 34: "HOU",
}
CHANNEL_LABELS = {
    "passing_yards_points": "Passing yards",
    "passing_td_points": "Passing TDs",
    "interception_points": "Interceptions",
    "rushing_yards_points": "Rushing yards",
    "rushing_td_points": "Rushing TDs",
    "reception_points": "Receptions",
    "receiving_yards_points": "Receiving yards",
    "receiving_td_points": "Receiving TDs",
    "yardage_bonus_points": "200-yard bonus",
    "fumble_points": "Fumbles lost",
    "two_point_points": "2-pt conversions",
    "field_goal_points": "Field goals made",
    "missed_field_goal_points": "Field goals missed",
    "extra_point_points": "Extra points",
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def name_key(name):
    import re
    text = re.sub(r"[^a-z ]", " ", str(name).lower().replace(".", "").replace("'", ""))
    parts = [p for p in text.split() if p not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(parts)


def to_nflverse_team(team):
    from matchup.common import to_nflverse_team as convert
    return convert(team)


def parse_weeks(text):
    if not text:
        return None
    weeks = set()
    for part in str(text).split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            weeks.update(range(int(lo), int(hi) + 1))
        elif part.strip():
            weeks.add(int(part))
    return sorted(weeks)


# --------------------------------------------------------------------------
# 1. ESPN projections
# --------------------------------------------------------------------------
def espn_session():
    import requests
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    if env_config.ESPN_S2 and env_config.ESPN_SWID:
        session.cookies.set("espn_s2", env_config.ESPN_S2)
        session.cookies.set("SWID", env_config.ESPN_SWID)
    return session


def _espn_request(session, url, season, week):
    player_filter = {"players": {
        "filterSlotIds": {"value": ESPN_SLOT_IDS},
        "limit": 2000,
        "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
        "filterStatsForTopScoringPeriodIds": {
            "value": 2, "additionalValue": [f"11{season}{week}", f"00{season}{week}"],
        },
    }}
    response = session.get(
        url, params={"view": "kona_player_info", "scoringPeriodId": week},
        headers={"X-Fantasy-Filter": json.dumps(player_filter)}, timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if isinstance(data, list):           # some endpoints wrap the league in a list
        data = data[0] if data else {}
    return data.get("players", [])


def _parse_players(players, season, week, source):
    rows = []
    for entry in players:
        player = entry.get("player", entry)
        position = ESPN_POSITION.get(player.get("defaultPositionId"))
        if position is None:
            continue
        proj = actual = None
        for stat in player.get("stats") or []:
            if (stat.get("seasonId") != season or stat.get("scoringPeriodId") != week
                    or stat.get("statSplitTypeId") != 1):
                continue
            if stat.get("statSourceId") == 1:
                proj = stat
            elif stat.get("statSourceId") == 0:
                actual = stat
        if proj is None:
            continue
        rows.append({
            "season": season, "week": week, "espn_source": source,
            "espn_id": str(player.get("id")),
            "espn_name": player.get("fullName"),
            "position": position,
            "espn_team": ESPN_TEAM.get(player.get("proTeamId"), ""),
            "espn_applied_total": proj.get("appliedTotal"),
            "espn_actual_applied": None if actual is None else actual.get("appliedTotal"),
            "espn_stats_json": json.dumps(proj.get("stats") or {}),
        })
    return rows


def fetch_espn_week(session, season, week, refresh=False):
    """ESPN's projection for every player for one week, cached in benchmark/cache/."""
    path = os.path.join(CACHE_DIR, f"espn_projections_{season}_wk{week:02d}.csv")
    if not refresh and os.path.exists(path):
        return pd.read_csv(path, dtype={"espn_id": str}), "cache"

    league_id = env_config.LEAGUE_ID
    attempts = []
    if league_id:
        attempts.append(("league", f"{ESPN_API}/seasons/{season}/segments/0/leagues/{league_id}"))
    attempts.append(("espn_default", f"{ESPN_API}/seasons/{season}/segments/0/leaguedefaults/3"))
    last_error = None
    for source, url in attempts:
        try:
            rows = _parse_players(_espn_request(session, url, season, week), season, week, source)
        except Exception as exc:      # noqa: BLE001  (network / auth / JSON problems)
            last_error = exc
            continue
        if rows:
            frame = pd.DataFrame(rows)
            frame.to_csv(path, index=False)
            time.sleep(0.6)            # be polite to ESPN
            return frame, source
    raise RuntimeError(f"ESPN gave no projections for {season} week {week}: {last_error}")


def espn_channel_points(stats, rules):
    """ESPN's projected stats -> our scoring channels, with your league's rules."""
    def g(stat_id):
        value = stats.get(str(stat_id), 0)
        try:
            return float(value or 0)
        except (TypeError, ValueError):
            return 0.0

    fg_50_59 = g(198) if str(198) in stats else max(g(74) - g(201), 0.0)
    return {
        "passing_yards_points": g(3) / rules["passing_yards_per_point"],
        "passing_td_points": g(4) * rules["passing_td"],
        "interception_points": g(20) * rules["interceptions"],
        "rushing_yards_points": g(24) / rules["rushing_yards_per_point"],
        "rushing_td_points": g(25) * rules["rushing_td"],
        "reception_points": g(53) * rules["reception"],
        "receiving_yards_points": g(42) / rules["receiving_yards_per_point"],
        "receiving_td_points": g(43) * rules["receiving_td"],
        "yardage_bonus_points": g(38) * rules.get("RY200", 0) + g(57) * rules.get("REY200", 0),
        "fumble_points": g(72) * rules["fumbles_lost"],
        "two_point_points": (g(19) + g(26) + g(44)) * rules["two_pt_conversion"],
        "field_goal_points": g(80) * rules.get("FG0", 3) + g(77) * rules.get("FG40", 4)
        + fg_50_59 * rules.get("FG50", 5) + g(201) * rules.get("FG60", 5),
        "missed_field_goal_points": g(85) * rules.get("FGM", -1),
        "extra_point_points": g(86) * rules.get("PAT", 1),
    }


def load_espn(seasons_weeks, refresh=False):
    from custom_scoring import SCORING_RULES

    os.makedirs(CACHE_DIR, exist_ok=True)
    session = espn_session()
    frames, sources = [], {}
    for season, week in seasons_weeks:
        try:
            frame, source = fetch_espn_week(session, season, week, refresh)
        except RuntimeError as exc:
            warn(str(exc))
            continue
        frames.append(frame)
        sources[(season, week)] = frame["espn_source"].iloc[0] if len(frame) else source
    if not frames:
        return pd.DataFrame(), sources
    espn = pd.concat(frames, ignore_index=True)
    channels = pd.DataFrame(
        [espn_channel_points(json.loads(s), SCORING_RULES) for s in espn["espn_stats_json"]],
        index=espn.index,
    )
    espn = pd.concat([espn, channels.add_prefix("espn_")], axis=1)
    espn["espn_rescored"] = channels.sum(axis=1)
    league_scored = espn["espn_source"] == "league"
    applied = pd.to_numeric(espn["espn_applied_total"], errors="coerce")
    # League endpoint: ESPN's own total in your scoring. Default endpoint: our re-scoring.
    espn["espn_proj"] = np.where(league_scored & applied.notna(), applied, espn["espn_rescored"])
    # D/ST tier scoring can't be rebuilt from averages, so D/ST needs the league endpoint
    espn.loc[(espn["position"] == "D/ST") & ~league_scored, "espn_proj"] = np.nan
    return espn, sources


# --------------------------------------------------------------------------
# 2. our walk-forward projections
# --------------------------------------------------------------------------
def main_model_predictions(base, test_seasons):
    import weekly_projection_model as wpm
    out = []
    for season in test_seasons:
        train_seasons = list(range(FIRST_SEASON, season))
        for position in POSITIONS:
            test = base[(base["position"] == position) & (base["season"] == season)]
            if test.empty:
                continue
            models = wpm.train_component_models(base, position, train_seasons, include_matchup=True)
            if models is None:
                continue
            preds = wpm.predict_component_frame(test, models).add_prefix("main_")
            preds["main_proj"] = preds.sum(axis=1)
            preds["player_id"] = test["player_id"].to_numpy()
            preds["season"], preds["week"] = season, test["week"].to_numpy()
            out.append(preds.reset_index(drop=True))
            info(f"main    {season} {position:<3} trained on {train_seasons[0]}-{train_seasons[-1]}, "
                 f"{len(test):,} player-weeks projected")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def matchup_model_predictions(base, ctx, test_seasons):
    import weekly_projection_model as wpm
    from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
    from matchup.evaluate import base_feature_columns, fit_channels, predict_channels
    from matchup.features import GROUP_ORDER, attach_matchup_features

    sel_path = os.path.join(MATCHUP_OUTPUT, "selected_feature_groups.json")
    if os.path.exists(sel_path):
        with open(sel_path) as fh:
            selected = json.load(fh)
    else:
        warn("no matchup/output/selected_feature_groups.json: using every matchup group")
        selected = {p: list(GROUP_ORDER) for p in POSITIONS}

    data = base[base["position"].isin(POSITIONS) & base["season"].between(FIRST_SEASON, max(test_seasons))]
    info("attaching matchup features (Vegas, usage, teammates, units, rest) ...")
    data, groups = attach_matchup_features(data, ctx)
    if "availability" not in groups:          # older matchup/features.py: add it here
        try:
            import availability
            data = availability.attach_availability(data, current_season=ctx.get("current_season"))
            groups["availability"] = list(availability.FEATURES)
        except Exception as exc:      # noqa: BLE001
            warn(f"depth charts / injury reports not added ({exc})")
    data = data.reset_index(drop=True)
    out = []
    for season in test_seasons:
        for position in POSITIONS:
            pos_df = data[data["position"] == position]
            train = pos_df[pos_df["season"] < season]
            test = pos_df[pos_df["season"] == season]
            if test.empty or len(train) < 50:
                continue
            keep = list(selected.get(position, []))
            if groups.get("availability") and "availability" not in keep:
                keep.append("availability")       # who's starting / injured: always on
            from matchup import situations
            sit_sel = situations.load_selection() or {}
            keep += situations.extra_groups(position, groups, sit_sel)
            from matchup import form
            form_sel = form.load_selection()
            keep += form.extra_groups(position, groups, form_sel)
            cols = base_feature_columns(pos_df, position) + [c for g in keep for c in groups[g]]
            targets = wpm.POSITION_COMPONENTS[position]
            bundle = fit_channels(train, targets, cols)
            preds = predict_channels(bundle, test)
            if position in form_sel.get("calibrate", []):
                cal = form.fit_calibrator(train, targets, cols, season, fit_channels, predict_channels,
                                          form_sel.get("calibration_seasons", 3), say=info)
                preds = form.apply_calibration(cal, test, preds)
            if position == "QB" and sit_sel.get("qb_rule") and "sit_not_qb1" in test:
                gate = test["sit_not_qb1"].to_numpy() == 1     # not his team's QB1: backup expectation
                preds.loc[gate, "pred_total"] = situations.backup_qb_points(train)
            preds.columns = ["matchup_proj" if c == "pred_total" else "matchup_" + c[len("pred_"):]
                             for c in preds.columns]
            preds["player_id"] = test["player_id"].to_numpy()
            preds["season"], preds["week"] = season, test["week"].to_numpy()
            out.append(preds.reset_index(drop=True))
            info(f"matchup {season} {position:<3} groups: {', '.join(keep) or 'none'}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def dst_predictions(base, test_seasons, current_season):
    """D/ST actuals + walk-forward predictions (cached separately from the main model's D/ST cache)."""
    import weekly_projection_model as wpm

    first = max(FIRST_SEASON, min(test_seasons) - 3)
    seasons = list(range(first, current_season + 1))
    saved = wpm.CACHE_DIR
    wpm.CACHE_DIR = CACHE_DIR                 # don't overwrite model_cache/dst_history.pkl
    try:
        dst = wpm.load_dst_weekly_data(seasons, base, current_season)
    finally:
        wpm.CACHE_DIR = saved
    feats = wpm.add_dst_component_features(dst)
    out = []
    for season in test_seasons:
        train = feats[feats["games_played_prior"] >= wpm.MIN_GAMES_PLAYED]
        models = wpm.train_component_models(train, "D/ST", list(range(first, season)))
        test = feats[feats["season"] == season]
        if models is None or test.empty:
            continue
        preds = wpm.predict_component_frame(test, models)
        out.append(pd.DataFrame({
            "season": season, "week": test["week"].to_numpy(), "team": test["team"].to_numpy(),
            "player_id": test["player_id"].to_numpy(), "player_name": test["player_name"].to_numpy(),
            "position": "D/ST", "actual": test["league_points"].to_numpy(dtype=float),
            "main_proj": preds.sum(axis=1).to_numpy(),
        }))
        info(f"D/ST    {season} trained on {first}-{season - 1}, {len(test):,} team-weeks projected")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------
# 3. match ESPN players to nflverse ids
# --------------------------------------------------------------------------
def espn_to_gsis(espn, rosters, actuals):
    """espn_id -> gsis player_id: nflverse's own espn_id column first, then name + position (+ team)."""
    mapping = {}
    if rosters is not None and "espn_id" in rosters:
        ros = rosters.dropna(subset=["espn_id", "gsis_id"])
        ros = ros[ros["gsis_id"].astype(str).str.len() > 0]
        ids = ros.assign(espn_id=ros["espn_id"].astype(str).str.replace(r"\.0$", "", regex=True))
        mapping = dict(ids.drop_duplicates("espn_id", keep="last")[["espn_id", "gsis_id"]].to_numpy())

    people = actuals[["player_id", "player_name", "position", "team"]].drop_duplicates("player_id").copy()
    people["key"] = people["player_name"].map(name_key)
    by_key = {k: g for k, g in people.groupby(["key", "position"])}

    result = {}
    players = espn[espn["position"] != "D/ST"].drop_duplicates("espn_id")
    for _, row in players.iterrows():
        pid = mapping.get(row["espn_id"])
        if pid is None:
            hit = by_key.get((name_key(row["espn_name"]), row["position"]))
            if hit is not None and len(hit) > 1:
                hit = hit[hit["team"] == to_nflverse_team(row["espn_team"])]
            if hit is not None and len(hit) == 1:
                pid = hit["player_id"].iloc[0]
        if pid is not None:
            result[row["espn_id"]] = pid
    return result


# --------------------------------------------------------------------------
# 4. metrics
# --------------------------------------------------------------------------
def _bootstrap_diff(frame, a, b, samples=2000, seed=42):
    """95% CI of MAE(a) - MAE(b), resampling whole weeks."""
    diff = (frame[a] - frame["actual"]).abs() - (frame[b] - frame["actual"]).abs()
    per_week = diff.groupby([frame["season"], frame["week"]]).mean().to_numpy()
    if len(per_week) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(per_week, size=(samples, len(per_week)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _rank_corr(frame, col):
    """Average within-week Spearman correlation of a projection with actual points."""
    values = []
    for _, g in frame.groupby(["season", "week"]):
        if len(g) >= 5 and g[col].nunique() > 1:
            values.append(g[col].rank().corr(g["actual"].rank()))
    return float(np.nanmean(values)) if values else np.nan


def position_metrics(frame, ours, label):
    rows = []
    for position, g in frame.groupby("position", sort=False):
        if g.empty:
            continue
        err_ours = (g[ours] - g["actual"]).abs()
        err_espn = (g["espn_proj"] - g["actual"]).abs()
        blend = 0.5 * g[ours] + 0.5 * g["espn_proj"]
        lo, hi = _bootstrap_diff(g, ours, "espn_proj")
        mae_gap = err_ours.mean() - err_espn.mean()
        rows.append({
            "sample": label, "position": position, "n": len(g),
            "mae_ours": err_ours.mean(), "mae_espn": err_espn.mean(),
            "mae_gap": mae_gap, "gap_ci95_low": lo, "gap_ci95_high": hi,
            "winner": ("ours" if hi < 0 else "ESPN" if lo > 0 else "too close")
            if not np.isnan(lo) else ("ours" if mae_gap < 0 else "ESPN"),
            "mae_blend_50_50": (blend - g["actual"]).abs().mean(),
            "bias_ours": (g[ours] - g["actual"]).mean(), "bias_espn": (g["espn_proj"] - g["actual"]).mean(),
            "rmse_ours": float(np.sqrt(((g[ours] - g["actual"]) ** 2).mean())),
            "rmse_espn": float(np.sqrt(((g["espn_proj"] - g["actual"]) ** 2).mean())),
            "rank_corr_ours": _rank_corr(g, ours), "rank_corr_espn": _rank_corr(g, "espn_proj"),
            "closer_pct_ours": float((err_ours < err_espn).mean() * 100),
        })
    return pd.DataFrame(rows)


def category_metrics(frame, model):
    import weekly_projection_model as wpm
    rows = []
    for position in POSITIONS:
        g = frame[frame["position"] == position]
        if g.empty:
            continue
        for channel in wpm.POSITION_COMPONENTS[position]:
            ours_col, espn_col = f"{model}_{channel}", f"espn_{channel}"
            if ours_col not in g or espn_col not in g or channel not in g:
                continue
            actual = pd.to_numeric(g[channel], errors="coerce").fillna(0.0)
            ours = pd.to_numeric(g[ours_col], errors="coerce").fillna(0.0)
            espn = pd.to_numeric(g[espn_col], errors="coerce").fillna(0.0)
            if actual.abs().sum() == 0 and espn.abs().sum() == 0:
                continue
            mae_o, mae_e = (ours - actual).abs().mean(), (espn - actual).abs().mean()
            rows.append({
                "position": position, "category": CHANNEL_LABELS.get(channel, channel), "channel": channel,
                "n": len(g), "avg_actual": actual.mean(), "avg_ours": ours.mean(), "avg_espn": espn.mean(),
                "mae_ours": mae_o, "mae_espn": mae_e, "mae_gap": mae_o - mae_e,
                "better": "ours" if mae_o < mae_e - 0.005 else ("ESPN" if mae_e < mae_o - 0.005 else "tie"),
                "corr_ours": ours.corr(actual), "corr_espn": espn.corr(actual),
            })
    return pd.DataFrame(rows)


def blend_weights(frame, ours):
    rows = []
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    for position, g in frame.groupby("position", sort=False):
        maes = [((w * g[ours] + (1 - w) * g["espn_proj"]) - g["actual"]).abs().mean() for w in grid]
        best = int(np.argmin(maes))
        rows.append({"position": position, "best_weight_on_ours": grid[best], "mae_best_blend": maes[best],
                     "mae_ours": maes[-1], "mae_espn": maes[0]})
    return pd.DataFrame(rows)


def cross_fit_blend(frame, ours, grid=np.round(np.arange(0, 1.0001, 0.05), 2)):
    """Ours/ESPN blend where each season's weights are learned on the *other* seasons only."""
    out = pd.Series(np.nan, index=frame.index)
    seasons = sorted(frame["season"].unique())
    if len(seasons) < 2:
        return out
    for season in seasons:
        fit = frame[(frame["season"] != season) & frame["relevant"]]
        for position, g in fit.groupby("position"):
            maes = [((w * g[ours] + (1 - w) * g["espn_proj"]) - g["actual"]).abs().mean() for w in grid]
            w = grid[int(np.argmin(maes))]
            rows = (frame["season"] == season) & (frame["position"] == position)
            out[rows] = w * frame.loc[rows, ours] + (1 - w) * frame.loc[rows, "espn_proj"]
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def run(seasons=None, weeks=None, refresh_espn=False, main_only=False, verbose=True):
    import weekly_projection_model as wpm
    from matchup.evaluate import build_base_features

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    current = env_config.SEASON_ID
    seasons = sorted(seasons or [current - 1, current])

    # ---------------------------------------------------------------- 1
    step(1, "Actual results + player features", "nflverse stats scored with your league rules")
    base = build_base_features(range(FIRST_SEASON, current + 1), verbose=verbose)
    base = base[base["position"].isin(POSITIONS)]
    played = base[base["season"].isin(seasons)]
    week_counts = played.groupby(["season", "week"]).size()
    full_weeks = week_counts[week_counts >= 0.5 * week_counts.median()].index.tolist()
    if weeks:
        full_weeks = [(s, w) for s, w in full_weeks if w in weeks]
    check(len(full_weeks) > 0, f"{len(full_weeks)} finished weeks to compare: " + ", ".join(
        f"{s} wk {min(w for ss, w in full_weeks if ss == s)}-{max(w for ss, w in full_weeks if ss == s)}"
        for s in seasons if any(ss == s for ss, _ in full_weeks)), "no finished weeks found")
    if not full_weeks:
        return None
    test_seasons = sorted({s for s, _ in full_weeks})
    done(1)

    # ---------------------------------------------------------------- 2
    step(2, "ESPN projections", "your league's scoring when ESPN allows it; cached in benchmark/cache/")
    if not (env_config.ESPN_S2 and env_config.ESPN_SWID):
        warn("ESPN_S2 / ESPN_SWID not set: private-league projections will fall back to ESPN defaults")
    espn, sources = load_espn(full_weeks, refresh_espn)
    if espn.empty:
        warn("no ESPN projections downloaded; stopping")
        return None
    by_source = pd.Series(sources).value_counts().to_dict()
    ok(f"{len(espn):,} ESPN player projections across {len(sources)} weeks "
       f"({', '.join(f'{v} from {k}' for k, v in by_source.items())})")
    league_rows = espn[(espn["espn_source"] == "league") & (espn["position"] != "D/ST")]
    applied = pd.to_numeric(league_rows["espn_applied_total"], errors="coerce")
    if applied.notna().any():
        diff = (applied - league_rows["espn_rescored"]).abs().dropna()
        check(diff.median() < 0.25,
              f"our reading of ESPN's projected stats matches ESPN's league totals (median gap {diff.median():.2f} pts)",
              f"ESPN's league totals and our re-scoring differ (median gap {diff.median():.2f} pts); "
              "category numbers may be off")
    if (espn["espn_source"] != "league").any():
        warn("some weeks used ESPN's default projections re-scored with your rules; D/ST is skipped for those weeks")
    done(2)

    # ---------------------------------------------------------------- 3
    step(3, "Our projections, walk-forward", "each season predicted only from earlier seasons")
    ctx = None
    main_preds = main_model_predictions(base, test_seasons)
    matchup_preds = pd.DataFrame()
    if not main_only:
        try:
            from matchup.features import build_context
            ctx = build_context(range(FIRST_SEASON, current + 1), current_season=current, verbose=verbose)
            matchup_preds = matchup_model_predictions(base, ctx, test_seasons)
        except Exception as exc:      # noqa: BLE001
            warn(f"matchup model skipped ({exc}); comparing the main model only")
    try:
        dst = dst_predictions(base, test_seasons, current)
    except Exception as exc:      # noqa: BLE001
        warn(f"D/ST projections skipped: {exc}")
        dst = pd.DataFrame()
    done(3)

    # ---------------------------------------------------------------- 4
    step(4, "Line everything up", "ESPN players -> nflverse ids, same player-weeks for both sides")
    keep = ["player_id", "player_name", "position", "team", "opponent_team", "season", "week",
            "league_points"] + list(CHANNEL_LABELS)
    actual = played[[c for c in keep if c in played.columns]].rename(columns={"league_points": "actual"})
    actual = actual[[(s, w) in set(full_weeks) for s, w in zip(actual["season"], actual["week"])]]
    frame = actual.merge(main_preds, on=["player_id", "season", "week"], how="inner")
    if not matchup_preds.empty:
        frame = frame.merge(matchup_preds, on=["player_id", "season", "week"], how="left")

    if ctx is not None:
        rosters = ctx["rosters"]
    else:
        try:
            import nflreadpy as nfl
            rosters = nfl.load_rosters_weekly(test_seasons).to_pandas()
        except Exception:      # noqa: BLE001
            rosters = None
    id_map = espn_to_gsis(espn, rosters, played)
    espn_players = espn[espn["position"] != "D/ST"].copy()
    espn_players["player_id"] = espn_players["espn_id"].map(id_map)
    espn_cols = ["player_id", "season", "week", "espn_id", "espn_name", "espn_source", "espn_proj",
                 "espn_applied_total", "espn_rescored"] + [f"espn_{c}" for c in CHANNEL_LABELS]
    espn_players = espn_players.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])
    frame = frame.merge(espn_players[espn_cols], on=["player_id", "season", "week"], how="inner")

    if not dst.empty:
        espn_dst = espn[(espn["position"] == "D/ST") & espn["espn_proj"].notna()].copy()
        espn_dst["team"] = espn_dst["espn_team"].map(to_nflverse_team)
        dst = dst[[(s, w) in set(full_weeks) for s, w in zip(dst["season"], dst["week"])]]
        dst = dst.merge(espn_dst[["team", "season", "week", "espn_id", "espn_name", "espn_source", "espn_proj"]],
                        on=["team", "season", "week"], how="inner")
        frame = pd.concat([frame, dst], ignore_index=True)

    ours = "matchup_proj" if "matchup_proj" in frame else "main_proj"
    frame["ours_proj"] = frame[ours].fillna(frame["main_proj"])
    frame["relevant"] = (frame[["ours_proj", "espn_proj"]].max(axis=1) >= RELEVANT_POINTS)
    frame["blend_proj"] = cross_fit_blend(frame, "ours_proj")
    matched_share = len(frame[frame["position"] != "D/ST"]) / max(len(actual), 1)
    ok(f"{len(frame):,} player-weeks with both projections and a real result "
       f"({frame['relevant'].sum():,} fantasy-relevant)")
    relevant_actual = actual[actual["actual"] >= RELEVANT_POINTS]
    hit = relevant_actual.merge(frame[["player_id", "season", "week"]], how="inner")
    check(len(hit) >= 0.9 * len(relevant_actual),
          f"{len(hit) / max(len(relevant_actual), 1):.0%} of player-weeks that scored 5+ are matched to ESPN",
          f"only {len(hit) / max(len(relevant_actual), 1):.0%} of player-weeks that scored 5+ are matched to ESPN")
    info(f"overall matched share of all played player-weeks: {matched_share:.0%}")
    frame.drop(columns=["espn_stats_json"], errors="ignore").to_csv(
        os.path.join(OUTPUT_DIR, "espn_benchmark_player_weeks.csv"), index=False)
    done(4)

    # ---------------------------------------------------------------- 5
    step(5, "Who projects better?", f"lower MAE wins; 'ours' = {'matchup model' if ours == 'matchup_proj' else 'main model'}"
         " (D/ST from the main model)")
    order = {p: i for i, p in enumerate(POSITIONS + ["D/ST"])}
    rel = frame[frame["relevant"]]
    by_pos = pd.concat([
        position_metrics(rel, "ours_proj", "relevant"),
        position_metrics(frame, "ours_proj", "all"),
    ] + ([position_metrics(rel[rel["position"] != "D/ST"], "main_proj", "relevant, main model")]
         if ours == "matchup_proj" else [])
      + ([position_metrics(rel[rel["blend_proj"].notna()], "blend_proj", "relevant, ours+ESPN blend")]
         if rel["blend_proj"].notna().any() else []), ignore_index=True)
    by_pos["_o"] = by_pos["position"].map(order)
    by_pos = by_pos.sort_values(["sample", "_o"]).drop(columns="_o")
    by_pos.to_csv(os.path.join(OUTPUT_DIR, "espn_benchmark_by_position.csv"), index=False)

    fmt = {c: "{:.2f}" for c in ["mae_ours", "mae_espn", "mae_gap", "mae_blend_50_50", "bias_ours", "bias_espn",
                                 "rank_corr_ours", "rank_corr_espn"]}
    fmt["closer_pct_ours"] = "{:.0f}%"
    for sample in by_pos["sample"].unique():
        show_table(by_pos[by_pos["sample"] == sample],
                   ["position", "n", "mae_ours", "mae_espn", "mae_gap", "winner", "mae_blend_50_50",
                    "bias_ours", "bias_espn", "rank_corr_ours", "rank_corr_espn", "closer_pct_ours"],
                   title=f"By position ({sample} player-weeks)",
                   headers={"mae_ours": "MAE ours", "mae_espn": "MAE ESPN", "mae_gap": "gap",
                            "mae_blend_50_50": "MAE 50/50", "bias_ours": "bias ours", "bias_espn": "bias ESPN",
                            "rank_corr_ours": "rank r ours", "rank_corr_espn": "rank r ESPN",
                            "closer_pct_ours": "ours closer"},
                   formats=fmt)
    print(dim("  gap = our MAE minus ESPN's (negative = we're better). winner needs the 95% CI "
              "(resampling weeks) to exclude 0.\n  rank r = within-week rank correlation with actual "
              "points (start/sit ordering). bias = average projection minus actual."))

    blend = blend_weights(rel, "ours_proj")
    blend = blend.assign(_o=blend["position"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)
    blend.to_csv(os.path.join(OUTPUT_DIR, "espn_benchmark_blend.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "espn_blend_weights.json"), "w") as fh:
        json.dump({"weight_on_ours": {r["position"]: float(r["best_weight_on_ours"]) for _, r in blend.iterrows()},
                   "seasons": [int(s) for s in test_seasons], "player_weeks": int(len(rel))}, fh, indent=2)
    ok("saved benchmark/output/espn_blend_weights.json")
    show_table(blend, title="Best blend of ours and ESPN (relevant player-weeks, fit on these same weeks)",
               headers={"best_weight_on_ours": "weight on ours", "mae_best_blend": "MAE blend",
                        "mae_ours": "MAE ours", "mae_espn": "MAE ESPN"},
               formats={"best_weight_on_ours": "{:.2f}", "mae_best_blend": "{:.2f}",
                        "mae_ours": "{:.2f}", "mae_espn": "{:.2f}"})
    done(5)

    # ---------------------------------------------------------------- 6
    step(6, "By scoring category", "which stats each side projects better (relevant player-weeks)")
    model_prefix = "matchup" if ours == "matchup_proj" else "main"
    cats = category_metrics(rel[rel["position"] != "D/ST"], model_prefix)
    cats.to_csv(os.path.join(OUTPUT_DIR, "espn_benchmark_by_category.csv"), index=False)
    cat_fmt = {c: "{:.2f}" for c in ["avg_actual", "avg_ours", "avg_espn", "mae_ours", "mae_espn", "mae_gap",
                                     "corr_ours", "corr_espn"]}
    for position in POSITIONS:
        show_table(cats[cats["position"] == position],
                   ["category", "avg_actual", "avg_ours", "avg_espn", "mae_ours", "mae_espn", "mae_gap", "better",
                    "corr_ours", "corr_espn"],
                   title=f"{position}: points per category",
                   headers={"avg_actual": "avg actual", "avg_ours": "avg ours", "avg_espn": "avg ESPN",
                            "mae_ours": "MAE ours", "mae_espn": "MAE ESPN", "mae_gap": "gap",
                            "corr_ours": "r ours", "corr_espn": "r ESPN"},
                   formats=cat_fmt)
    done(6)

    # ---------------------------------------------------------------- 7
    step(7, "Week by week", "is the gap steady, or driven by a few weeks?")
    weekly = rel.assign(err_ours=(rel["ours_proj"] - rel["actual"]).abs(),
                        err_espn=(rel["espn_proj"] - rel["actual"]).abs())
    weekly = weekly.groupby(["season", "week"]).agg(n=("actual", "size"), mae_ours=("err_ours", "mean"),
                                                    mae_espn=("err_espn", "mean")).reset_index()
    weekly["mae_gap"] = weekly["mae_ours"] - weekly["mae_espn"]
    weekly.to_csv(os.path.join(OUTPUT_DIR, "espn_benchmark_by_week.csv"), index=False)
    won = (weekly["mae_gap"] < 0).sum()
    info(f"we had the lower MAE in {won} of {len(weekly)} weeks")
    show_table(weekly, title="MAE by week (all positions, relevant player-weeks)",
               headers={"mae_ours": "MAE ours", "mae_espn": "MAE ESPN", "mae_gap": "gap"},
               formats={"mae_ours": "{:.2f}", "mae_espn": "{:.2f}", "mae_gap": "{:+.2f}"}, max_rows=40)
    done(7)

    print()
    rel_pos = by_pos[by_pos["sample"] == "relevant"]
    better = rel_pos[rel_pos["winner"] == "ours"]["position"].tolist()
    worse = rel_pos[rel_pos["winner"] == "ESPN"]["position"].tolist()
    print(bold("  Summary"))
    print(f"    we beat ESPN at:     {', '.join(better) or 'none (with confidence)'}")
    print(f"    ESPN beats us at:    {', '.join(worse) or 'none (with confidence)'}")
    print(f"    files saved in:      {os.path.relpath(OUTPUT_DIR, PROJECT_DIR)}{os.sep}")
    summary_of_warnings()
    return {"frame": frame, "by_position": by_pos, "by_category": cats, "by_week": weekly, "blend": blend}


def main():
    parser = argparse.ArgumentParser(description="Compare our projections with ESPN's")
    parser.add_argument("--seasons", type=int, nargs="*", help="seasons to compare (default: last + this season)")
    parser.add_argument("--weeks", help="weeks, e.g. 1-12 or 3,5,7 (default: every finished week)")
    parser.add_argument("--refresh-espn", action="store_true", help="re-download ESPN projections")
    parser.add_argument("--main-only", action="store_true", help="skip the matchup model (faster)")
    args = parser.parse_args()
    run(seasons=args.seasons, weeks=parse_weeks(args.weeks), refresh_espn=args.refresh_espn,
        main_only=args.main_only)


if __name__ == "__main__":
    main()
