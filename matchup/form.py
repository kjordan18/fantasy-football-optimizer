"""
Long-run form and "named starter" features
==========================================

Two feature groups, both built only from games and depth charts known before
kickoff (so they work for backtests and for next week's projection alike).

form   (who a player really is, not just his last few games)
  The main model only sees 3- and 6-game averages. Those are noisy, and the
  boosted trees pull everyone toward the middle, so the true stars were
  projected about 1.5-2 points a week too low (see espn_tier_analysis.py).
  These give the model a steadier read on a player's level:

    form_pts_hl8         league points, exponentially weighted, half-life 8 games
                         (carries across seasons, so week 1 isn't a blank slate)
    form_pts_szn         points per game this season so far
    form_games_szn       games played this season so far
    form_pts_prev        last season's points per game (4+ games)
    form_pts_peak2       best points-per-game season of the previous two
    form_pts_career      career points per game (since 2017)
    form_pts_p90_16      90th-percentile game over the last 16 (ceiling)
    form_<stat>_hl8      the same half-life-8 average for targets, carries,
                         receptions, receiving / rushing / passing yards,
                         passing TDs, total TDs, target share, WOPR

named_starter   (backups who become the starter)
  From each team's weekly depth chart: who is listed as a starter at his
  position this week (QB1, RB1, WR1-3, TE1), and whether that's new.

    ns_is_starter        listed as a starter this week
    ns_new_starter       a starter this week but not on the team's previous chart
    ns_weeks_starter     consecutive team weeks listed as a starter (this one included)
    ns_inherited_pts     for a new starter: half-life-8 points of the starter(s) he
                         replaced (0 otherwise)
    ns_role_gap          ns_inherited_pts minus his own half-life-8 points (0 unless new)
    ns_depth_drop        for a demoted player: 1 when he was a starter last chart
                         and isn't now
"""

import os

import numpy as np
import pandas as pd

from matchup.common import CACHE_DIR

FORM_STATS = {
    "targets": "targets", "carries": "carries", "receptions": "receptions",
    "receiving_yards": "rec_yds", "rushing_yards": "rush_yds", "passing_yards": "pass_yds",
    "passing_tds": "pass_td", "total_tds": "tds", "target_share": "tgt_share", "wopr": "wopr",
}
FORM_FEATURES = (["form_pts_hl8", "form_pts_szn", "form_games_szn", "form_pts_prev", "form_pts_peak2",
                  "form_pts_career", "form_pts_p90_16"]
                 + [f"form_{short}_hl8" for short in FORM_STATS.values()])
NS_FEATURES = ["ns_is_starter", "ns_new_starter", "ns_weeks_starter", "ns_inherited_pts",
               "ns_role_gap", "ns_depth_drop"]
GROUPS = {"form": FORM_FEATURES, "named_starter": NS_FEATURES}
GROUP_LABELS = {"form": "Long-run form (stars)", "named_starter": "Named starter (depth chart)"}
STARTER_SLOTS = {"QB": 1, "RB": 1, "WR": 3, "TE": 1}
HALF_LIFE = 8


# --------------------------------------------------------------------------
# form
# --------------------------------------------------------------------------
def _scored_games(player_stats):
    """Regular-season player games with league points (our scoring rules)."""
    import weekly_projection_model as wpm
    ps = player_stats
    if "season_type" in ps:
        ps = ps[ps["season_type"] == "REG"]
    ps = ps[ps["position"].isin(["QB", "RB", "WR", "TE", "K"])].copy()
    scored = wpm.add_player_component_targets(ps)
    for col in ("rushing_tds", "receiving_tds", "passing_tds", "targets", "carries", "receptions",
                "receiving_yards", "rushing_yards", "passing_yards", "target_share", "wopr"):
        if col not in scored:
            scored[col] = 0.0
    scored["total_tds"] = scored["rushing_tds"].fillna(0) + scored["receiving_tds"].fillna(0)
    keep = ["player_id", "season", "week", "league_points"] + list(FORM_STATS)
    return scored[keep].sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def form_table(player_stats):
    """Per player game: form *after* that game (inclusive). Look up 'as of' with the last prior game."""
    g = _scored_games(player_stats)
    g["season"] = g["season"].astype("int64"); g["week"] = g["week"].astype("int64")
    g["_t"] = g["season"] * 100 + g["week"]
    by = g.groupby("player_id", sort=False)
    alpha = 1 - 0.5 ** (1 / HALF_LIFE)
    out = g[["player_id", "season", "week", "_t"]].copy()
    out["form_pts_hl8"] = by["league_points"].transform(lambda s: s.ewm(alpha=alpha, adjust=True).mean())
    for col, short in FORM_STATS.items():
        out[f"form_{short}_hl8"] = by[col].transform(
            lambda s: pd.to_numeric(s, errors="coerce").ewm(alpha=alpha, adjust=True, ignore_na=True).mean())
    out["form_pts_career"] = by["league_points"].transform(lambda s: s.expanding().mean())
    out["form_pts_p90_16"] = by["league_points"].transform(lambda s: s.rolling(16, min_periods=4).quantile(0.9))
    szn = g.groupby(["player_id", "season"], sort=False)["league_points"]
    out["form_pts_szn"] = szn.transform(lambda s: s.expanding().mean())
    out["form_games_szn"] = szn.cumcount() + 1

    # last season / best of two seasons are added at lookup time (attach_form)
    return out


def attach_form(frame, table):
    """As-of-kickoff form for each player-week in `frame` (player_id, season, week)."""
    q = frame[["player_id", "season", "week"]].drop_duplicates().copy()
    q["season"] = q["season"].astype("int64"); q["week"] = q["week"].astype("int64")
    q["_t"] = q["season"] * 100 + q["week"] - 1          # strictly before this week
    q = q.sort_values("_t")
    t = table.sort_values("_t")
    cols = [c for c in FORM_FEATURES if c in t]
    merged = pd.merge_asof(q, t[["player_id", "_t", "season"] + cols].rename(columns={"season": "_last_season"}),
                           on="_t", by="player_id", direction="backward")
    new_season = merged["_last_season"] < merged["season"]
    # first game(s) of a new season: season-to-date is empty; prev / peak come from the season just finished
    merged.loc[new_season, "form_pts_szn"] = np.nan
    merged.loc[new_season, "form_games_szn"] = 0
    seasons = table.groupby(["player_id", "season"]).agg(_ppg=("form_pts_szn", "last"), _n=("form_games_szn", "max")) \
        .reset_index()
    seasons["_ppg"] = np.where(seasons["_n"] >= 4, seasons["_ppg"], np.nan)
    last = seasons.assign(season=seasons["season"] + 1)[["player_id", "season", "_ppg"]].rename(columns={"_ppg": "_p1"})
    last2 = seasons.assign(season=seasons["season"] + 2)[["player_id", "season", "_ppg"]].rename(columns={"_ppg": "_p2"})
    merged = merged.merge(last, on=["player_id", "season"], how="left").merge(last2, on=["player_id", "season"], how="left")
    merged["form_pts_prev"] = merged["_p1"]
    merged["form_pts_peak2"] = merged[["_p1", "_p2"]].max(axis=1)
    merged["form_games_szn"] = merged["form_games_szn"].fillna(0)
    merged = merged.drop(columns=["_t", "_last_season", "_p1", "_p2"])
    out = frame.drop(columns=[c for c in FORM_FEATURES if c in frame.columns])
    return out.merge(merged, on=["player_id", "season", "week"], how="left")


# --------------------------------------------------------------------------
# named starter
# --------------------------------------------------------------------------
def depth_with_team(seasons, current_season):
    """(season, week, team, gsis_id, position, rank), past seasons cached on disk."""
    import availability
    seasons = sorted({int(s) for s in seasons})
    past = [s for s in seasons if s < current_season]
    parts = []
    if past:
        path = os.path.join(CACHE_DIR, f"depth_team_{past[0]}_{past[-1]}.pkl")
        if os.path.exists(path):
            parts.append(pd.read_pickle(path))
        else:
            old = [s for s in past if s <= availability.OLD_FORMAT_LAST_SEASON]
            new = [s for s in past if s > availability.OLD_FORMAT_LAST_SEASON]
            frames = ([availability._old_depth(old)] if old else []) + ([availability._new_depth(new)] if new else [])
            hist = pd.concat(frames, ignore_index=True)
            hist.to_pickle(path)
            parts.append(hist)
    if current_season in seasons:
        mem = _MEMO.get(("depth_cur", current_season))
        if mem is None:
            mem = availability._new_depth([current_season]) if current_season > availability.OLD_FORMAT_LAST_SEASON \
                else availability._old_depth([current_season])
            _MEMO[("depth_cur", current_season)] = mem
        parts.append(mem)
    d = pd.concat(parts, ignore_index=True)
    return (d.groupby(["season", "week", "team", "gsis_id", "position"], as_index=False)["rank"].min())


_MEMO = {}


def named_starter_table(depth, form_tbl):
    """Per (season, week, team, player): starter flags and the role he inherited."""
    d = depth[depth["position"].isin(STARTER_SLOTS)].copy()
    d["cap"] = d["position"].map(STARTER_SLOTS)
    # re-rank within team-position-week so gaps in the chart don't hide a starter
    d = d.sort_values(["season", "week", "team", "position", "rank"])
    d["r"] = d.groupby(["season", "week", "team", "position"]).cumcount() + 1
    d["starter"] = (d["r"] <= d["cap"]).astype(int)
    d["season"] = d["season"].astype("int64"); d["week"] = d["week"].astype("int64")
    d["_t"] = d["season"] * 100 + d["week"]

    # each player's as-of form (before that week) for "who did he replace"
    q = d[["gsis_id", "_t"]].drop_duplicates().rename(columns={"gsis_id": "player_id"})
    q["_tq"] = q["_t"] - 1
    ft = form_tbl[["player_id", "_t", "form_pts_hl8"]].rename(columns={"_t": "_tq"}).sort_values("_tq")
    q = pd.merge_asof(q.sort_values("_tq"), ft, on="_tq", by="player_id", direction="backward")
    d = d.merge(q[["player_id", "_t", "form_pts_hl8"]].rename(columns={"player_id": "gsis_id"}),
                on=["gsis_id", "_t"], how="left")
    d["form_pts_hl8"] = d["form_pts_hl8"].fillna(0.0)

    # previous chart for the same team (the team's last week before this one)
    team_weeks = d[["team", "_t"]].drop_duplicates().sort_values(["team", "_t"])
    team_weeks["_prev_t"] = team_weeks.groupby("team")["_t"].shift(1)
    d = d.merge(team_weeks, on=["team", "_t"], how="left")
    prev = d[["team", "position", "gsis_id", "_t", "starter", "form_pts_hl8"]].rename(
        columns={"_t": "_prev_t", "starter": "prev_starter", "form_pts_hl8": "prev_pts"})
    d = d.merge(prev[["team", "position", "gsis_id", "_prev_t", "prev_starter"]],
                on=["team", "position", "gsis_id", "_prev_t"], how="left")
    d["prev_starter"] = d["prev_starter"].fillna(0).astype(int)
    has_prev = d["_prev_t"].notna()
    d["ns_new_starter"] = ((d["starter"] == 1) & (d["prev_starter"] == 0) & has_prev).astype(int)
    d["ns_depth_drop"] = ((d["starter"] == 0) & (d["prev_starter"] == 1)).astype(int)

    # starters on the previous chart who aren't starters now: their points are up for grabs
    now = d[["team", "position", "gsis_id", "_t", "starter"]]
    prev_starters = prev[prev["prev_starter"] == 1].merge(
        team_weeks.rename(columns={"_t": "_t_now", "_prev_t": "_prev_t"}), on=["team", "_prev_t"])
    prev_starters = prev_starters.merge(now.rename(columns={"_t": "_t_now", "starter": "now_starter"}),
                                        on=["team", "position", "gsis_id", "_t_now"], how="left")
    gone = prev_starters[prev_starters["now_starter"].fillna(0) == 0]
    vacated = gone.groupby(["team", "position", "_t_now"], as_index=False).agg(
        vac_pts=("prev_pts", "sum"), vac_n=("prev_pts", "size"))
    d = d.merge(vacated.rename(columns={"_t_now": "_t"}), on=["team", "position", "_t"], how="left")
    news = d.groupby(["team", "position", "_t"])["ns_new_starter"].transform("sum").clip(lower=1)
    d["ns_inherited_pts"] = np.where(d["ns_new_starter"] == 1, d["vac_pts"].fillna(0) / news, 0.0)
    d["ns_role_gap"] = np.where(d["ns_new_starter"] == 1, d["ns_inherited_pts"] - d["form_pts_hl8"], 0.0)
    d["ns_is_starter"] = d["starter"]

    # consecutive team weeks as a starter
    d = d.sort_values(["gsis_id", "team", "position", "_t"])
    run_id = (d["starter"] != d.groupby(["gsis_id", "team", "position"])["starter"].shift(1)).cumsum()
    d["ns_weeks_starter"] = np.where(d["starter"] == 1, d.groupby(run_id).cumcount() + 1, 0)

    out = d[["season", "week", "team", "gsis_id"] + NS_FEATURES].rename(columns={"gsis_id": "player_id"})
    # a player listed at two fantasy positions: keep his best (starter) row
    return out.sort_values("ns_is_starter", ascending=False).drop_duplicates(["season", "week", "player_id"])


# --------------------------------------------------------------------------
# entry point used by matchup.features.attach_matchup_features
# --------------------------------------------------------------------------
def attach_form_and_starters(frame, ctx):
    if "form_table" not in ctx:
        ctx["form_table"] = form_table(ctx["player_stats"])
    out = attach_form(frame, ctx["form_table"])
    try:
        if "ns_table" not in ctx:
            seasons = sorted(set(int(s) for s in ctx["seasons"]))
            depth = depth_with_team(seasons, int(ctx.get("current_season") or max(seasons)))
            ctx["ns_table"] = named_starter_table(depth, ctx["form_table"])
        ns = ctx["ns_table"]
        out = out.drop(columns=[c for c in NS_FEATURES if c in out.columns]).merge(
            ns.drop(columns=["team"]), on=["player_id", "season", "week"], how="left")
        for c in NS_FEATURES:
            out[c] = out[c].fillna(0.0)
        ok_ns = True
    except Exception as exc:  # noqa: BLE001  depth charts are optional
        print(f"    ! named-starter features skipped: {exc}")
        ok_ns = False
    return out, {"form": list(FORM_FEATURES), "named_starter": list(NS_FEATURES) if ok_ns else []}


# --------------------------------------------------------------------------
# which positions use these groups, and the "un-shrink" calibration
# --------------------------------------------------------------------------
# Picked on 2024 (models trained 2018-2023, calibration fit on 2023) and checked on
# 2025-2026 (see the notes in matchup/output/form_groups.json):
#   QB  neither group helped (QB gating already handles backups): unchanged
#   RB  long-run form + named starter lowered the error; calibration did not help
#   WR  form + calibration
#   TE  form + calibration
SELECTION_PATH = os.path.join(os.path.dirname(CACHE_DIR), "output", "form_groups.json")
DEFAULT_SELECTION = {
    "groups": {"RB": ["form", "named_starter"], "WR": ["form"], "TE": ["form"]},
    "calibrate": ["WR", "TE"],
    "calibration_seasons": 3,
}


def load_selection():
    import json
    if os.path.exists(SELECTION_PATH):
        with open(SELECTION_PATH) as fh:
            return json.load(fh)
    return DEFAULT_SELECTION


def extra_groups(position, groups, selection=None):
    selection = selection or load_selection()
    return [g for g in selection.get("groups", {}).get(position, []) if groups.get(g)]


def _calibration_matrix(frame, pred):
    pred = np.asarray(pred, dtype=float)
    hl8 = pd.to_numeric(frame.get("form_pts_hl8"), errors="coerce").to_numpy(dtype=float)
    hl8 = np.where(np.isnan(hl8), pred, hl8)
    szn = pd.to_numeric(frame.get("form_pts_szn"), errors="coerce").to_numpy(dtype=float)
    prev = pd.to_numeric(frame.get("form_pts_prev"), errors="coerce").to_numpy(dtype=float)
    games = pd.to_numeric(frame.get("form_games_szn"), errors="coerce").fillna(0).to_numpy(dtype=float)
    szn = np.where(np.isnan(szn), hl8, szn)
    prev = np.where(np.isnan(prev), hl8, prev)
    w = np.clip(games, 0, 8) / 8.0
    return np.c_[pred, hl8, w * szn + (1 - w) * prev]


def fit_calibrator(pos_history, targets, cols, test_season, fit_fn, predict_fn, n_seasons=3, say=None):
    """Linear map from the boosted model's total (+ long-run form) to actual points.

    Fit on honest walk-forward predictions for the `n_seasons` seasons before
    `test_season` (each predicted by a model trained only on seasons before it).
    The trees pull projections toward the middle (stars too low, backups too
    high); this stretches them back out. Returns None when there isn't enough data.
    """
    from sklearn.linear_model import LinearRegression
    parts = []
    seasons = sorted(s for s in pos_history["season"].unique() if s < test_season)[-n_seasons:]
    for season in seasons:
        train = pos_history[pos_history["season"] < season]
        test = pos_history[pos_history["season"] == season]
        if len(train) < 500 or test.empty:
            continue
        pred = predict_fn(fit_fn(train, targets, cols), test)["pred_total"].to_numpy()
        parts.append((test, pred))
    if not parts:
        return None
    X = np.vstack([_calibration_matrix(t, p) for t, p in parts])
    y = np.concatenate([pd.to_numeric(t["league_points"], errors="coerce").fillna(0).to_numpy() for t, _ in parts])
    model = LinearRegression().fit(X, y)
    if say:
        say(f"      calibration on {seasons[0]}-{seasons[-1]}: "
            f"{model.coef_[0]:.2f} x model + {model.coef_[1]:.2f} x form + {model.coef_[2]:.2f} x season ppg "
            f"{model.intercept_:+.2f}")
    return model


def apply_calibration(model, frame, preds):
    """Scale every pred_* channel so the total matches the calibrated total."""
    if model is None or preds.empty:
        return preds
    preds = preds.copy()
    old = preds["pred_total"].to_numpy(dtype=float)
    new = np.clip(model.predict(_calibration_matrix(frame, old)), 0.0, None)
    ratio = np.where(old > 0.5, np.clip(new / np.maximum(old, 1e-9), 0.5, 2.0), 1.0)
    channels = [c for c in preds.columns if c.startswith("pred_") and c != "pred_total"]
    preds[channels] = preds[channels].to_numpy() * ratio[:, None]
    preds["pred_total"] = preds[channels].sum(axis=1)
    return preds
