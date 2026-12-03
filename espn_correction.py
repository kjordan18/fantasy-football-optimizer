"""
ESPN correction model (stacking)
================================

Learns where ESPN's weekly projections run high or low. Per position, a gradient-boosted
model takes ESPN's projection (total + every scoring channel) together with our own
features (player form, opponent, matchup groups, depth chart + injury report) and
predicts the player's actual league points. Two versions are tried:

  direct    predict actual points
  residual  predict (actual - ESPN) and add it back to ESPN

each with absolute-error and squared-error loss. The version/loss is chosen per position
on 2024 only, then tested walk-forward:  train 2019-2024 -> 2025,  2019-2025 -> 2026.

    python espn_correction.py              # download/align ESPN history, backtest, report
    python espn_correction.py --no-save    # backtest only
    python espn_correction.py --fairness   # vs median-shifted ESPN baselines + squared-error refit

Outputs:
  benchmark/output/espn_correction_results.csv   correction vs ESPN vs blend vs ours
  model_cache/espn_correction.pkl                 only for positions that beat ESPN with confidence

    from espn_correction import apply_espn_correction
    rows["espn_correction_proj"] = apply_espn_correction(rows)    # rows need the same feature columns
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

import env_config  # noqa: E402
import espn_benchmark as eb  # noqa: E402
from report import check, done, info, ok, show_table, step, summary_of_warnings, warn  # noqa: E402

POSITIONS = ["QB", "RB", "WR", "TE", "K"]
FIRST_TRAIN = 2019
VALIDATION_SEASON = 2024
CHANNELS = list(eb.CHANNEL_LABELS)
ESPN_FEATURES = ["espn_proj"] + [f"espn_{c}" for c in CHANNELS] + ["espn_minus_avg3"]
MODEL_PATH = os.path.join(PROJECT_DIR, "model_cache", "espn_correction.pkl")
MEAN_MODEL_PATH = os.path.join(PROJECT_DIR, "model_cache", "espn_correction_mean.pkl")
FAIRNESS_PATH = os.path.join(eb.OUTPUT_DIR, "espn_correction_fairness.csv")
RESULTS_PATH = os.path.join(eb.OUTPUT_DIR, "espn_correction_results.csv")
LOSSES = ["absolute_error", "squared_error"]
VERSIONS = ["direct", "residual"]


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def season_weeks(base, current):
    """Regular-season weeks with real results: 1-17 through 2020, 1-18 after; current season = finished weeks."""
    counts = base.groupby(["season", "week"]).size()
    out = []
    for (season, week), n in counts.items():
        season, week = int(season), int(week)
        if season < FIRST_TRAIN or season > current:
            continue
        last = 17 if season <= 2020 else 18
        if week > last:
            continue
        if n < 0.5 * counts.loc[season].median():
            continue
        out.append((season, week))
    return sorted(out)


def build_frame(verbose=True):
    """Every played player-week 2019+ with base + matchup + availability features and ESPN's projection."""
    from matchup.evaluate import build_base_features
    from matchup.features import attach_matchup_features, build_context

    current = int(env_config.SEASON_ID)
    step(1, "ESPN history", "weekly projections 2019 on (cached in benchmark/cache/)")
    base = build_base_features(range(2018, current + 1), verbose=verbose)
    base = base[base["position"].isin(POSITIONS)]
    weeks = season_weeks(base, current)
    espn, sources = eb.load_espn(weeks)
    if espn.empty:
        raise RuntimeError("no ESPN projections")
    by_source = pd.Series(sources).value_counts().to_dict()
    ok(f"{len(espn):,} ESPN projections across {len(sources)} of {len(weeks)} weeks "
       f"({', '.join(f'{v} weeks from {k}' for k, v in by_source.items())})")
    done(1)

    step(2, "Training frame", "base features + matchup groups + depth chart/injuries + ESPN columns")
    ctx = build_context(range(2018, current + 1), current_season=current, verbose=verbose)
    id_map = eb.espn_to_gsis(espn, ctx["rosters"], base)
    players = espn[espn["position"] != "D/ST"].copy()
    players["player_id"] = players["espn_id"].map(id_map)
    espn_cols = ["player_id", "season", "week", "espn_source", "espn_proj"] + [f"espn_{c}" for c in CHANNELS]

    played = base[base["season"] >= FIRST_TRAIN]
    played = played[[(s, w) in set(weeks) for s, w in zip(played["season"], played["week"])]]

    # per-season download / match report
    rows = []
    for season, g in players.groupby("season"):
        p = played[played["season"] == season]
        matched = g.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])
        hit = p.merge(matched[["player_id", "season", "week"]], how="inner")
        rel = p[p["league_points"] >= eb.RELEVANT_POINTS]
        rel_hit = rel.merge(matched[["player_id", "season", "week"]], how="inner")
        rows.append({"season": int(season), "weeks": g["week"].nunique(),
                     "source": "/".join(sorted(g["espn_source"].unique())),
                     "espn_rows": len(g), "espn_ids_matched": f"{g['player_id'].notna().mean():.0%}",
                     "played_player_weeks": len(p), "with_espn": len(hit),
                     "match_rate": f"{len(hit) / max(len(p), 1):.0%}",
                     "match_rate_5plus": f"{len(rel_hit) / max(len(rel), 1):.0%}"})
    match_table = pd.DataFrame(rows)
    show_table(match_table, title="ESPN projections per season and match to nflverse player-weeks",
               headers={"espn_rows": "ESPN rows", "espn_ids_matched": "ids matched",
                        "played_player_weeks": "played", "with_espn": "with ESPN",
                        "match_rate": "match", "match_rate_5plus": "match (5+ pts)"})

    players = players.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])
    info("attaching matchup + availability features ...")
    data, groups = attach_matchup_features(played, ctx)
    if not groups.get("availability"):
        warn("availability features missing")
    data = data.merge(players[espn_cols], on=["player_id", "season", "week"], how="inner")
    data = data.rename(columns={"league_points": "actual"}).reset_index(drop=True)
    avg_cols = [f"own_{c}_avg3" for c in CHANNELS if f"own_{c}_avg3" in data]
    if avg_cols:
        data["own_points_avg3"] = data[avg_cols].sum(axis=1, min_count=1)
        data["espn_minus_avg3"] = data["espn_proj"] - data["own_points_avg3"]
    ok(f"{len(data):,} played player-weeks with ESPN projections and features "
       f"({', '.join(f'{s}: {n:,}' for s, n in data.groupby('season').size().items())})")
    done(2)
    return data, groups, match_table


def feature_list(data, groups, position, selected):
    from matchup.evaluate import base_feature_columns
    pos_df = data[data["position"] == position]
    keep = list(selected.get(position, []))
    if groups.get("availability") and "availability" not in keep:
        keep.append("availability")
    cols = [c for c in ESPN_FEATURES if c in data] + [c for g in keep for c in groups.get(g, [])]
    cols += base_feature_columns(pos_df, position)
    seen, out = set(), []
    for c in cols:
        if c in data and c not in seen:
            seen.add(c)
            out.append(c)
    return out


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def _matrix(df, features, fill=None):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if fill is None:
        fill = X.median().fillna(0.0)
    return X.fillna(fill), fill


def fit(train, features, loss, version):
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, fill = _matrix(train, features)
    y = train["actual"] - (train["espn_proj"] if version == "residual" else 0.0)
    model = HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05, max_depth=4,
                                          l2_regularization=2.0, early_stopping=False, random_state=42)
    model.fit(X, y)
    return {"model": model, "features": features, "fill": fill, "loss": loss, "version": version}


def predict(bundle, df):
    X, _ = _matrix(df, bundle["features"], bundle["fill"])
    pred = bundle["model"].predict(X)
    if bundle["version"] == "residual":
        pred = pred + df["espn_proj"].to_numpy()
    return np.clip(pred, -5, None)


def _relevant(pred, espn):
    return np.maximum(pred, espn) >= eb.RELEVANT_POINTS


def choose_and_test(data, groups, selected, current, losses=LOSSES, step_no=3):
    """Pick loss/version per position on 2024, then walk forward over the test seasons."""
    step(step_no, "Fit, walk-forward", f"choose on {VALIDATION_SEASON} among {', '.join(losses)}; "
         f"test 2025 and {current}")
    choices, preds, val_rows, bundles_for_importance = {}, [], [], {}
    test_seasons = [s for s in range(VALIDATION_SEASON + 1, current + 1) if (data["season"] == s).any()]
    for position in POSITIONS:
        pos = data[data["position"] == position]
        features = feature_list(data, groups, position, selected)
        train = pos[pos["season"].between(FIRST_TRAIN, VALIDATION_SEASON - 1)]
        val = pos[pos["season"] == VALIDATION_SEASON]
        best = None
        for loss in losses:
            for version in VERSIONS:
                p = predict(fit(train, features, loss, version), val)
                rel = _relevant(p, val["espn_proj"].to_numpy())
                mae = float(np.abs(p[rel] - val["actual"].to_numpy()[rel]).mean())
                mae_espn = float(np.abs(val["espn_proj"].to_numpy()[rel] - val["actual"].to_numpy()[rel]).mean())
                val_rows.append({"position": position, "loss": loss, "version": version, "n": int(rel.sum()),
                                 "mae": mae, "mae_espn": mae_espn})
                if best is None or mae < best[0]:
                    best = (mae, loss, version)
        choices[position] = {"loss": best[1], "version": best[2], "features": features}
        info(f"{position:<3} {len(features)} features; chose {best[2]} / {best[1]} (2024 MAE {best[0]:.2f})")
        for season in test_seasons:
            tr = pos[pos["season"].between(FIRST_TRAIN, season - 1)]
            te = pos[pos["season"] == season]
            if te.empty:
                continue
            bundle = fit(tr, features, best[1], best[2])
            if season == VALIDATION_SEASON + 1:
                bundles_for_importance[position] = (bundle, te)
            out = te[["player_id", "season", "week", "position", "actual", "espn_proj"]].copy()
            out["corr_proj"] = predict(bundle, te)
            preds.append(out)
    val_table = pd.DataFrame(val_rows)
    show_table(val_table, title=f"Validation on {VALIDATION_SEASON} (relevant rows; lower is better)",
               headers={"mae": "MAE model", "mae_espn": "MAE ESPN"},
               formats={"mae": "{:.3f}", "mae_espn": "{:.3f}"})
    done(step_no)
    return choices, pd.concat(preds, ignore_index=True), bundles_for_importance


# --------------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------------
def compare(preds):
    step(4, "Correction vs ESPN vs blend vs ours", "same rows as espn_benchmark.py (relevant player-weeks)")
    bench_path = os.path.join(eb.OUTPUT_DIR, "espn_benchmark_player_weeks.csv")
    bench = pd.read_csv(bench_path)
    bench = bench[bench["position"].isin(POSITIONS)]
    frame = bench.merge(preds[["player_id", "season", "week", "corr_proj"]],
                        on=["player_id", "season", "week"], how="left")
    missing = frame["corr_proj"].isna().sum()
    if missing:
        warn(f"{missing:,} benchmark player-weeks have no correction prediction (dropped)")
    frame = frame.dropna(subset=["corr_proj"])
    rel = frame[frame["relevant"].astype(bool)]

    rows = []
    samples = [(str(s), rel[rel["season"] == s]) for s in sorted(rel["season"].unique())]
    samples.append(("combined", rel))
    for label, sample in samples:
        for position in POSITIONS:
            g = sample[sample["position"] == position]
            if g.empty:
                continue
            lo, hi = eb._bootstrap_diff(g, "corr_proj", "espn_proj")
            gap = (g["corr_proj"] - g["actual"]).abs().mean() - (g["espn_proj"] - g["actual"]).abs().mean()
            row = {"sample": label, "position": position, "n": len(g)}
            for name, col in [("corr", "corr_proj"), ("espn", "espn_proj"), ("blend", "blend_proj"),
                              ("ours", "ours_proj")]:
                if col in g and g[col].notna().any():
                    gg = g[g[col].notna()]
                    row[f"mae_{name}"] = (gg[col] - gg["actual"]).abs().mean()
                else:
                    row[f"mae_{name}"] = np.nan
            row.update({
                "gap_vs_espn": gap, "ci95_low": lo, "ci95_high": hi,
                "winner": ("correction" if hi < 0 else "ESPN" if lo > 0 else "too close")
                if not np.isnan(lo) else ("correction" if gap < 0 else "ESPN"),
                "rank_r_corr": eb._rank_corr(g, "corr_proj"), "rank_r_espn": eb._rank_corr(g, "espn_proj"),
                "bias_corr": (g["corr_proj"] - g["actual"]).mean(),
                "bias_espn": (g["espn_proj"] - g["actual"]).mean(),
            })
            rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)
    fmt = {c: "{:.2f}" for c in ["mae_corr", "mae_espn", "mae_blend", "mae_ours", "gap_vs_espn", "ci95_low",
                                 "ci95_high", "rank_r_corr", "rank_r_espn", "bias_corr", "bias_espn"]}
    for label in results["sample"].unique():
        show_table(results[results["sample"] == label],
                   ["position", "n", "mae_corr", "mae_espn", "mae_blend", "mae_ours", "gap_vs_espn",
                    "ci95_low", "ci95_high", "winner", "rank_r_corr", "rank_r_espn", "bias_corr", "bias_espn"],
                   title=f"Relevant player-weeks, {label}",
                   headers={"mae_corr": "MAE corr", "mae_espn": "MAE ESPN", "mae_blend": "MAE blend",
                            "mae_ours": "MAE ours", "gap_vs_espn": "corr-ESPN", "ci95_low": "CI lo",
                            "ci95_high": "CI hi", "rank_r_corr": "rank r corr", "rank_r_espn": "rank r ESPN",
                            "bias_corr": "bias corr", "bias_espn": "bias ESPN"},
                   formats=fmt)
    ok(f"saved {os.path.relpath(RESULTS_PATH, PROJECT_DIR)}")
    done(4)
    return results


def importances(bundles, top=15):
    from sklearn.inspection import permutation_importance
    step(5, "What the correction model uses", f"permutation importance on the 2025 test set (top {top})")
    out = []
    for position, (bundle, test) in bundles.items():
        sample = test.sample(min(3000, len(test)), random_state=42)
        X, _ = _matrix(sample, bundle["features"], bundle["fill"])
        y = sample["actual"] - (sample["espn_proj"] if bundle["version"] == "residual" else 0.0)
        imp = permutation_importance(bundle["model"], X, y, n_repeats=3, random_state=42,
                                     scoring="neg_mean_absolute_error")
        table = (pd.DataFrame({"position": position, "feature": bundle["features"],
                               "mae_increase": imp.importances_mean})
                 .sort_values("mae_increase", ascending=False).head(top).reset_index(drop=True))
        table.insert(1, "rank", range(1, len(table) + 1))
        show_table(table, ["rank", "feature", "mae_increase"], title=f"{position} ({bundle['version']}, "
                   f"{bundle['loss']})", headers={"mae_increase": "MAE increase"},
                   formats={"mae_increase": "{:.3f}"})
        out.append(table)
    done(5)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------
# saving + applying
# --------------------------------------------------------------------------
def save_winners(data, choices, results, current):
    step(6, "Save models that beat ESPN", "combined 2025+2026 CI of (correction - ESPN) must be below 0")
    combined = results[results["sample"] == "combined"]
    winners = combined.loc[combined["ci95_high"] < 0, "position"].tolist()
    if not winners:
        info("no position beats ESPN with confidence; nothing saved")
        done(6)
        return []
    store = {}
    for position in winners:
        c = choices[position]
        train = data[(data["position"] == position) & data["season"].between(FIRST_TRAIN, current)]
        store[position] = fit(train, c["features"], c["loss"], c["version"])
        info(f"{position}: trained on {FIRST_TRAIN}-{current} ({len(train):,} player-weeks)")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    pd.to_pickle({"positions": store, "trained_through": current, "saved": time.strftime("%Y-%m-%d %H:%M")},
                 MODEL_PATH)
    ok(f"saved {os.path.relpath(MODEL_PATH, PROJECT_DIR)} for {', '.join(winners)}")
    done(6)
    return winners


def apply_espn_correction(rows_df, kind="median", path=None):
    """ESPN-corrected projection for upcoming-week rows (NaN where no saved model for that position).

    kind="median": absolute-error models (model_cache/espn_correction.pkl, lowest MAE, runs ~1 pt low)
    kind="mean":   squared-error models (model_cache/espn_correction_mean.pkl, unbiased averages)

    rows_df needs position, espn_proj, espn_<channel> columns and the model's feature columns
    (base + matchup + availability features, as attach_matchup_features produces them).
    """
    if path is None:
        path = MEAN_MODEL_PATH if kind == "mean" else MODEL_PATH
    out = pd.Series(np.nan, index=rows_df.index, dtype=float)
    if not os.path.exists(path):
        return out
    store = pd.read_pickle(path)["positions"]
    df = rows_df.copy()
    if "espn_minus_avg3" not in df:
        avg_cols = [f"own_{c}_avg3" for c in CHANNELS if f"own_{c}_avg3" in df]
        if avg_cols and "espn_proj" in df:
            df["espn_minus_avg3"] = df["espn_proj"] - df[avg_cols].sum(axis=1, min_count=1)
    for position, bundle in store.items():
        mask = (df["position"].astype(str).str.upper() == position) & df["espn_proj"].notna()
        if not mask.any():
            continue
        part = df.loc[mask].copy()
        for col in bundle["features"]:
            if col not in part:
                part[col] = np.nan
        out[mask] = predict(bundle, part)
    return out


# --------------------------------------------------------------------------
# fairness check: how much of the gain is just "predict the median"?
# --------------------------------------------------------------------------
def espn_baselines(data, test_seasons):
    """ESPN x k and ESPN + c per position, fit walk-forward on earlier seasons (rows with ESPN >= 5)."""
    grid = np.round(np.arange(0.50, 1.2001, 0.01), 2)
    out, params = [], []
    for season in test_seasons:
        for position in POSITIONS:
            pos = data[data["position"] == position]
            fit_rows = pos[pos["season"].between(FIRST_TRAIN, season - 1) & (pos["espn_proj"] >= eb.RELEVANT_POINTS)]
            e, a = fit_rows["espn_proj"].to_numpy(), fit_rows["actual"].to_numpy()
            k = grid[int(np.argmin([np.abs(kk * e - a).mean() for kk in grid]))]
            c = float(np.median(a - e))
            params.append({"season": int(season), "position": position, "scale_k": k, "shift_c": c})
            te = pos[pos["season"] == season][["player_id", "season", "week", "espn_proj"]].copy()
            te["espn_scaled"] = k * te["espn_proj"]
            te["espn_shifted"] = te["espn_proj"] + c
            out.append(te.drop(columns="espn_proj"))
    return pd.concat(out, ignore_index=True), pd.DataFrame(params)


def pair_accuracy(frame, col, min_gap=2.0):
    """Within week+position: among pairs whose projections differ by >= min_gap, share where the
    higher-projected player actually scored more (actual ties skipped)."""
    hits = total = 0
    for _, g in frame.groupby(["season", "week", "position"]):
        p, a = g[col].to_numpy(float), g["actual"].to_numpy(float)
        if len(p) < 2:
            continue
        dp = p[:, None] - p[None, :]
        da = a[:, None] - a[None, :]
        mask = (dp >= min_gap) & (da != 0)
        hits += int((mask & (da > 0)).sum())
        total += int(mask.sum())
    return (hits / total if total else np.nan), total


def fairness(save=True, verbose=True):
    start = time.time()
    import json
    from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
    current = int(env_config.SEASON_ID)
    with open(os.path.join(MATCHUP_OUTPUT, "selected_feature_groups.json")) as fh:
        selected = json.load(fh)
    data, groups, _ = build_frame(verbose)
    _, pred_abs, _ = choose_and_test(data, groups, selected, current, losses=["absolute_error"], step_no=3)
    choices_sq, pred_sq, _ = choose_and_test(data, groups, selected, current, losses=["squared_error"], step_no=4)
    test_seasons = sorted(pred_abs["season"].unique())
    base_preds, params = espn_baselines(data, test_seasons)

    step(5, "Fairness check", "same relevant rows as espn_benchmark.py, 2025 + 2026 combined")
    show_table(params, title="ESPN baselines fit on earlier seasons (scale k minimizes MAE; shift = median residual)",
               formats={"scale_k": "{:.2f}", "shift_c": "{:+.2f}"})
    bench = pd.read_csv(os.path.join(eb.OUTPUT_DIR, "espn_benchmark_player_weeks.csv"))
    bench = bench[bench["position"].isin(POSITIONS) & bench["relevant"].astype(bool)]
    keys = ["player_id", "season", "week"]
    frame = (bench.merge(pred_abs[keys + ["corr_proj"]].rename(columns={"corr_proj": "corr_abs"}), on=keys, how="left")
             .merge(pred_sq[keys + ["corr_proj"]].rename(columns={"corr_proj": "corr_sq"}), on=keys, how="left")
             .merge(base_preds, on=keys, how="left"))
    missing = int(frame[["corr_abs", "corr_sq", "espn_scaled"]].isna().any(axis=1).sum())
    if missing:
        warn(f"{missing} relevant rows missing a prediction (dropped)")
    frame = frame.dropna(subset=["corr_abs", "corr_sq", "espn_scaled", "espn_shifted"])

    models = [("ESPN", "espn_proj"), ("ESPN scaled", "espn_scaled"), ("ESPN shifted", "espn_shifted"),
              ("correction (abs)", "corr_abs"), ("correction (squared)", "corr_sq"),
              ("ours (matchup)", "ours_proj"), ("blend", "blend_proj")]
    pair_models = {"espn_proj", "corr_abs", "corr_sq", "blend_proj"}
    rows, ci_rows = [], []
    for position in POSITIONS:
        g = frame[frame["position"] == position]
        for label, col in models:
            gg = g[g[col].notna()]
            row = {"position": position, "model": label, "n": len(gg),
                   "mae": (gg[col] - gg["actual"]).abs().mean(), "bias": (gg[col] - gg["actual"]).mean(),
                   "rank_r": eb._rank_corr(gg, col), "start_sit_acc": np.nan, "pairs": np.nan}
            if col in pair_models:
                row["start_sit_acc"], row["pairs"] = pair_accuracy(gg, col)
            rows.append(row)
        lo, hi = eb._bootstrap_diff(g, "corr_sq", "espn_proj")
        gap = (g["corr_sq"] - g["actual"]).abs().mean() - (g["espn_proj"] - g["actual"]).abs().mean()
        lo_a, hi_a = eb._bootstrap_diff(g, "corr_abs", "espn_scaled")
        gap_a = (g["corr_abs"] - g["actual"]).abs().mean() - (g["espn_scaled"] - g["actual"]).abs().mean()
        ci_rows.append({"position": position, "n": len(g), "sq_minus_espn": gap, "ci95_low": lo, "ci95_high": hi,
                        "winner": "correction (squared)" if hi < 0 else "ESPN" if lo > 0 else "too close",
                        "abs_minus_espn_scaled": gap_a, "ci2_low": lo_a, "ci2_high": hi_a})
    table = pd.DataFrame(rows)
    cis = pd.DataFrame(ci_rows)
    table.to_csv(FAIRNESS_PATH, index=False)
    for position in POSITIONS:
        show_table(table[table["position"] == position],
                   ["model", "n", "mae", "bias", "rank_r", "start_sit_acc", "pairs"],
                   title=f"{position}", headers={"mae": "MAE", "rank_r": "rank r", "start_sit_acc": "start/sit acc"},
                   formats={"mae": "{:.3f}", "bias": "{:+.2f}", "rank_r": "{:.3f}", "start_sit_acc": "{:.1%}",
                            "pairs": "{:.0f}"})
    show_table(cis, title="Week-resampled 95% CI: correction(squared) - ESPN, and correction(abs) - ESPN scaled",
               headers={"sq_minus_espn": "sq-ESPN", "ci95_low": "CI lo", "ci95_high": "CI hi",
                        "abs_minus_espn_scaled": "abs-ESPNxk", "ci2_low": "CI lo", "ci2_high": "CI hi"},
               formats={c: "{:+.3f}" for c in ["sq_minus_espn", "ci95_low", "ci95_high", "abs_minus_espn_scaled",
                                               "ci2_low", "ci2_high"]})
    ok(f"saved {os.path.relpath(FAIRNESS_PATH, PROJECT_DIR)}")
    done(5)

    step(6, "Save mean (squared-error) models", "only positions where correction(squared) beats ESPN, CI below 0")
    winners = cis.loc[cis["ci95_high"] < 0, "position"].tolist()
    if save and winners:
        store = {}
        for position in winners:
            c = choices_sq[position]
            train = data[(data["position"] == position) & data["season"].between(FIRST_TRAIN, current)]
            store[position] = fit(train, c["features"], c["loss"], c["version"])
            info(f"{position}: {c['version']} / {c['loss']}, trained on {FIRST_TRAIN}-{current} ({len(train):,} rows)")
        pd.to_pickle({"positions": store, "trained_through": current, "kind": "mean",
                      "saved": time.strftime("%Y-%m-%d %H:%M")}, MEAN_MODEL_PATH)
        ok(f"saved {os.path.relpath(MEAN_MODEL_PATH, PROJECT_DIR)} for {', '.join(winners)}")
    else:
        info("no position qualifies; nothing saved" if not winners else "--no-save: nothing saved")
    done(6)
    check(True, f"done in {(time.time() - start) / 60:.1f} min", "")
    summary_of_warnings()
    return {"table": table, "cis": cis, "params": params, "winners": winners}


# --------------------------------------------------------------------------
def run(save=True, verbose=True):
    start = time.time()
    import json
    from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
    current = int(env_config.SEASON_ID)
    with open(os.path.join(MATCHUP_OUTPUT, "selected_feature_groups.json")) as fh:
        selected = json.load(fh)
    data, groups, match_table = build_frame(verbose)
    choices, preds, bundles = choose_and_test(data, groups, selected, current)
    results = compare(preds)
    imps = importances(bundles)
    winners = save_winners(data, choices, results, current) if save else []
    check(True, f"done in {(time.time() - start) / 60:.1f} min", "")
    summary_of_warnings()
    return {"match": match_table, "results": results, "importances": imps, "choices": choices,
            "winners": winners}


def main():
    parser = argparse.ArgumentParser(description="Backtest an ESPN correction (stacking) model.")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--fairness", action="store_true",
                        help="compare with median-shifted ESPN baselines and a squared-error refit")
    args = parser.parse_args()
    if args.fairness:
        fairness(save=not args.no_save)
    else:
        run(save=not args.no_save)


if __name__ == "__main__":
    main()
