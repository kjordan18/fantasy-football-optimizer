"""
Backtest: which matchup feature groups actually help?
=====================================================

Uses the same per-scoring-channel models as weekly_projection_model.py
(one gradient-boosted model per channel, summed to league points) and
compares, per position:

  base           your current features (player form + opponent allowances)
  base + <group> one new group at a time
  base + all     every group
  base + chosen  the groups that helped on the validation season (or every
                 group, if that did better on the validation season)

Honest selection: groups are chosen on 2024 (models trained 2018-2023), and
the final numbers are reported on 2025 (models trained 2018-2024), which the
selection never saw.

Outputs (matchup/output/):
  feature_group_backtest.csv    MAE per position x feature set, both seasons
  selected_feature_groups.json  groups kept for each position (used by project_week.py)
  unit_influence.csv            how much each unit/teammate/Vegas factor moves
                                a player's points (points per 1 standard deviation)
  residual_quantiles.json       floor/ceiling spread by position (for project_week.py)
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from matchup.common import FIRST_SEASON, OUTPUT_DIR, CACHE_DIR, ensure_dirs
from matchup.features import GROUP_LABELS, GROUP_ORDER, attach_matchup_features

VAL_TRAIN = list(range(FIRST_SEASON, 2024))
VAL_SEASON = 2024
TEST_TRAIN = list(range(FIRST_SEASON, 2025))
TEST_SEASON = 2025
POSITIONS = ["QB", "RB", "WR", "TE", "K"]
KEEP_PROBABILITY = 0.80      # keep a group if P(it lowers error) >= 80% on 2024


# --------------------------------------------------------------------------
# base features from the main model
# --------------------------------------------------------------------------
def build_base_features(seasons, refresh=False, verbose=True):
    """Player form + opponent allowance features, exactly as weekly_projection_model builds them."""
    import weekly_projection_model as wpm

    ensure_dirs()
    path = os.path.join(CACHE_DIR, f"base_features_{min(seasons)}_{max(seasons)}.pkl")
    if not refresh and os.path.exists(path):
        import time
        if time.time() - os.path.getmtime(path) < 12 * 3600:
            return pd.read_pickle(path)
    if verbose:
        print("    building base player features with weekly_projection_model.py ...")
    raw = wpm.load_weekly_data(list(seasons))
    featured = wpm.add_player_component_features(raw)
    featured.to_pickle(path)
    return featured


def base_feature_columns(df, position):
    import weekly_projection_model as wpm
    cols = wpm.component_feature_columns(df, include_matchup=True)
    if position != "K":
        cols = [c for c in cols if c != "opponent_kicker_points_allowed_avg6"]
    return [c for c in cols if not c.startswith(("use_", "unit_", "vegas_", "tm_"))]


# --------------------------------------------------------------------------
# channel models
# --------------------------------------------------------------------------
def fit_channels(train, targets, features):
    X = train[features].apply(pd.to_numeric, errors="coerce")
    fill = X.median().fillna(0.0)
    X = X.fillna(fill)
    models = {}
    for target in targets:
        if target not in train:
            continue
        y = pd.to_numeric(train[target], errors="coerce").fillna(0.0)
        if y.nunique() <= 1:
            continue
        model = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=100, max_depth=3, l2_regularization=2.0, random_state=42,
        )
        models[target] = model.fit(X, y)
    return {"features": features, "fill": fill, "models": models}


def predict_channels(bundle, frame):
    X = frame[bundle["features"]].apply(pd.to_numeric, errors="coerce").fillna(bundle["fill"])
    preds = pd.DataFrame(index=frame.index)
    for target, model in bundle["models"].items():
        preds[f"pred_{target}"] = model.predict(X)
    preds["pred_total"] = preds.sum(axis=1)
    return preds


def _bootstrap(improvement_by_week, rng, samples=2000):
    values = improvement_by_week.to_numpy()
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return np.quantile(draws, 0.025), np.quantile(draws, 0.975), (draws > 0).mean()


def run_season(data, position, groups, train_seasons, test_season, feature_sets, rng):
    import weekly_projection_model as wpm
    pos_df = data[data["position"] == position]
    train = pos_df[pos_df["season"].isin(train_seasons)]
    test = pos_df[pos_df["season"] == test_season]
    if len(train) < 50 or test.empty:
        return [], {}
    targets = wpm.POSITION_COMPONENTS[position]
    base_cols = base_feature_columns(pos_df, position)
    actual = test["league_points"].to_numpy(dtype=float)
    results, preds = [], {}
    base_err = None
    for name, extra_groups in feature_sets.items():
        cols = base_cols + [c for g in extra_groups for c in groups[g]]
        bundle = fit_channels(train, targets, cols)
        pred = predict_channels(bundle, test)["pred_total"].to_numpy()
        err = np.abs(actual - pred)
        preds[name] = pred
        if base_err is None:
            base_err = err
        imp = pd.Series(base_err - err).groupby(test["week"].to_numpy()).mean()
        lo, hi, p_better = _bootstrap(imp, rng)
        results.append({
            "position": position, "season": test_season, "feature_set": name,
            "groups": "+".join(extra_groups) or "-", "n_player_weeks": len(test),
            "mae": err.mean(), "improvement_vs_base": base_err.mean() - err.mean(),
            "ci95_low": lo, "ci95_high": hi, "prob_better": p_better,
        })
    return results, preds


def unit_influence(data, groups, oos_residuals):
    """Points per 1 SD of each interpretable factor, from out-of-sample base residuals."""
    factors = {
        "vegas_implied_total": "Team implied total (Vegas)",
        "vegas_spread": "Point spread (favored +)",
        "unit_own_off_sack_hit": "Own OL: pressure allowed (higher = worse OL)",
        "unit_own_off_stuff": "Own OL: run stuffs allowed (higher = worse)",
        "unit_own_off_pass_epa": "Own pass offense",
        "unit_own_off_rush_epa": "Own run game",
        "unit_own_off_pos_target_epa": "Own receiving room at this position",
        "unit_opp_def_sack_hit": "Opp pass rush (higher = better rush)",
        "unit_opp_def_pass_epa": "Opp pass D (higher = more allowed)",
        "unit_opp_def_rush_epa": "Opp run D (higher = more allowed)",
        "unit_opp_def_pos_target_epa": "Opp coverage vs this position (higher = more allowed)",
        "unit_opp_off_pass_epa": "Opponent's passing offense (shootout risk)",
        "tm_vacated_targets": "Teammate targets vacated by injuries",
        "tm_vacated_carries": "Teammate carries vacated",
        "tm_qb_rating": "Starting QB rating",
        "tm_qb_rating_vs_usual": "Starter vs usual QB",
        "rest_advantage": "Rest advantage (days)",
        "tz_shift": "Time zones traveled",
        "use_snap_share_avg3": "Snap share (last 3)",
    }
    frame = data.loc[oos_residuals.index].copy()
    frame["resid"] = oos_residuals
    rows = []
    for position in POSITIONS:
        sub = frame[frame["position"] == position]
        for col, label in factors.items():
            if col not in sub or (position in ("QB", "K") and "pos_target" in col):
                continue
            x = pd.to_numeric(sub[col], errors="coerce")
            ok = x.notna() & sub["resid"].notna()
            if ok.sum() < 100 or x[ok].std() == 0:
                continue
            z = (x[ok] - x[ok].mean()) / x[ok].std()
            y = sub.loc[ok, "resid"]
            slope = (z * y).sum() / (z * z).sum()
            se = np.sqrt(((y - slope * z) ** 2).sum() / (ok.sum() - 2) / (z * z).sum())
            rows.append({
                "position": position, "factor": col, "label": label,
                "points_per_sd": slope, "ci95_low": slope - 1.96 * se, "ci95_high": slope + 1.96 * se,
                "significant": abs(slope) > 1.96 * se, "n": int(ok.sum()),
            })
    return pd.DataFrame(rows)


def run_backtest(base_features, ctx, verbose=True, report=None):
    """Full selection-then-test backtest. Returns (results_df, selected, influence_df)."""
    ensure_dirs()
    rng = np.random.default_rng(42)
    say = print if verbose else (lambda *a, **k: None)
    data = base_features[base_features["season"].between(FIRST_SEASON, TEST_SEASON)].copy()
    data = data[data["position"].isin(POSITIONS)]
    data, groups = attach_matchup_features(data, ctx)
    data = data.reset_index(drop=True)

    singles = {"base": []}
    singles.update({f"+{g}": [g] for g in GROUP_ORDER})
    singles["+all"] = list(GROUP_ORDER)

    all_rows = []
    selected = {}
    residual_q = {}
    oos_resid = []
    for position in POSITIONS:
        say(f"    {position}: choosing groups on {VAL_SEASON} ...")
        val_rows, val_preds = run_season(data, position, groups, VAL_TRAIN, VAL_SEASON, singles, rng)
        keep = [r["groups"] for r in val_rows
                if r["feature_set"].startswith("+") and r["feature_set"] != "+all"
                and r["improvement_vs_base"] > 0 and r["prob_better"] >= KEEP_PROBABILITY]
        # the kept groups vs every group, still judged on 2024 only
        val_all = next((r["mae"] for r in val_rows if r["feature_set"] == "+all"), np.inf)
        if keep and keep != list(GROUP_ORDER):
            combo_rows, _ = run_season(data, position, groups, VAL_TRAIN, VAL_SEASON,
                                       {"base": [], "chosen": keep}, rng)
            val_combo = combo_rows[-1]["mae"]
            val_rows.append(combo_rows[-1])
        else:
            val_combo = np.inf if not keep else val_all
        if val_all < val_combo:
            keep = list(GROUP_ORDER)
        selected[position] = keep
        all_rows.extend(val_rows)

        test_sets = dict(singles)
        test_sets["chosen"] = keep
        say(f"    {position}: kept {', '.join(keep) or 'nothing'}; testing on {TEST_SEASON} ...")
        test_rows, test_preds = run_season(data, position, groups, TEST_TRAIN, TEST_SEASON, test_sets, rng)
        all_rows.extend(test_rows)

        # residual spread of the chosen model (floor/ceiling) and base residuals (influence)
        test_idx = data.index[(data["position"] == position) & (data["season"] == TEST_SEASON)]
        val_idx = data.index[(data["position"] == position) & (data["season"] == VAL_SEASON)]
        actual_test = data.loc[test_idx, "league_points"].to_numpy(dtype=float)
        chosen_pred = test_preds.get("chosen")
        if chosen_pred is not None:
            resid = actual_test - chosen_pred
            buckets = pd.qcut(chosen_pred, 4, labels=False, duplicates="drop")
            edges = list(np.quantile(chosen_pred, [0.25, 0.5, 0.75]))
            residual_q[position] = {
                "edges": edges,
                "q10": [float(np.quantile(resid[buckets == b], 0.10)) for b in sorted(set(buckets))],
                "q90": [float(np.quantile(resid[buckets == b], 0.90)) for b in sorted(set(buckets))],
            }
        if "base" in val_preds:
            oos_resid.append(pd.Series(
                data.loc[val_idx, "league_points"].to_numpy(dtype=float) - val_preds["base"], index=val_idx))
        if "base" in test_preds:
            oos_resid.append(pd.Series(actual_test - test_preds["base"], index=test_idx))

    results = pd.DataFrame(all_rows)
    influence = unit_influence(data, groups, pd.concat(oos_resid)) if oos_resid else pd.DataFrame()

    results.to_csv(os.path.join(OUTPUT_DIR, "feature_group_backtest.csv"), index=False)
    influence.to_csv(os.path.join(OUTPUT_DIR, "unit_influence.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "selected_feature_groups.json"), "w") as fh:
        json.dump(selected, fh, indent=2)
    with open(os.path.join(OUTPUT_DIR, "residual_quantiles.json"), "w") as fh:
        json.dump(residual_q, fh, indent=2)
    return results, selected, influence


def summary_table(results):
    """Compact 2025 table: MAE per position for each feature set."""
    test = results[results["season"] == TEST_SEASON]
    table = test.pivot_table(index="feature_set", columns="position", values="mae")
    order = ["base"] + [f"+{g}" for g in GROUP_ORDER] + ["+all", "chosen"]
    table = table.reindex([o for o in order if o in table.index])
    labels = {"base": "Current model", "+all": "+ every group", "chosen": "Chosen for each position"}
    labels.update({f"+{g}": f"+ {GROUP_LABELS[g]}" for g in GROUP_ORDER})
    table.index = pd.Index([labels.get(i, i) for i in table.index], name="feature set")
    return table[[p for p in POSITIONS if p in table.columns]]


if __name__ == "__main__":
    from matchup.features import build_context
    ctx = build_context(range(FIRST_SEASON, 2027))
    base = build_base_features(range(FIRST_SEASON, 2027))
    results, selected, influence = run_backtest(base, ctx)
    print(summary_table(results).round(3).to_string())
    print(json.dumps(selected, indent=2))
