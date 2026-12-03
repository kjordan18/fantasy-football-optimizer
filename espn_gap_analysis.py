"""
Where does ESPN beat us, and why?  (ESPN as a diagnostic only, never a model input)
==================================================================================

Lines up ESPN's weekly projections (2019 on, cached by espn_benchmark.py) with our
own walk-forward matchup-model projections (each season predicted only from earlier
seasons, 2020 on) and the real results, then asks four questions:

  a. Gap explainer     what in our own data explains (ESPN - ours)? And is the part
                       of the gap we can explain actually right, i.e. does it also
                       predict (actual - ours)?
  b. Error by situation our MAE vs ESPN's by segment (early season, rookies, team
                       changers, injury returns, QB changes, promoted backups,
                       TD-dependent players, home/away, favorites, dome/weather,
                       practice participation), ranked by how much of ESPN's total
                       edge each segment holds.
  c. Biggest misses    the 50 player-weeks where ESPN beat us by the most, tagged.
  d. Our own features  permutation importance (whole groups and single features)
                       of the matchup model on the 2025 and 2026 walk-forward tests.

    python espn_gap_analysis.py

Outputs: benchmark/output/gap_segments.csv, gap_flag_bias.csv, gap_explainer.csv,
gap_explainer_features.csv, gap_biggest_misses.csv, gap_feature_importance.csv,
gap_player_weeks.csv
"""

import json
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
from espn_correction import season_weeks  # noqa: E402
from report import done, info, ok, show_table, step, summary_of_warnings, warn  # noqa: E402

POSITIONS = ["QB", "RB", "WR", "TE", "K"]
FIRST_TEST = 2020                 # first season we can predict walk-forward (train 2018-2019)
OUT = eb.OUTPUT_DIR
RNG = np.random.default_rng(42)

FLAG_LABELS = {
    "flag_early_season": "Weeks 1-4",
    "flag_rookie": "Rookie",
    "flag_new_team": "Changed teams since last season",
    "flag_back_from_missed": "First game back after missing one",
    "flag_new_qb": "New starting QB on his team",
    "flag_promoted": "Depth rank improved this week",
    "flag_td_dependent": "TD-dependent (>=40% of recent pts from TDs)",
    "flag_yardage_player": "Yardage player (<=15% of recent pts from TDs)",
    "flag_home": "Home game",
    "flag_away": "Away game",
    "flag_big_favorite": "Team favored by 7+",
    "flag_big_underdog": "Team underdog by 7+",
    "flag_dome": "Dome / closed roof",
    "flag_bad_weather": "Outdoors, wind 15+ mph or temp <= 32F",
    "flag_questionable": "Listed questionable (or worse) on the injury report",
    "flag_practice_dnp": "Last practice: did not participate",
    "flag_practice_limited": "Last practice: limited",
    "flag_practice_full_listed": "On report, last practice full",
    "flag_low_history": "Fewer than 8 career games before this week",
    "flag_teammate_vacated": "Teammates out: 6+ targets/carries vacated",
}


# --------------------------------------------------------------------------
# a week-resampled CI helper
# --------------------------------------------------------------------------
def week_ci(values, keys, samples=1000):
    """95% CI of the mean of `values` resampling whole weeks (keys = season, week)."""
    per_week = pd.Series(values).groupby([k.to_numpy() for k in keys]).agg(["sum", "count"])
    if len(per_week) < 3:
        return np.nan, np.nan
    idx = RNG.integers(0, len(per_week), size=(samples, len(per_week)))
    s, c = per_week["sum"].to_numpy(), per_week["count"].to_numpy()
    draws = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_everything(verbose=True):
    import nflreadpy as nfl
    from matchup.evaluate import build_base_features
    from matchup.features import attach_matchup_features, build_context

    current = int(env_config.SEASON_ID)
    step(1, "Data", "ESPN history, our walk-forward projections, features")
    base = build_base_features(range(2018, current + 1), verbose=verbose)
    base = base[base["position"].isin(POSITIONS)]
    weeks = [(s, w) for s, w in season_weeks(base, current) if s >= FIRST_TEST]
    espn, sources = eb.load_espn(weeks)
    ok(f"ESPN: {len(espn):,} projections across {len(sources)} weeks (cache)")
    ctx = build_context(range(2018, current + 1), current_season=current, verbose=verbose)

    test_seasons = sorted({s for s, _ in weeks})
    ours = eb.matchup_model_predictions(base, ctx, test_seasons)
    ok(f"our walk-forward projections: {len(ours):,} player-weeks ({test_seasons[0]}-{test_seasons[-1]})")

    id_map = eb.espn_to_gsis(espn, ctx["rosters"], base)
    players = espn[espn["position"] != "D/ST"].copy()
    players["player_id"] = players["espn_id"].map(id_map)
    players = players.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])

    played = base[[(s, w) in set(weeks) for s, w in zip(base["season"], base["week"])]]
    feats, groups = attach_matchup_features(played, ctx)
    frame = (feats.rename(columns={"league_points": "actual"})
             .merge(ours[["player_id", "season", "week", "matchup_proj"]], on=["player_id", "season", "week"])
             .merge(players[["player_id", "season", "week", "espn_proj"]], on=["player_id", "season", "week"])
             .rename(columns={"matchup_proj": "ours"}))
    frame = frame.rename(columns={"espn_proj": "espn"}).reset_index(drop=True)
    frame["relevant"] = frame[["ours", "espn"]].max(axis=1) >= eb.RELEVANT_POINTS
    ok(f"{len(frame):,} player-weeks with ours + ESPN + actual ({int(frame['relevant'].sum()):,} relevant)")
    try:
        players_db = nfl.load_players().to_pandas()[["gsis_id", "rookie_season"]].dropna(subset=["gsis_id"])
    except Exception as exc:  # noqa: BLE001
        warn(f"player database unavailable ({exc}); rookie flag from first appearance")
        players_db = None
    frame = add_flags(frame, base, ctx, players_db, current)
    done(1)
    return frame, groups, base, ctx, current


def add_flags(frame, base, ctx, players_db, current):
    f = frame
    f["flag_early_season"] = (f["week"] <= 4).astype(int)

    # rookie
    if players_db is not None:
        rs = dict(zip(players_db["gsis_id"], players_db["rookie_season"]))
        f["flag_rookie"] = (f["player_id"].map(rs) == f["season"]).astype(int)
    else:
        first = base.groupby("player_id")["season"].min()
        f["flag_rookie"] = ((f["player_id"].map(first) == f["season"]) & (f["season"] > 2018)).astype(int)

    # changed teams: this week's team vs his most frequent team last season
    last_team = (base.groupby(["player_id", "season"])["team"].agg(lambda s: s.mode().iloc[0]).reset_index()
                 .assign(season=lambda d: d["season"] + 1).rename(columns={"team": "prev_team"}))
    f = f.merge(last_team, on=["player_id", "season"], how="left")
    f["flag_new_team"] = (f["prev_team"].notna() & (f["prev_team"] != f["team"])).astype(int)

    # first game back: missed his team's previous game this season
    team_weeks = base.groupby(["team", "season"])["week"].apply(lambda s: sorted(set(s))).to_dict()
    appeared = set(zip(base["player_id"], base["season"], base["week"]))
    first_week = base.groupby(["player_id", "season"])["week"].min().to_dict()

    def back(row):
        tw = team_weeks.get((row["team"], row["season"]), [])
        prev = [w for w in tw if w < row["week"]]
        if not prev or first_week.get((row["player_id"], row["season"]), 99) >= row["week"]:
            return 0
        return int((row["player_id"], row["season"], prev[-1]) not in appeared)
    f["flag_back_from_missed"] = f[["player_id", "season", "week", "team"]].apply(back, axis=1)

    f["flag_new_qb"] = (pd.to_numeric(f.get("tm_qb_change"), errors="coerce") > 0).astype(int) \
        if "tm_qb_change" in f else 0

    # promoted: depth rank better than his previous week's
    try:
        import availability
        table = availability.availability_table(sorted(f["season"].unique()), current)
        table = table.sort_values(["gsis_id", "season", "week"])
        table["prev_rank"] = table.groupby(["gsis_id", "season"])["avail_depth_rank"].shift(1)
        f = f.merge(table[["gsis_id", "season", "week", "prev_rank"]].rename(columns={"gsis_id": "player_id"}),
                    on=["player_id", "season", "week"], how="left")
        f["flag_promoted"] = (f["avail_depth_rank"] < f["prev_rank"]).astype(int)
    except Exception as exc:  # noqa: BLE001
        warn(f"promoted-backup flag skipped ({exc})")
        f["flag_promoted"] = 0

    # TD dependence over the last 6 games
    td = [c for c in ["own_passing_td_points_avg6", "own_rushing_td_points_avg6", "own_receiving_td_points_avg6"] if c in f]
    allc = [c for c in f.columns if c.startswith("own_") and c.endswith("_points_avg6")]
    tot = f[allc].sum(axis=1)
    share = (f[td].sum(axis=1) / tot.where(tot > 1)).astype(float)
    f["td_share_avg6"] = share
    f["flag_td_dependent"] = ((share >= 0.40) & (f["position"] != "K")).astype(int)
    f["flag_yardage_player"] = ((share <= 0.15) & (f["position"] != "K")).astype(int)

    # home / away, favorites, dome / weather
    home = pd.to_numeric(f.get("is_home"), errors="coerce")
    f["flag_home"] = (home == 1).astype(int)
    f["flag_away"] = (home == 0).astype(int)
    spread = pd.to_numeric(f.get("vegas_spread"), errors="coerce")
    f["flag_big_favorite"] = (spread >= 7).astype(int)
    f["flag_big_underdog"] = (spread <= -7).astype(int)
    f["flag_dome"] = (pd.to_numeric(f.get("dome"), errors="coerce") == 1).astype(int)
    sched = ctx["schedules"]
    wx_cols = [c for c in ["temp", "wind"] if c in sched]
    if wx_cols:
        s = sched[sched["game_type"] == "REG"]
        wx = pd.concat([s[["season", "week", "home_team"] + wx_cols].rename(columns={"home_team": "team"}),
                        s[["season", "week", "away_team"] + wx_cols].rename(columns={"away_team": "team"})])
        wx = wx.rename(columns={c: f"wx_{c}" for c in wx_cols})
        f = f.merge(wx.drop_duplicates(["season", "week", "team"]), on=["season", "week", "team"], how="left")
        cold = pd.to_numeric(f["wx_temp"], errors="coerce") <= 32 if "wx_temp" in f else False
        windy = pd.to_numeric(f["wx_wind"], errors="coerce") >= 15 if "wx_wind" in f else False
        f["flag_bad_weather"] = ((f["flag_dome"] == 0) & (cold | windy)).astype(int)
    else:
        f["flag_bad_weather"] = 0

    # injury report + practice participation (final practice report of the week)
    f["flag_questionable"] = (pd.to_numeric(f.get("avail_injury_status"), errors="coerce") >= 1).astype(int)
    inj = ctx.get("injuries")
    if inj is not None and "practice_status" in inj:
        inj = inj[inj["game_type"] == "REG"].copy()
        p = inj["practice_status"].astype(str).str.lower()
        inj["practice_code"] = np.select([p.str.contains("did not"), p.str.contains("limited"),
                                          p.str.contains("full")], [2, 1, 0], default=np.nan)
        pr = (inj.dropna(subset=["practice_code"]).groupby(["gsis_id", "season", "week"])["practice_code"].max()
              .reset_index().rename(columns={"gsis_id": "player_id"}))
        f = f.merge(pr, on=["player_id", "season", "week"], how="left")
        f["flag_practice_dnp"] = (f["practice_code"] == 2).astype(int)
        f["flag_practice_limited"] = (f["practice_code"] == 1).astype(int)
        f["flag_practice_full_listed"] = (f["practice_code"] == 0).astype(int)
    else:
        warn("no practice_status in the injury data; practice flags skipped")
        f["practice_code"] = np.nan
        for c in ["flag_practice_dnp", "flag_practice_limited", "flag_practice_full_listed"]:
            f[c] = 0

    f["flag_low_history"] = (pd.to_numeric(f["games_played_prior"], errors="coerce") < 8).astype(int)
    vac = [c for c in ["tm_vacated_targets", "tm_vacated_carries"] if c in f]
    f["flag_teammate_vacated"] = (f[vac].fillna(0).max(axis=1) >= 6).astype(int) if vac else 0
    return f


# --------------------------------------------------------------------------
# b. segments
# --------------------------------------------------------------------------
def segments(rel):
    step(2, "Error by situation", "relevant player-weeks; edge = ESPN's total advantage (rows x MAE gap)")
    rel = rel.copy()
    rel["edge"] = (rel["ours"] - rel["actual"]).abs() - (rel["espn"] - rel["actual"]).abs()   # >0: ESPN better
    rows, bias_rows = [], []
    for position in POSITIONS + ["ALL"]:
        g = rel if position == "ALL" else rel[rel["position"] == position]
        total_edge = g["edge"].sum()
        for flag, label in FLAG_LABELS.items():
            s = g[g[flag] == 1]
            if len(s) < 30:
                continue
            lo, hi = week_ci(s["edge"].to_numpy(), [s["season"], s["week"]])
            rows.append({
                "position": position, "segment": label, "flag": flag, "n": len(s),
                "share_of_rows": len(s) / len(g),
                "mae_ours": (s["ours"] - s["actual"]).abs().mean(), "mae_espn": (s["espn"] - s["actual"]).abs().mean(),
                "gap": s["edge"].mean(), "ci95_low": lo, "ci95_high": hi,
                "espn_better": bool(lo > 0), "edge_points": s["edge"].sum(),
                "share_of_espn_edge": s["edge"].sum() / total_edge if total_edge > 0 else np.nan,
                # who's right when ESPN moves away from us in this segment?
                "avg_espn_minus_ours": (s["espn"] - s["ours"]).mean(),
                "avg_actual_minus_ours": (s["actual"] - s["ours"]).mean(),
                "avg_actual_minus_espn": (s["actual"] - s["espn"]).mean(),
            })
        overall = {"position": position, "segment": "ALL relevant", "flag": "", "n": len(g), "share_of_rows": 1.0,
                   "mae_ours": (g["ours"] - g["actual"]).abs().mean(), "mae_espn": (g["espn"] - g["actual"]).abs().mean(),
                   "gap": g["edge"].mean(), "edge_points": total_edge, "share_of_espn_edge": 1.0}
        bias_rows.append(overall)
    seg = pd.DataFrame(rows)
    seg.to_csv(os.path.join(OUT, "gap_segments.csv"), index=False)
    pd.DataFrame(bias_rows).to_csv(os.path.join(OUT, "gap_flag_bias.csv"), index=False)

    fmt = {"mae_ours": "{:.2f}", "mae_espn": "{:.2f}", "gap": "{:+.2f}", "ci95_low": "{:+.2f}", "ci95_high": "{:+.2f}",
           "share_of_espn_edge": "{:.0%}", "share_of_rows": "{:.0%}", "avg_espn_minus_ours": "{:+.2f}",
           "avg_actual_minus_ours": "{:+.2f}", "edge_points": "{:,.0f}"}
    hdr = {"share_of_rows": "rows %", "mae_ours": "MAE ours", "mae_espn": "MAE ESPN", "gap": "gap",
           "ci95_low": "CI lo", "ci95_high": "CI hi", "edge_points": "edge pts",
           "share_of_espn_edge": "of ESPN edge", "avg_espn_minus_ours": "ESPN-ours",
           "avg_actual_minus_ours": "actual-ours"}
    cols = ["segment", "n", "share_of_rows", "mae_ours", "mae_espn", "gap", "ci95_low", "ci95_high",
            "share_of_espn_edge", "avg_espn_minus_ours", "avg_actual_minus_ours"]
    overall = pd.DataFrame(bias_rows)
    show_table(overall, ["position", "n", "mae_ours", "mae_espn", "gap", "edge_points"],
               title="Overall (relevant player-weeks; gap = our MAE - ESPN's)", headers=hdr, formats=fmt)
    for position in ["ALL"] + POSITIONS:
        t = seg[seg["position"] == position].sort_values("edge_points", ascending=False)
        show_table(t, cols, title=f"{position}: segments ranked by ESPN's edge (points)", headers=hdr, formats=fmt,
                   max_rows=25)
    info("gap: + = ESPN better. 'of ESPN edge' = segment's share of ESPN's total edge (segments overlap). "
         "ESPN-ours vs actual-ours: if they match in sign and size, ESPN's adjustment in that situation is right.")
    done(2)
    return seg


# --------------------------------------------------------------------------
# a. gap explainer
# --------------------------------------------------------------------------
def gap_explainer(rel, groups):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from matchup.evaluate import base_feature_columns

    step(3, "Gap explainer", "what in our data explains (ESPN - ours), and is that part right?")
    flag_cols = list(FLAG_LABELS) + ["td_share_avg6", "practice_code"]
    summary, imps = [], []
    for position in POSITIONS:
        g = rel[rel["position"] == position].reset_index(drop=True)
        feats = base_feature_columns(g, position) + [c for grp in groups.values() for c in grp] + flag_cols
        feats = list(dict.fromkeys(c for c in feats if c in g))
        X = g[feats].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median()).fillna(0.0)
        y = (g["espn"] - g["ours"]).to_numpy()
        oof = np.full(len(g), np.nan)
        for season in sorted(g["season"].unique()):
            tr, te = g["season"] != season, g["season"] == season
            if tr.sum() < 200:
                continue
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                              l2_regularization=2.0, random_state=42).fit(X[tr], y[tr])
            oof[te.to_numpy()] = m.predict(X[te])
        ok_rows = ~np.isnan(oof)
        r2 = 1 - np.nanvar(y[ok_rows] - oof[ok_rows]) / np.nanvar(y[ok_rows])
        resid = (g["actual"] - g["ours"]).to_numpy()

        def slope(idx, x):
            xx, yy = x[idx], resid[idx]
            return np.polyfit(xx, yy, 1)[0] if np.std(xx) > 0 else np.nan
        weeks = g.loc[ok_rows].groupby(["season", "week"]).indices
        week_idx = [np.flatnonzero(ok_rows)[v] for v in weeks.values()]
        all_idx = np.concatenate(week_idx)
        b_expl, b_total = slope(all_idx, oof), slope(all_idx, y)
        boots_e, boots_t = [], []
        for _ in range(500):
            pick = np.concatenate([week_idx[i] for i in RNG.integers(0, len(week_idx), len(week_idx))])
            boots_e.append(slope(pick, oof))
            boots_t.append(slope(pick, y))
        unexpl = y - oof
        b_unexpl = slope(all_idx, unexpl)
        summary.append({
            "position": position, "n": int(ok_rows.sum()), "gap_sd": float(np.std(y[ok_rows])),
            "r2_gap_explained": r2,
            "slope_total_gap": b_total, "total_ci_low": np.nanquantile(boots_t, .025), "total_ci_high": np.nanquantile(boots_t, .975),
            "slope_explained_gap": b_expl, "expl_ci_low": np.nanquantile(boots_e, .025), "expl_ci_high": np.nanquantile(boots_e, .975),
            "slope_unexplained_gap": b_unexpl,
        })
        # importance: fit without 2025, permute on 2025
        test_season = 2025 if (g["season"] == 2025).any() else g["season"].max()
        tr, te = g["season"] != test_season, g["season"] == test_season
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                          l2_regularization=2.0, random_state=42).fit(X[tr], y[tr])
        Xs, ys = X[te], y[te.to_numpy()]
        if len(Xs) > 3000:
            pick = RNG.choice(len(Xs), 3000, replace=False)
            Xs, ys = Xs.iloc[pick], ys[pick]
        imp = permutation_importance(m, Xs, ys, n_repeats=3, random_state=42, scoring="neg_mean_absolute_error")
        # direction: correlation of the feature with the gap and with our residual
        corr_gap = X.corrwith(pd.Series(y), method="spearman")
        corr_res = X.corrwith(pd.Series(resid), method="spearman")
        t = pd.DataFrame({"position": position, "feature": feats, "importance": imp.importances_mean,
                          "corr_with_gap": corr_gap.reindex(feats).to_numpy(),
                          "corr_with_our_miss": corr_res.reindex(feats).to_numpy()})
        imps.append(t.sort_values("importance", ascending=False).head(20))
    summ = pd.DataFrame(summary)
    imp_df = pd.concat(imps, ignore_index=True)
    summ.to_csv(os.path.join(OUT, "gap_explainer.csv"), index=False)
    imp_df.to_csv(os.path.join(OUT, "gap_explainer_features.csv"), index=False)
    f2 = {c: "{:+.2f}" for c in summ.columns if c.startswith(("slope", "total_ci", "expl_ci"))}
    f2.update({"gap_sd": "{:.2f}", "r2_gap_explained": "{:.0%}"})
    show_table(summ, title="How much of (ESPN - ours) our own data explains, and who's right",
               headers={"gap_sd": "gap sd", "r2_gap_explained": "R2 explained (out of season)",
                        "slope_total_gap": "slope total", "total_ci_low": "lo", "total_ci_high": "hi",
                        "slope_explained_gap": "slope explained", "expl_ci_low": "lo", "expl_ci_high": "hi",
                        "slope_unexplained_gap": "slope unexplained"}, formats=f2)
    info("slope = how far actual moves from ours per point of the gap (1 = ESPN fully right, 0 = ESPN's move is noise).")
    info("'explained' = the part of ESPN's disagreement our own features can predict: if its slope is ~1, "
         "we already have the data and just under-use it; the 'unexplained' part is information we don't have.")
    for position in POSITIONS:
        show_table(imp_df[imp_df["position"] == position].head(10),
                   ["feature", "importance", "corr_with_gap", "corr_with_our_miss"],
                   title=f"{position}: features that explain where ESPN differs from us",
                   headers={"importance": "MAE incr", "corr_with_gap": "r gap", "corr_with_our_miss": "r our miss"},
                   formats={"importance": "{:.3f}", "corr_with_gap": "{:+.2f}", "corr_with_our_miss": "{:+.2f}"})
    done(3)
    return summ, imp_df


# --------------------------------------------------------------------------
# c. biggest misses
# --------------------------------------------------------------------------
def biggest_misses(rel, n=50):
    step(4, "Biggest misses", f"the {n} player-weeks where ESPN beat us by the most")
    r = rel.copy()
    r["espn_beat_us_by"] = (r["ours"] - r["actual"]).abs() - (r["espn"] - r["actual"]).abs()
    top = r.sort_values("espn_beat_us_by", ascending=False).head(n).copy()
    top["flags"] = top[list(FLAG_LABELS)].apply(
        lambda row: ", ".join(k.replace("flag_", "") for k, v in row.items() if v == 1), axis=1)
    cols = ["player_name", "season", "week", "team", "position", "ours", "espn", "actual", "espn_beat_us_by",
            "avail_depth_rank", "avail_injury_status", "practice_code", "flags"]
    cols = [c for c in cols if c in top]
    top[cols + list(FLAG_LABELS)].to_csv(os.path.join(OUT, "gap_biggest_misses.csv"), index=False)
    show_table(top.head(25), ["player_name", "season", "week", "team", "position", "ours", "espn", "actual",
                              "espn_beat_us_by", "flags"],
               title="ESPN's biggest wins over us (top 25 of 50; all in gap_biggest_misses.csv)",
               headers={"player_name": "player", "espn_beat_us_by": "ESPN better by"},
               formats={"ours": "{:.1f}", "espn": "{:.1f}", "actual": "{:.1f}", "espn_beat_us_by": "{:.1f}"},
               max_width=60, max_rows=25)
    tag_counts = top[list(FLAG_LABELS)].sum().sort_values(ascending=False)
    base_rate = rel[list(FLAG_LABELS)].mean()
    tc = pd.DataFrame({"flag": tag_counts.index, "in_top_50": tag_counts.to_numpy(),
                       "expected_at_base_rate": (base_rate.reindex(tag_counts.index) * n).to_numpy()})
    show_table(tc[tc["in_top_50"] > 0], title="How often each flag shows up in the top 50 vs its base rate",
               formats={"expected_at_base_rate": "{:.1f}"})
    done(4)
    return top


# --------------------------------------------------------------------------
# d. our own feature importance
# --------------------------------------------------------------------------
def our_importance(base, ctx, current):
    from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
    from matchup.evaluate import base_feature_columns, fit_channels, predict_channels
    from matchup.features import attach_matchup_features
    import weekly_projection_model as wpm

    step(5, "What drives OUR model", "permutation importance on the 2025 + 2026 walk-forward tests (no ESPN)")
    with open(os.path.join(MATCHUP_OUTPUT, "selected_feature_groups.json")) as fh:
        selected = json.load(fh)
    data = base[base["season"].between(2018, current)]
    data, groups = attach_matchup_features(data, ctx)
    data = data.reset_index(drop=True)
    rows = []
    for position in POSITIONS:
        keep = list(selected.get(position, []))
        if groups.get("availability") and "availability" not in keep:
            keep.append("availability")
        pos_df = data[data["position"] == position]
        base_cols = base_feature_columns(pos_df, position)
        cols = list(dict.fromkeys(base_cols + [c for g in keep for c in groups[g]]))
        group_of = {c: g for g in keep for c in groups[g]}
        group_of.update({c: "base: " + ("opponent" if c.startswith("opp") else "player form") for c in base_cols
                         if c not in group_of})
        for season in [s for s in (2025, current) if s <= current]:
            train = pos_df[pos_df["season"] < season]
            test = pos_df[pos_df["season"] == season].reset_index(drop=True)
            if test.empty:
                continue
            bundle = fit_channels(train, wpm.POSITION_COMPONENTS[position], cols)
            y = test["league_points"].to_numpy()
            base_err = np.abs(predict_channels(bundle, test)["pred_total"].to_numpy() - y)

            def perm_err(columns):
                errs = []
                for rep in range(3):
                    t2 = test.copy()
                    order = np.random.default_rng(rep).permutation(len(t2))
                    t2[columns] = t2[columns].to_numpy()[order]
                    errs.append(np.abs(predict_channels(bundle, t2)["pred_total"].to_numpy() - y))
                return np.mean(errs, axis=0)
            units = {f"[group] {g}": [c for c in cols if group_of.get(c) == g] for g in sorted(set(group_of.values()))}
            units.update({c: [c] for c in cols})
            for name, columns in units.items():
                if not columns:
                    continue
                diff = perm_err(columns) - base_err
                lo, hi = week_ci(diff, [test["season"], test["week"]], samples=500)
                rows.append({"position": position, "season": season, "unit": name,
                             "kind": "group" if name.startswith("[group]") else "feature",
                             "group": name[8:] if name.startswith("[group]") else group_of.get(name, ""),
                             "mae_increase": diff.mean(), "ci95_low": lo, "ci95_high": hi, "n": len(test)})
    imp = pd.DataFrame(rows)
    # combine seasons (weighted by rows)
    comb = (imp.assign(w=imp["mae_increase"] * imp["n"])
            .groupby(["position", "unit", "kind", "group"], as_index=False)
            .agg(w=("w", "sum"), n=("n", "sum"), lo=("ci95_low", "min"), hi=("ci95_high", "max"),
                 both_seasons_significant=("ci95_low", lambda s: bool((s > 0).all()))))
    comb["mae_increase"] = comb["w"] / comb["n"]
    comb = comb.drop(columns="w")
    imp.to_csv(os.path.join(OUT, "gap_feature_importance.csv"), index=False)
    for position in POSITIONS:
        g = comb[(comb["position"] == position) & (comb["kind"] == "group")].sort_values("mae_increase", ascending=False)
        show_table(g, ["unit", "mae_increase", "both_seasons_significant"], title=f"{position}: feature groups",
                   headers={"unit": "group", "mae_increase": "MAE incr (pts)", "both_seasons_significant": "sig both yrs"},
                   formats={"mae_increase": "{:.3f}"})
        f = comb[(comb["position"] == position) & (comb["kind"] == "feature")].sort_values("mae_increase", ascending=False)
        show_table(f.head(12), ["unit", "group", "mae_increase", "both_seasons_significant"],
                   title=f"{position}: top single features",
                   headers={"unit": "feature", "mae_increase": "MAE incr (pts)", "both_seasons_significant": "sig both yrs"},
                   formats={"mae_increase": "{:.3f}"})
    info("MAE incr = how much worse our projection gets when that feature/group is scrambled (bigger = more important).")
    done(5)
    return comb


# --------------------------------------------------------------------------
def run(verbose=True):
    start = time.time()
    os.makedirs(OUT, exist_ok=True)
    frame, groups, base, ctx, current = load_everything(verbose)
    keep = ["player_id", "player_name", "season", "week", "team", "opponent_team", "position", "ours", "espn",
            "actual", "relevant"] + list(FLAG_LABELS) + ["td_share_avg6", "practice_code", "avail_depth_rank"]
    frame[[c for c in keep if c in frame]].to_csv(os.path.join(OUT, "gap_player_weeks.csv"), index=False)
    rel = frame[frame["relevant"]].copy()
    seg = segments(rel)
    expl, expl_feats = gap_explainer(rel, groups)
    top = biggest_misses(rel)
    imp = our_importance(base, ctx, current)
    ok(f"done in {(time.time() - start) / 60:.1f} min; tables in benchmark/output/gap_*.csv")
    summary_of_warnings()
    return {"frame": frame, "segments": seg, "explainer": expl, "explainer_features": expl_feats,
            "misses": top, "importance": imp}


if __name__ == "__main__":
    run()
