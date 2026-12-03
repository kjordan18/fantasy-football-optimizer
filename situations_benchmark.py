"""
Do the situation features close the gap to ESPN?  (ESPN is only the yardstick)
=============================================================================

Walk-forward backtest 2020 on (each season predicted from earlier seasons only) of the
matchup model with the situation features from matchup/situations.py added one at a time:

  1. sit_qb       QB depth-chart gating (+ backup-QB rule, + QB1-listed-elsewhere rule)
  2. sit_return   return from absence
  3. sit_newteam  new team
  4. sit_rookie   rookie / draft-capital prior

Reports MAE by position for: before, each step added cumulatively, the greedy per-position
choice (a step is kept only if it doesn't make that position worse), and ESPN; week-
bootstrap CIs on (ours - ESPN); the targeted segments; start/sit pair accuracy; and the
biggest-miss list. Saves the choice to matchup/output/situation_groups.json, which the
live weekly run (matchup/project_week.py) reads.

    python situations_benchmark.py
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
from espn_correction import pair_accuracy, season_weeks  # noqa: E402
from report import done, info, ok, show_table, step, summary_of_warnings, warn  # noqa: E402

POSITIONS = ["QB", "RB", "WR", "TE", "K"]
STEPS = ["sit_qb", "sit_return", "sit_newteam", "sit_rookie"]
FIRST_TEST = 2020
OUT = eb.OUTPUT_DIR
TOL = 0.002     # a step is kept if it changes that position's MAE by <= +0.002 (a tie)


def load(verbose=True):
    import weekly_projection_model as wpm  # noqa: F401
    from matchup import situations
    from matchup.evaluate import build_base_features
    from matchup.features import attach_matchup_features, build_context

    current = int(env_config.SEASON_ID)
    step(1, "Data", "features, situation features, ESPN (yardstick only)")
    base = build_base_features(range(2018, current + 1), verbose=verbose)
    base = base[base["position"].isin(POSITIONS)]
    ctx = build_context(range(2018, current + 1), current_season=current, verbose=verbose)
    data, groups = attach_matchup_features(base, ctx)
    if not any(g in groups for g in situations.GROUPS):
        t0 = time.time()
        data = situations.attach_situations(data, ctx)
        info(f"situation features attached in {time.time() - t0:.0f}s")
    for g, cols in situations.GROUPS.items():
        groups[g] = cols
    data = data.reset_index(drop=True)

    weeks = [(s, w) for s, w in season_weeks(base, current) if s >= FIRST_TEST]
    espn, _ = eb.load_espn(weeks)
    id_map = eb.espn_to_gsis(espn, ctx["rosters"], base)
    players = espn[espn["position"] != "D/ST"].copy()
    players["player_id"] = players["espn_id"].map(id_map)
    players = players.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])
    espn_tbl = players[["player_id", "season", "week", "espn_proj"]]
    ok(f"{len(data):,} player-weeks with features; ESPN for {len(espn_tbl):,}")
    for c in ["sit_not_qb1", "sit_first_back", "sit_changed_team", "sit_rookie"]:
        info(f"{c}: {int((data[c] == 1).sum()):,} player-weeks")
    done(1)
    return data, groups, espn_tbl, set(weeks), current


class Backtest:
    def __init__(self, data, groups, current):
        from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
        with open(os.path.join(MATCHUP_OUTPUT, "selected_feature_groups.json")) as fh:
            self.selected = json.load(fh)
        self.data, self.groups, self.current = data, groups, current
        self.seasons = [s for s in range(FIRST_TEST, current + 1) if (data["season"] == s).any()]
        self.memo = {}
        self.fits = 0

    def cols(self, position, extra):
        from matchup.evaluate import base_feature_columns
        keep = list(self.selected.get(position, []))
        if self.groups.get("availability") and "availability" not in keep:
            keep.append("availability")
        keep += [g for g in extra if g in self.groups]
        pos_df = self.data[self.data["position"] == position]
        cols = base_feature_columns(pos_df, position) + [c for g in keep for c in self.groups[g] if c in self.data]
        return list(dict.fromkeys(cols))

    def raw(self, position, extra):
        """Walk-forward predictions (no hand rules) for a position and a set of situation groups."""
        import weekly_projection_model as wpm
        from matchup.evaluate import fit_channels, predict_channels
        key = (position, tuple(sorted(extra)))
        if key in self.memo:
            return self.memo[key]
        cols = self.cols(position, extra)
        parts, bundles, backups = [], {}, {}
        for season in self.seasons:
            pos_df = self.data[self.data["position"] == position]
            train = pos_df[pos_df["season"] < season]
            test = pos_df[pos_df["season"] == season]
            bundle = fit_channels(train, wpm.POSITION_COMPONENTS[position], cols)
            self.fits += 1
            pred = predict_channels(bundle, test)["pred_total"]
            parts.append(pred)
            bundles[season] = bundle
            from matchup.situations import backup_qb_points
            backups[season] = backup_qb_points(self.data[self.data["season"] < season])
        out = {"pred": pd.concat(parts), "bundles": bundles, "backups": backups}
        self.memo[key] = out
        return out

    def predict(self, position, steps):
        """Predictions with hand rules applied when sit_qb is among the steps."""
        from matchup.evaluate import predict_channels
        from matchup.situations import apply_qb_rules
        extra = [s for s in steps]
        r = self.raw(position, extra)
        pred = r["pred"].copy()
        if "sit_qb" in steps:
            rows = self.data.loc[pred.index]
            qb_raw = self.raw("QB", [])          # Hill rule uses the base QB model
            out = []
            for season in self.seasons:
                idx = rows.index[rows["season"] == season]
                part = rows.loc[idx]
                qb_pred = None
                if position != "QB":
                    hill = part["sit_qb_rank"] == 1
                    qb_pred = pd.Series(np.nan, index=idx)
                    if hill.any():
                        qb_pred[hill] = predict_channels(qb_raw["bundles"][season], part[hill])["pred_total"].to_numpy()
                out.append(apply_qb_rules(part, pred.loc[idx], qb_pred, r["backups"][season]))
            pred = pd.concat(out)
        return pred


def metrics(frame, col):
    err = (frame[col] - frame["actual"]).abs()
    return {"n": len(frame), "mae": err.mean(), "bias": (frame[col] - frame["actual"]).mean(),
            "rank_r": eb._rank_corr(frame, col)}


def run(verbose=True):
    start = time.time()
    data, groups, espn_tbl, weeks, current = load(verbose)
    bt = Backtest(data, groups, current)
    keys = ["player_id", "season", "week"]
    test = data[data["season"] >= FIRST_TEST]
    test = test[[(s, w) in weeks for s, w in zip(test["season"], test["week"])]]
    frame = test.reset_index().merge(espn_tbl, on=keys, how="inner").set_index("index")
    frame = frame.rename(columns={"league_points": "actual", "espn_proj": "espn"})

    step(2, "Walk-forward fits", f"{bt.seasons[0]}-{bt.seasons[-1]}, every position, cumulative + greedy")
    cum_names = ["before", "+ QB gating", "+ return", "+ new team", "+ rookie"]
    cum_steps = [[], ["sit_qb"], ["sit_qb", "sit_return"], ["sit_qb", "sit_return", "sit_newteam"], STEPS]
    preds = {}
    for position in POSITIONS:
        rows = frame.index[frame["position"] == position]
        for name, steps in zip(cum_names, cum_steps):
            p = bt.predict(position, steps)
            preds.setdefault(name, pd.Series(np.nan, index=frame.index))
            preds[name].loc[rows] = p.reindex(rows).to_numpy()
        info(f"{position}: cumulative done ({bt.fits} fits so far)")
    for name in cum_names:
        frame[name] = preds[name]
    frame["relevant"] = frame[["before", "espn"]].max(axis=1) >= eb.RELEVANT_POINTS
    rel_mask = frame["relevant"]

    # greedy per position
    choice, path_rows = {}, []
    frame["final"] = np.nan
    for position in POSITIONS:
        rows = frame.index[(frame["position"] == position) & rel_mask]
        act = frame.loc[rows, "actual"]
        kept = []
        cur = bt.predict(position, kept).reindex(rows)
        cur_mae = (cur - act).abs().mean()
        path_rows.append({"position": position, "step": "before", "mae": cur_mae, "delta": 0.0, "kept": True})
        for s in STEPS:
            cand = bt.predict(position, kept + [s]).reindex(rows)
            mae = (cand - act).abs().mean()
            keep = mae <= cur_mae + TOL
            path_rows.append({"position": position, "step": s, "mae": mae, "delta": mae - cur_mae, "kept": bool(keep)})
            if keep:
                kept.append(s)
                cur, cur_mae = cand, mae
        choice[position] = kept
        allrows = frame.index[frame["position"] == position]
        frame.loc[allrows, "final"] = bt.predict(position, kept).reindex(allrows).to_numpy()
        info(f"{position}: keeps {', '.join(kept) or 'nothing'} ({bt.fits} fits so far)")
    path = pd.DataFrame(path_rows)
    path.to_csv(os.path.join(OUT, "situations_greedy_path.csv"), index=False)
    show_table(path, title="Greedy choice per position (relevant player-weeks; kept if MAE change <= +0.002)",
               formats={"mae": "{:.3f}", "delta": "{:+.3f}"})
    done(2)

    rel = frame[rel_mask].copy()
    frame.drop(columns=[c for c in frame.columns if c.startswith(("own_", "opp_", "use_", "unit_", "vegas_", "tm_"))]
               ).to_csv(os.path.join(OUT, "situations_player_weeks.csv"), index=False)

    step(3, "MAE by position", "relevant player-weeks 2020-2026; gap = ours - ESPN (95% CI, week resampling)")
    models = cum_names + ["final", "espn"]
    rows = []
    for position in POSITIONS + ["ALL"]:
        g = rel if position == "ALL" else rel[rel["position"] == position]
        row = {"position": position, "n": len(g)}
        for m in models:
            row[m] = (g[m] - g["actual"]).abs().mean()
        lo, hi = eb._bootstrap_diff(g, "final", "espn")
        lo0, hi0 = eb._bootstrap_diff(g, "before", "espn")
        row.update({"gap_before": row["before"] - row["espn"], "gap_before_lo": lo0, "gap_before_hi": hi0,
                    "gap_final": row["final"] - row["espn"], "gap_lo": lo, "gap_hi": hi,
                    "winner": "ours" if hi < 0 else "ESPN" if lo > 0 else "too close"})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "situations_mae.csv"), index=False)
    fmt = {m: "{:.3f}" for m in models}
    fmt.update({c: "{:+.3f}" for c in ["gap_before", "gap_before_lo", "gap_before_hi", "gap_final", "gap_lo", "gap_hi"]})
    show_table(table, ["position", "n"] + models, title="MAE: cumulative steps, greedy final, ESPN", formats=fmt)
    show_table(table, ["position", "gap_before", "gap_before_lo", "gap_before_hi", "gap_final", "gap_lo", "gap_hi",
                       "winner"], title="Gap to ESPN before -> final (95% CI)",
               headers={"gap_before_lo": "lo", "gap_before_hi": "hi", "gap_lo": "lo", "gap_hi": "hi"}, formats=fmt)
    done(3)

    step(4, "Targeted segments", "gap to ESPN before vs final")
    segs = [("Backup QB (not his team's QB1)", rel["sit_not_qb1"] == 1),
            ("First game back", rel["sit_first_back"] == 1),
            ("Changed teams", rel["sit_changed_team"] == 1),
            ("Rookie", rel["sit_rookie"] == 1),
            ("Listed QB1 at another position", (rel["sit_qb_rank"] == 1) & (rel["position"] != "QB"))]
    srows = []
    for label, mask in segs:
        g = rel[mask]
        if len(g) < 5:
            srows.append({"segment": label, "n": len(g)})
            continue
        lo, hi = eb._bootstrap_diff(g, "final", "espn")
        srows.append({"segment": label, "n": len(g), "mae_before": (g["before"] - g["actual"]).abs().mean(),
                      "mae_final": (g["final"] - g["actual"]).abs().mean(), "mae_espn": (g["espn"] - g["actual"]).abs().mean(),
                      "gap_before": (g["before"] - g["actual"]).abs().mean() - (g["espn"] - g["actual"]).abs().mean(),
                      "gap_final": (g["final"] - g["actual"]).abs().mean() - (g["espn"] - g["actual"]).abs().mean(),
                      "gap_lo": lo, "gap_hi": hi})
    seg = pd.DataFrame(srows)
    seg.to_csv(os.path.join(OUT, "situations_segments.csv"), index=False)
    show_table(seg, title="Targeted segments (relevant player-weeks)",
               formats={c: "{:+.2f}" if c.startswith("gap") else "{:.2f}" for c in seg.columns if c not in ("segment", "n")})
    done(4)

    step(5, "Start/sit accuracy", "pairs in the same week+position whose projections differ by 2+ points")
    prow = []
    for position in POSITIONS + ["ALL"]:
        g = rel if position == "ALL" else rel[rel["position"] == position]
        r = {"position": position}
        for m in ["before", "final", "espn"]:
            acc, n = pair_accuracy(g, m)
            r[f"{m}_acc"], r[f"{m}_pairs"] = acc, n
            r[f"{m}_rank_r"] = eb._rank_corr(g, m)
        prow.append(r)
    pairs = pd.DataFrame(prow)
    pairs.to_csv(os.path.join(OUT, "situations_start_sit.csv"), index=False)
    show_table(pairs, ["position", "before_acc", "final_acc", "espn_acc", "before_rank_r", "final_rank_r", "espn_rank_r"],
               title="Start/sit pair accuracy and within-week rank correlation",
               formats={c: "{:.1%}" if c.endswith("acc") else "{:.3f}" for c in pairs.columns if c != "position"})
    done(5)

    step(6, "Biggest misses, re-run", "the 25 player-weeks where ESPN beat our final model by the most")
    r = rel.copy()
    r["espn_better_by"] = (r["final"] - r["actual"]).abs() - (r["espn"] - r["actual"]).abs()
    top = r.sort_values("espn_better_by", ascending=False).head(25)
    flags = {"sit_not_qb1": "backup_qb", "sit_first_back": "first_back", "sit_changed_team": "new_team",
             "sit_rookie": "rookie"}
    top["flags"] = top.apply(lambda x: ", ".join(v for k, v in flags.items() if x.get(k) == 1), axis=1)
    top[["player_name", "season", "week", "team", "position", "before", "final", "espn", "actual", "espn_better_by",
         "sit_qb_rank", "sit_team_has_qb1", "flags"]].to_csv(os.path.join(OUT, "situations_biggest_misses.csv"), index=False)
    show_table(top, ["player_name", "season", "week", "team", "position", "before", "final", "espn", "actual",
                     "espn_better_by", "sit_qb_rank", "flags"],
               title="Top 25 (before = old model, final = with situation features)",
               headers={"player_name": "player", "espn_better_by": "ESPN better by", "sit_qb_rank": "QB rank"},
               formats={c: "{:.1f}" for c in ["before", "final", "espn", "actual", "espn_better_by", "sit_qb_rank"]},
               max_rows=25)
    done(6)

    step(7, "Save the choice", "matchup/output/situation_groups.json (read by the weekly run)")
    from matchup.common import OUTPUT_DIR as MATCHUP_OUTPUT
    from matchup.situations import backup_qb_points
    selection = {
        "groups": {p: [s for s in choice[p]] for p in POSITIONS},
        "qb_rule": "sit_qb" in choice["QB"],
        "hill_rule": any("sit_qb" in choice[p] for p in POSITIONS if p != "QB"),
        "backup_qb_points": backup_qb_points(data),
        "tested_seasons": bt.seasons, "saved": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open(os.path.join(MATCHUP_OUTPUT, "situation_groups.json"), "w") as fh:
        json.dump(selection, fh, indent=2)
    ok(f"saved: {json.dumps(selection['groups'])}; QB rule {selection['qb_rule']}, "
       f"QB1-elsewhere rule {selection['hill_rule']}, backup QB = {selection['backup_qb_points']:.2f} pts")
    done(7)
    ok(f"done in {(time.time() - start) / 60:.1f} min ({bt.fits} model fits)")
    summary_of_warnings()
    return {"frame": frame, "table": table, "segments": seg, "pairs": pairs, "path": path, "selection": selection}


if __name__ == "__main__":
    run()
