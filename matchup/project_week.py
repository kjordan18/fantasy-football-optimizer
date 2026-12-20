"""
Project a week with the matchup features, then re-optimize the lineup
=====================================================================

    python -m matchup.project_week --season 2026 --week 13

Reads:
  my_roster.csv                                (from espn_league_config.py)
  roster_projection.csv                        (main model, for D/ST rows and the comparison column)
  matchup/output/selected_feature_groups.json  (from evaluate.py; all groups if missing)
  matchup/output/residual_quantiles.json       (floor/ceiling spread; optional)

Writes (matchup/output/):
  roster_projection_matchup.csv   per-channel projections, floor/ceiling,
                                  change vs the main model, and the main reasons
  optimized_lineup_matchup.csv    lineup re-optimized on the new numbers
  unit_rankings_<season>_wk<week>.csv   every team's unit ranks going into the week
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from matchup.common import (
    CACHE_DIR, FIRST_SEASON, OUTPUT_DIR, PROJECT_DIR, ensure_dirs, to_nflverse_team,
)
from matchup.evaluate import base_feature_columns, build_base_features, fit_channels, predict_channels
from matchup.features import GROUP_ORDER, attach_matchup_features, build_context
from matchup.unit_ratings import HIGHER_IS_BETTER, unit_rankings

OUT_STATUSES = {"OUT", "INJURY_RESERVE", "IR", "SUSPENSION", "SUSPENDED"}

# ---- Usage redistribution -------------------------------------------------
# When regular teammates are out, their recent target / carry shares are
# handed to the players who are left, in proportion to each player's own
# share (so the WR1 gains more absolute targets than the WR4, but by the same
# percentage). Not every vacated look goes to the rostered regulars (backups
# and play-calling absorb some), so only USAGE_PASS_THROUGH of it is
# redistributed. The channel models are run with the vacated-share features
# set to 0 ("everyone healthy") so the shift isn't counted twice.
USAGE_PASS_THROUGH = 0.8
USAGE_MAX_MULT = 1.6
TARGET_CHANNELS = ("reception_points", "receiving_yards_points", "receiving_td_points")
CARRY_CHANNELS = ("rushing_yards_points", "rushing_td_points")
VACATED_COLUMNS = ("tm_vacated_targets", "tm_vacated_targets_WR", "tm_vacated_targets_TE",
                   "tm_vacated_targets_RB", "tm_vacated_carries", "tm_vacated_air_yards")


def usage_multipliers(vacated_targets, vacated_carries, position):
    """(target_mult, carry_mult) from the share of team targets / carries that is missing."""
    def mult(vacated):
        vacated = float(vacated) if pd.notna(vacated) else 0.0
        vacated = min(max(vacated, 0.0), 0.9)
        return min(1.0 + USAGE_PASS_THROUGH * vacated / (1.0 - vacated), USAGE_MAX_MULT)

    target_mult = mult(vacated_targets) if position in ("WR", "TE", "RB") else 1.0
    carry_mult = mult(vacated_carries) if position == "RB" else 1.0
    return target_mult, carry_mult


def name_key(name):
    text = re.sub(r"[^a-z ]", " ", str(name).lower().replace(".", "").replace("'", ""))
    parts = [p for p in text.split() if p not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(parts)


def match_roster(roster, ctx, season):
    """ESPN roster names -> nflverse gsis ids, using name + team, then name alone."""
    ros = ctx["rosters"]
    ros = ros[ros["season"] == season]
    ros = ros[ros["week"] == ros["week"].max()].copy() if not ros.empty else ros
    stats = ctx["player_stats"]
    names = pd.concat([
        ros[["gsis_id", "full_name", "team", "position"]].rename(columns={"gsis_id": "player_id"}),
        stats[stats["season"] >= season - 1][["player_id", "player_display_name", "team", "position"]]
        .rename(columns={"player_display_name": "full_name"}),
    ]).dropna(subset=["player_id", "full_name"]).drop_duplicates(["player_id", "team"])
    names["key"] = names["full_name"].map(name_key)
    current_team = dict(zip(ros["gsis_id"], ros["team"])) if not ros.empty else {}

    ids, teams = [], []
    for _, player in roster.iterrows():
        key = name_key(player["name"])
        team = to_nflverse_team(player.get("pro_team", ""))
        hit = names[(names["key"] == key) & (names["team"] == team)]
        if hit["player_id"].nunique() != 1:
            hit = names[names["key"] == key]
        if hit["player_id"].nunique() != 1:
            last = key.split()[-1] if key else ""
            first = key[:1]
            hit = names[(names["key"].str.split().str[-1] == last) & names["key"].str.startswith(first)
                        & (names["team"] == team)]
        pid = hit["player_id"].iloc[0] if hit["player_id"].nunique() == 1 else None
        ids.append(pid)
        teams.append(current_team.get(pid, team) if pid else team)
    out = roster.copy()
    out["player_id"] = ids
    out["team"] = teams
    return out


def build_projection_rows(matched, base, ctx, season, week):
    """One feature row per roster player for the unplayed week (same logic as the main model)."""
    import weekly_projection_model as wpm

    sched = ctx["games"]
    sched = sched[(sched["season"] == season) & (sched["week"] == week)]
    opponent_of = dict(zip(sched["team"], sched["opponent"]))
    history_all = base[(base["season"] < season) | ((base["season"] == season) & (base["week"] < week))]
    allowance_cache = {}
    rows, notes = [], {}

    for idx, player in matched.iterrows():
        position = str(player["position"]).upper()
        if position not in ("QB", "RB", "WR", "TE", "K") or not player["player_id"]:
            if position in ("QB", "RB", "WR", "TE", "K"):
                notes[idx] = "no nflverse match"
            continue
        history = history_all[history_all["player_id"] == player["player_id"]].sort_values(["season", "week"])
        if history.empty:
            notes[idx] = "no game history"
            continue
        team = player["team"] or history.iloc[-1]["team"]
        opponent = opponent_of.get(team, "BYE")
        if opponent == "BYE":
            notes[idx] = "bye week"
            continue
        row = history.iloc[-1].copy()
        row["games_played_prior"] = len(history)
        for column in wpm.PLAYER_COMPONENTS + wpm.USAGE_FEATURES:
            if column in history.columns:
                for window in (3, 6):
                    row[f"own_{column}_avg{window}"] = history[column].tail(window).mean()
        key = (opponent, position)
        if key not in allowance_cache:
            allowance_cache[key] = wpm.get_opponent_allowance_profile(base, opponent, position, season, week)
        for k, v in allowance_cache[key].items():
            row[k] = v
        row["team"], row["opponent_team"], row["season"], row["week"] = team, opponent, season, week
        row["position"] = position
        row["_roster_index"] = idx
        rows.append(row)
    frame = pd.DataFrame(rows).reset_index(drop=True)
    return frame, notes


def _quantile_spread(pred, position, residual_q):
    info = residual_q.get(position)
    if not info:
        return pred * 0.55, pred * 1.55
    bucket = int(np.searchsorted(info["edges"], pred))
    bucket = min(bucket, len(info["q10"]) - 1)
    return max(0.0, pred + info["q10"][bucket]), pred + info["q90"][bucket]


def _reasons(row, ranks, team_count=32):
    """Short plain-English list of the matchup factors that stand out."""
    bits = []
    implied = row.get("vegas_implied_total")
    if pd.notna(implied):
        if implied >= 26:
            bits.append(f"team implied {implied:.1f} pts (high)")
        elif implied <= 19:
            bits.append(f"team implied {implied:.1f} pts (low)")
    opp = ranks.get(row["opponent_team"], {})
    own = ranks.get(row["team"], {})
    pos = row["position"]

    def rank_note(rank_map, label, text, good_for_player_when_low):
        rank = rank_map.get(label)
        if rank is None:
            return
        if rank <= 5:
            bits.append(f"{text} #{rank}" + (" (tough)" if not good_for_player_when_low else ""))
        elif rank >= team_count - 4:
            bits.append(f"{text} #{rank}" + (" (soft)" if not good_for_player_when_low else " (weak)"))

    if pos in ("WR", "TE", "RB"):
        rank_note(opp, f"Coverage vs {pos}", f"opp coverage vs {pos}", False)
    if pos == "QB":
        rank_note(opp, "Pass rush", "opp pass rush", False)
        rank_note(own, "Pass protection (OL)", "own pass pro", True)
        rank_note(opp, "Pass defense", "opp pass D", False)
    if pos == "RB":
        rank_note(opp, "Run defense", "opp run D", False)
        rank_note(own, "Run blocking (OL)", "own run blocking", True)
    vac = row.get("tm_vacated_targets", 0) or 0
    if pos in ("WR", "TE", "RB") and vac >= 0.15:
        bits.append(f"{vac:.0%} of team targets vacated")
    if pos in ("RB",) and (row.get("tm_vacated_carries", 0) or 0) >= 0.2:
        bits.append(f"{row['tm_vacated_carries']:.0%} of carries vacated")
    if row.get("tm_qb_change", 0) == 1 and pos != "QB":
        bits.append("QB change")
    if (row.get("short_week", 0) or 0) == 1:
        bits.append("short week")
    if (row.get("tz_shift", 0) or 0) >= 3:
        bits.append("cross-country trip")
    return "; ".join(bits)


def _situation_rules(preds, subset, healthy, position, bundles, selection):
    """Hand rules from matchup/situations.py, applied per channel so the totals stay consistent.

    QB who isn't his team's QB1 (another QB is listed #1) -> scaled to the learned backup expectation.
    Non-QB listed as his team's QB1 (Taysom Hill) -> the QB model's projection if that's higher.
    """
    if not selection:
        return preds
    preds = preds.copy()
    chan = [c for c in preds.columns if c != "pred_total"]
    if position == "QB" and selection.get("qb_rule") and "sit_not_qb1" in subset:
        gate = subset["sit_not_qb1"].to_numpy() == 1
        if gate.any():
            target = float(selection.get("backup_qb_points", 0.0))
            tot = preds.loc[gate, "pred_total"].replace(0, np.nan)
            factor = (target / tot).fillna(0.0)
            preds.loc[gate, chan] = preds.loc[gate, chan].mul(factor, axis=0)
            preds.loc[gate, "pred_total"] = preds.loc[gate, chan].sum(axis=1)
    if position != "QB" and selection.get("hill_rule") and "QB" in bundles and "sit_qb_rank" in subset:
        hill = subset["sit_qb_rank"].to_numpy() == 1
        if hill.any():
            qb = predict_channels(bundles["QB"], healthy[hill])
            for ri in qb.index:
                if qb.loc[ri, "pred_total"] > preds.loc[ri, "pred_total"]:
                    for c in qb.columns:
                        preds.loc[ri, c] = qb.loc[ri, c]
            preds = preds.fillna(0.0)
    return preds


def project_week(season, week, roster=None, ctx=None, base=None, verbose=True, retrain=False,
                 write_outputs=True):
    import weekly_projection_model as wpm

    ensure_dirs()
    say = print if verbose else (lambda *a, **k: None)
    roster = pd.read_csv(os.path.join(PROJECT_DIR, "my_roster.csv")) if roster is None else roster
    ctx = build_context(range(FIRST_SEASON, season + 1), current_season=season, verbose=verbose) if ctx is None else ctx
    base = build_base_features(range(FIRST_SEASON, season + 1), verbose=verbose) if base is None else base
    from matchup import news as player_news
    player_news.prepare(ctx, season, week, say=say)

    sel_path = os.path.join(OUTPUT_DIR, "selected_feature_groups.json")
    if os.path.exists(sel_path):
        with open(sel_path) as fh:
            selected = json.load(fh)
    else:
        say("    (no selected_feature_groups.json yet: using every group; run the backtest step to choose)")
        selected = {p: list(GROUP_ORDER) for p in ("QB", "RB", "WR", "TE", "K")}
    rq_path = os.path.join(OUTPUT_DIR, "residual_quantiles.json")
    residual_q = json.load(open(rq_path)) if os.path.exists(rq_path) else {}

    # ---- training data: everything before this week
    history = base[(base["season"] >= FIRST_SEASON) & (
        (base["season"] < season) | ((base["season"] == season) & (base["week"] < week)))]
    history = history[history["position"].isin(["QB", "RB", "WR", "TE", "K"])]
    from matchup import situations
    sit_selection = situations.load_selection() or {}
    from matchup import form
    form_selection = form.load_selection()
    model_path = os.path.join(CACHE_DIR, f"matchup_models_{season}_wk{week}.pkl")
    bundles = None
    if not retrain and os.path.exists(model_path) and time.time() - os.path.getmtime(model_path) < 24 * 3600:
        stored = pd.read_pickle(model_path)
        if (stored.get("selected") == selected and stored.get("situations") == sit_selection.get("groups")
                and stored.get("form") == form_selection):
            bundles = stored["bundles"]
            say("    using models trained earlier today (pass retrain=True to refit)")
    if bundles is None:
        say("    attaching matchup features to training history ...")
        train, groups = attach_matchup_features(history, ctx)
        bundles = {}
        for position, keep in selected.items():
            pos_train = train[train["position"] == position]
            keep = list(keep) + (["availability"] if groups.get("availability") and "availability" not in keep else [])
            keep += situations.extra_groups(position, groups, sit_selection)
            keep += form.extra_groups(position, groups, form_selection)
            cols = base_feature_columns(pos_train, position) + [c for g in keep for c in groups[g]]
            say(f"    training {position} channel models ({len(pos_train):,} player-weeks, "
                f"{len(cols)} features, groups: {', '.join(keep) or 'none'})")
            targets = wpm.POSITION_COMPONENTS[position]
            bundles[position] = fit_channels(pos_train, targets, cols)
            if position in form_selection.get("calibrate", []):
                bundles[position]["calibrator"] = form.fit_calibrator(
                    pos_train, targets, cols, season, fit_channels, predict_channels,
                    form_selection.get("calibration_seasons", 3), say=say)
        pd.to_pickle({"selected": selected, "situations": sit_selection.get("groups"), "form": form_selection,
                      "bundles": bundles}, model_path)

    # ---- this week's rows
    matched = match_roster(roster, ctx, season)
    rows, notes = build_projection_rows(matched, base, ctx, season, week)
    output = matched.copy()
    output["opponent_team"] = ""
    output["projection_note"] = output.index.map(notes).fillna("")
    if not rows.empty:
        rows, _ = attach_matchup_features(rows, ctx, verbose=verbose)
        ranks = unit_rankings(ctx["ratings"], season, week).set_index("team").to_dict("index")
        for position, bundle in bundles.items():
            subset = rows[rows["position"] == position]
            if subset.empty:
                continue
            healthy = subset.copy()
            for col in VACATED_COLUMNS:
                if col in healthy:
                    healthy[col] = 0.0
            preds = predict_channels(bundle, healthy)
            preds = form.apply_calibration(bundle.get("calibrator"), healthy, preds)
            preds = _situation_rules(preds, subset, healthy, position, bundles, sit_selection)
            for _, (ri, prow) in enumerate(subset.iterrows()):
                idx = prow["_roster_index"]
                pred_row = preds.loc[ri].copy()
                target_mult, carry_mult = usage_multipliers(
                    prow.get("tm_vacated_targets"), prow.get("tm_vacated_carries"), position)
                for channel in TARGET_CHANNELS:
                    if f"pred_{channel}" in pred_row:
                        pred_row[f"pred_{channel}"] *= target_mult
                for channel in CARRY_CHANNELS:
                    if f"pred_{channel}" in pred_row:
                        pred_row[f"pred_{channel}"] *= carry_mult
                healthy_total = float(preds.loc[ri, "pred_total"])
                pred_row["pred_total"] = pred_row.drop("pred_total").sum()
                output.loc[idx, "usage_target_mult"] = round(target_mult, 3)
                output.loc[idx, "usage_carry_mult"] = round(carry_mult, 3)
                output.loc[idx, "usage_boost_points"] = round(float(pred_row["pred_total"]) - healthy_total, 2)
                for col, value in pred_row.items():
                    if col != "pred_total":
                        output.loc[idx, col] = round(float(value), 2)
                total = round(float(pred_row["pred_total"]), 2)
                floor, ceiling = _quantile_spread(total, position, residual_q)
                output.loc[idx, "opponent_team"] = prow["opponent_team"]
                output.loc[idx, "pred_median"] = total
                output.loc[idx, "pred_floor"] = round(floor, 2)
                output.loc[idx, "pred_ceiling"] = round(ceiling, 2)
                for col in ("vegas_implied_total", "tm_vacated_targets", "tm_qb_rating", "use_snap_share_avg3"):
                    if col in prow:
                        output.loc[idx, col] = prow[col]
                notes = _reasons(prow, ranks)
                boost = []
                if target_mult > 1.01:
                    boost.append(f"+{target_mult - 1:.0%} targets")
                if carry_mult > 1.01:
                    boost.append(f"+{carry_mult - 1:.0%} carries")
                if boost:
                    notes = "; ".join(filter(None, [" & ".join(boost) + " (teammates out)", notes]))
                output.loc[idx, "matchup_notes"] = notes
        unit_rankings(ctx["ratings"], season, week).to_csv(
            os.path.join(OUTPUT_DIR, f"unit_rankings_{season}_wk{week}.csv"), index=False)

    # ---- injuries / bye
    status = output.get("injury_status", pd.Series("", index=output.index)).astype(str).str.upper()
    slot = output.get("lineup_slot", pd.Series("", index=output.index)).astype(str).str.upper()
    expected_back = output.get("expected_return_this_week", pd.Series(False, index=output.index)).astype(str).str.lower().isin(["true", "1", "yes"])
    out_mask = (status.isin(OUT_STATUSES) | (slot == "IR")) & ~expected_back
    for col in ("pred_median", "pred_floor", "pred_ceiling"):
        if col in output:
            output.loc[out_mask, col] = 0.0
    output.loc[out_mask, "projection_note"] = "out (" + status[out_mask].str.lower() + ")"
    # Questionable on the FINAL game-status report: expected points = chance he plays x points.
    # A mid-week ESPN tag (practice report) is not discounted. Game-day run: inactives are
    # already OUT, so anyone still listed is active.
    from matchup import teammates
    final_q = teammates.report_status(ctx["injuries"], season, week)
    pid_col = output.get("player_id", pd.Series(None, index=output.index))
    # ruled out by the news after the injury report (not yet OUT on ESPN)
    news_out = {pid for (pid, s, w), p in teammates.NEWS.items() if s == season and w == week and p == 0}
    news_out_mask = pid_col.isin(list(news_out)) & ~out_mask & (not ctx.get("gameday"))
    if news_out_mask.any():
        for col in ("pred_median", "pred_floor", "pred_ceiling"):
            if col in output:
                output.loc[news_out_mask, col] = 0.0
        output.loc[news_out_mask, "projection_note"] = [
            f"out per latest news ({player_news.note_for(pid) or 'ruled out'})" for pid in pid_col[news_out_mask]]
        out_mask = out_mask | news_out_mask
    final_q = {pid: p for pid, p in final_q.items() if 0 < p < 1}
    q_mask = pid_col.isin(list(final_q)) & ~out_mask & output["pred_median"].notna() & (not ctx.get("gameday"))
    midweek = (status == "QUESTIONABLE") & ~pid_col.isin(list(final_q)) & ~out_mask
    output.loc[midweek & (output["projection_note"].fillna("") == ""), "projection_note"] = \
        "listed questionable mid-week; no discount until the final injury report"
    if q_mask.any():
        for idx in output.index[q_mask]:
            prob = final_q[output.loc[idx, "player_id"]]
            if_plays = float(output.loc[idx, "pred_median"])
            output.loc[idx, "pred_if_plays"] = round(if_plays, 2)
            output.loc[idx, "pred_median"] = round(if_plays * prob, 2)
            if "pred_floor" in output:
                output.loc[idx, "pred_floor"] = 0.0
            pid = output.loc[idx, "player_id"]
            before = (teammates.NEWS_NOTES.get(pid) or {}).get("p_before_news")
            moved = f" (was {before:.0%} before the news)" if before is not None and abs(before - prob) >= 0.05 else ""
            note = f"questionable: {prob:.0%} chance to play{moved}, {if_plays:.1f} if he plays"
            news_note = player_news.note_for(pid)
            output.loc[idx, "projection_note"] = f"{note}; {news_note}" if news_note else note
    # latest news for everyone, for the tables and the web app
    output["news_signals"] = [(teammates.NEWS_NOTES.get(pid) or {}).get("signals", "") for pid in pid_col]
    output["news_headline"] = [(teammates.NEWS_NOTES.get(pid) or {}).get("headline", "") for pid in pid_col]
    bye = output["projection_note"] == "bye week"
    output.loc[bye, ["pred_median", "pred_floor", "pred_ceiling"]] = 0.0

    # ---- D/ST and comparison from the main model's roster_projection.csv
    main_path = os.path.join(PROJECT_DIR, "roster_projection.csv")
    if os.path.exists(main_path):
        main = pd.read_csv(main_path)
        main_pts = dict(zip(main["name"], pd.to_numeric(main.get("pred_median"), errors="coerce")))
        output["main_model_points"] = output["name"].map(main_pts)
        dst = output["position"].astype(str).str.upper() == "D/ST"
        for idx in output.index[dst]:
            m = main[main["name"] == output.loc[idx, "name"]]
            if not m.empty:
                output.loc[idx, "pred_median"] = m.iloc[0].get("pred_median")
                output.loc[idx, "opponent_team"] = m.iloc[0].get("opponent_team", "")
                main_median = m.iloc[0].get("pred_median")
                main_floor, main_ceiling = m.iloc[0].get("pred_floor"), m.iloc[0].get("pred_ceiling")
                # Main model's backtest-based D/ST range when available; rough 0.4x / 1.8x otherwise
                output.loc[idx, "pred_floor"] = main_floor if pd.notna(main_floor) else (
                    main_median * 0.4 if pd.notna(main_median) else np.nan)
                output.loc[idx, "pred_ceiling"] = main_ceiling if pd.notna(main_ceiling) else (
                    main_median * 1.8 if pd.notna(main_median) else np.nan)
                output.loc[idx, "projection_note"] = "D/ST from main model"
        output["matchup_change"] = (pd.to_numeric(output["pred_median"], errors="coerce")
                                    - pd.to_numeric(output["main_model_points"], errors="coerce")).round(2)
    else:
        say("    ! roster_projection.csv not found: D/ST rows and the main-model comparison are skipped")

    output = output.rename(columns={"team": "nfl_team"})
    output["predicted_points"] = output.get("pred_median")
    lineup = wpm.optimize_lineup(output) if output["pred_median"].notna().any() else pd.DataFrame()
    if write_outputs:
        output.to_csv(os.path.join(OUTPUT_DIR, "roster_projection_matchup.csv"), index=False)
        lineup.to_csv(os.path.join(OUTPUT_DIR, "optimized_lineup_matchup.csv"), index=False)
    return output, lineup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    projection, lineup = project_week(args.season, args.week, retrain=args.retrain)
    cols = [c for c in ["name", "position", "nfl_team", "opponent_team", "pred_floor", "pred_median",
                        "pred_ceiling", "main_model_points", "matchup_change", "matchup_notes"] if c in projection]
    print(projection[cols].sort_values("pred_median", ascending=False).to_string(index=False))
    if not lineup.empty:
        print(lineup[["optimized_slot", "name", "pred_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
