"""
Blend this week's projections with ESPN's
=========================================

espn_benchmark.py learns, per position, how much weight to put on our projection
vs ESPN's (benchmark/output/espn_blend_weights.json). This module fetches ESPN's
live projections for the week and applies those weights:

    from espn_blend import apply_espn_blend
    final = apply_espn_blend(final, season, week)

    python espn_blend.py --week 13          # preview the blend on final_roster_projection.csv

Players we project at 0 (out / bye) stay at 0; players ESPN doesn't list keep our number.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import env_config  # noqa: E402

WEIGHTS_PATH = os.path.join(PROJECT_DIR, "benchmark", "output", "espn_blend_weights.json")


def load_weights(path=WEIGHTS_PATH):
    """{position: weight on ours}, or None when espn_benchmark.py hasn't produced weights yet."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh).get("weight_on_ours")


def espn_week_projections(season, week):
    """ESPN's current projections for one week (never cached: they change until kickoff)."""
    from custom_scoring import SCORING_RULES
    from espn_benchmark import (ESPN_API, _espn_request, _parse_players, espn_channel_points,
                                espn_session, name_key)

    session = espn_session()
    attempts = []
    if env_config.LEAGUE_ID:
        attempts.append(("league", f"{ESPN_API}/seasons/{season}/segments/0/leagues/{env_config.LEAGUE_ID}"))
    attempts.append(("espn_default", f"{ESPN_API}/seasons/{season}/segments/0/leaguedefaults/3"))

    rows, last_error = [], None
    for source, url in attempts:
        try:
            rows = _parse_players(_espn_request(session, url, season, week), season, week, source)
        except Exception as exc:  # noqa: BLE001  (network / auth / JSON problems)
            last_error = exc
            continue
        if rows:
            break
    if not rows:
        raise RuntimeError(f"ESPN gave no projections for {season} week {week}: {last_error}")

    espn = pd.DataFrame(rows)
    rescored = [sum(espn_channel_points(json.loads(s), SCORING_RULES).values()) for s in espn["espn_stats_json"]]
    league = espn["espn_source"] == "league"
    applied = pd.to_numeric(espn["espn_applied_total"], errors="coerce")
    espn["espn_proj"] = np.where(league & applied.notna(), applied, rescored)
    espn.loc[(espn["position"] == "D/ST") & ~league, "espn_proj"] = np.nan
    espn["key"] = espn["espn_name"].map(name_key)
    return espn


def apply_espn_blend(projection, season, week, weights=None, espn=None, verbose=True):
    """pred_median = w*ours + (1-w)*ESPN per position; floor/ceiling scaled by the same ratio."""
    from espn_benchmark import name_key

    weights = weights if weights is not None else load_weights()
    if not weights:
        if verbose:
            print("  ESPN blend skipped: no benchmark/output/espn_blend_weights.json (run espn_benchmark.py)")
        return projection
    if espn is None:
        try:
            espn = espn_week_projections(season, week)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  ESPN blend skipped: couldn't fetch ESPN projections ({exc})")
            return projection

    out = projection.copy()
    lookup = (espn.dropna(subset=["espn_proj"])
              .assign(position=lambda d: d["position"].astype(str).str.upper())
              .drop_duplicates(["key", "position"])
              .set_index(["key", "position"])["espn_proj"])
    keys = list(zip(out["name"].map(name_key), out["position"].astype(str).str.upper()))
    espn_vals = pd.Series([lookup.get(k, np.nan) for k in keys], index=out.index, dtype=float)
    w = out["position"].astype(str).str.upper().map(weights).astype(float)

    ours = pd.to_numeric(out["pred_median"], errors="coerce")
    out["ours_before_blend"] = ours
    out["espn_proj"] = espn_vals.round(2)
    out["blend_weight_ours"] = w

    rows = (ours > 0) & espn_vals.notna() & w.notna()
    new = w * ours + (1 - w) * espn_vals
    ratio = (new / ours).where(rows)
    out.loc[rows, "pred_median"] = new[rows]
    for col in ["pred_floor", "pred_ceiling"]:
        if col in out.columns:
            out.loc[rows, col] = pd.to_numeric(out.loc[rows, col], errors="coerce") * ratio[rows]
    if "predicted_points" in out.columns:
        out["predicted_points"] = out["pred_median"]

    if verbose:
        wtxt = ", ".join(f"{p} {v:.2f}" for p, v in weights.items())
        print(f"  blended {int(rows.sum())} of {len(out)} players with ESPN (weight on ours: {wtxt})")
    return out


def main():
    parser = argparse.ArgumentParser(description="Preview the ours+ESPN blend for one week.")
    parser.add_argument("--season", type=int, default=env_config.SEASON_ID)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--file", default=os.path.join(PROJECT_DIR, "final_roster_projection.csv"))
    args = parser.parse_args()
    projection = pd.read_csv(args.file)
    blended = apply_espn_blend(projection, args.season, args.week)
    cols = [c for c in ["name", "position", "ours_before_blend", "espn_proj", "pred_median"] if c in blended]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(blended[cols].to_string(index=False))


if __name__ == "__main__":
    main()
