"""
Export this week's projections for the web app
==============================================

    python export_web_data.py                 # next unplayed week through week 18
    python export_web_data.py --week 14
    python run_all.py                         # also runs this as step 14

The web app (web/) can't retrain the models on every visit, so this script
runs OUR model once for the whole fantasy-relevant NFL player pool (no
league needed: the pool comes from ESPN's public player list) and saves:

  web/ffweb/data/projections.json
      every player's projected points for each remaining week, split by
      scoring channel, plus next week's floor / ceiling and notes.
      The web app re-scores the channels with each visitor's league rules.

It also copies trade/engine.py, lineup.py and market.py into web/trade/ so the
web app uses exactly the same trade math as the Streamlit app.

Nothing league-specific or secret goes into the export: no league IDs,
team names or cookies. ESPN projections are never used here.
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

import env_config  # noqa: E402,F401  (loads .env so the scoring rules / caches match the weekly run)

WEB_DIR = os.path.join(PROJECT_DIR, "web")
EXPORT_PATH = os.path.join(WEB_DIR, "ffweb", "data", "projections.json")
POOL_SIZE = 700            # most-owned ESPN players kept (plus every D/ST and kicker in that list)
LAST_WEEK = 18
ESPN_POSITIONS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "D/ST"}
PLAYER_POOL_URL = ("https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
                   "/segments/0/leaguedefaults/3")


def log(message):
    print(f"[export] {message}", flush=True)


ADP_URL = "https://fantasyfootballcalculator.com/api/v1/adp/half-ppr?teams=12&year={season}&position=all"
ADP_POSITIONS = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "PK": "K", "DEF": "D/ST"}


def _name_key(name):
    import re
    name = re.sub(r"[.'\-]", "", str(name).lower())
    name = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name)
    return " ".join(name.split())


def fetch_adp(season):
    """Preseason ADP from Fantasy Football Calculator, keyed by (name, position).
    ESPN's own averageDraftPosition field is a placeholder (170 for everyone)."""
    try:
        response = requests.get(ADP_URL.format(season=season), timeout=30)
        response.raise_for_status()
        players = response.json().get("players", [])
    except Exception as exc:  # ADP is a nice-to-have: market value falls back to league draft + stats
        log(f"ADP unavailable ({exc}); continuing without it")
        return {}
    out = {}
    for player in players:
        position = ADP_POSITIONS.get(player.get("position"))
        if position == "D/ST":  # FFC names defenses by city; match them on team abbreviation
            team = {"WAS": "WSH"}.get(player.get("team"), player.get("team"))
            out[(team, position)] = player["adp"]
        elif position:
            out[(_name_key(player["name"]), position)] = player["adp"]
    log(f"ADP: {len(out)} players from Fantasy Football Calculator")
    return out


def fetch_player_pool(season, week, size=POOL_SIZE):
    """Most-owned fantasy players from ESPN's public player list (no login needed)."""
    from espn_api.football.constant import POSITION_MAP, PRO_TEAM_MAP

    flt = {"players": {"limit": 1500, "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
                       "filterSlotIds": {"value": [0, 2, 4, 6, 16, 17]}}}
    response = requests.get(PLAYER_POOL_URL.format(season=season),
                            params={"view": "kona_player_info", "scoringPeriodId": week},
                            headers={"X-Fantasy-Filter": json.dumps(flt)}, timeout=60)
    response.raise_for_status()
    rows = []
    for entry in response.json().get("players", []):
        player = entry.get("player", {})
        position = ESPN_POSITIONS.get(player.get("defaultPositionId"))
        if position is None:
            continue
        rows.append({
            "espn_id": int(player["id"]),
            "name": player.get("fullName", ""),
            "position": position,
            "pro_team": PRO_TEAM_MAP.get(player.get("proTeamId", 0), "None"),
            "lineup_slot": "BE",
            "eligible_slots": "|".join(str(POSITION_MAP.get(s, "")) for s in player.get("eligibleSlots", [])),
            "injury_status": player.get("injuryStatus") or "ACTIVE",
            "percent_owned": float((player.get("ownership") or {}).get("percentOwned") or 0.0),
            "adp": None,
            "fantasy_team_id": 0,
            "fantasy_team": "",
        })
    pool = pd.DataFrame(rows).sort_values("percent_owned", ascending=False)
    pool = pool[pool["pro_team"] != "None"]
    top = pool.head(size)
    dst = pool[pool["position"] == "D/ST"]
    pool = pd.concat([top, dst]).drop_duplicates("espn_id").reset_index(drop=True)
    adp = fetch_adp(season)
    def lookup(row):
        if row["position"] == "D/ST":
            return adp.get((row["pro_team"], "D/ST"))
        return adp.get((_name_key(row["name"]), row["position"]))
    pool["adp"] = pool.apply(lookup, axis=1)
    log(f"player pool: {len(pool)} players "
        f"({', '.join(f'{p} {n}' for p, n in pool['position'].value_counts().items())})")
    return pool


def next_week_projection(pool, season, week, ctx, base, use_weather=True):
    """Matchup-model (+ weather) projection with floor / ceiling for next week, offense only."""
    from matchup.project_week import project_week

    roster = pool[pool["position"].isin(["QB", "RB", "WR", "TE", "K"])][
        ["name", "position", "pro_team", "lineup_slot", "eligible_slots", "injury_status"]].copy()
    roster["expected_return_this_week"] = False
    roster = roster.reset_index(drop=True)
    projection, _ = project_week(season, week, roster=roster, ctx=ctx, base=base,
                                 verbose=False, retrain=False, write_outputs=False)
    if use_weather:
        adj_path = os.path.join(PROJECT_DIR, "weather", "output", "weekly_weather_adjustments.csv")
        try:
            adj = pd.read_csv(adj_path)
            if {"season", "week"} <= set(adj.columns) and ((adj["season"] == season) & (adj["week"] == week)).any():
                from weather.apply_weather import apply_weather_adjustments
                projection = apply_weather_adjustments(projection)
            else:
                log(f"weather file is not for {season} week {week}: weather not applied "
                    "(run_all.py step 5 makes it)")
        except FileNotFoundError:
            log("no weather forecast file: weather not applied")
    out = {}
    for _, row in projection.iterrows():
        median = pd.to_numeric(row.get("pred_median"), errors="coerce")
        if pd.isna(median):
            continue
        out[(row["name"], str(row["position"]).upper())] = {
            "points": float(median),
            "floor": _num(row.get("pred_floor")),
            "ceiling": _num(row.get("pred_ceiling")),
            "why": "; ".join(t for t in (_text(row.get("projection_note")) if any(k in str(row.get("projection_note")) for k in ("questionable", "may rest")) else "", _text(row.get("matchup_notes"))) if t),
        }
    return out


def _num(value):
    value = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(value) else round(float(value), 2)


def _text(value):
    value = "" if value is None else str(value)
    return "" if value.lower() == "nan" else value


def benchmark_summary():
    """Our average miss vs ESPN's on finished weeks (from espn_benchmark.py), if it has been run."""
    path = os.path.join(PROJECT_DIR, "benchmark", "output", "espn_benchmark_by_position.csv")
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    table = table[table["sample"] == "relevant"]
    return [{"position": r["position"], "n": int(r["n"]), "mae_ours": round(float(r["mae_ours"]), 2),
             "mae_espn": round(float(r["mae_espn"]), 2), "winner": r["winner"]}
            for _, r in table.iterrows()]


def sync_trade_engine():
    """Copy the trade math into the web app so both use the same code."""
    target = os.path.join(WEB_DIR, "trade")
    os.makedirs(target, exist_ok=True)
    header = "# GENERATED COPY of trade/{name}: edit the original, then run export_web_data.py\n"
    for name in ("engine.py", "lineup.py", "market.py"):
        with open(os.path.join(PROJECT_DIR, "trade", name), encoding="utf-8") as src:
            code = src.read()
        with open(os.path.join(target, name), "w", encoding="utf-8", newline="\n") as dst:
            dst.write(header.format(name=name) + code)
    with open(os.path.join(target, "__init__.py"), "w", encoding="utf-8", newline="\n") as init:
        init.write('"""Generated copy of the project\'s trade engine (see export_web_data.py)."""\n')


def export(season=None, week=None, ctx=None, base=None, use_weather=True, pool_size=POOL_SIZE):
    started = time.time()
    from custom_scoring import load_league_scoring_rules
    from trade import ros

    season = season or env_config.SEASON_ID
    inputs = ros.load_model_inputs(season, verbose=False)
    week = week or ros.next_unplayed_week(inputs["schedule"], season)
    log(f"projecting {season} weeks {week}-{LAST_WEEK}")

    pool = fetch_player_pool(season, week, pool_size)

    if ctx is None or base is None:
        from matchup.common import FIRST_SEASON
        from matchup.evaluate import build_base_features
        from matchup.features import build_context
        log("building matchup data (this is the slow part when run on its own) ...")
        ctx = build_context(range(FIRST_SEASON, season + 1), current_season=season, verbose=False)
        base = build_base_features(range(FIRST_SEASON, season + 1), verbose=False)

    nxt = {}
    try:
        nxt = next_week_projection(pool, season, week, ctx, base, use_weather)
        log(f"week {week}: matchup + weather projections for {len(nxt)} players")
    except Exception as exc:  # noqa: BLE001
        log(f"matchup model failed ({exc}); week {week} uses the main model")

    weekly, _ = ros.build_ros(season, week, pool, LAST_WEEK, next_week={k: v["points"] for k, v in nxt.items()},
                              inputs=inputs, verbose=False, keep_channels=True)

    players = []
    by_id = {pid: group.sort_values("week") for pid, group in weekly.groupby("espn_id")}
    for _, player in pool.iterrows():
        group = by_id.get(player["espn_id"])
        if group is None:
            continue
        weeks = {}
        for _, row in group.iterrows():
            entry = {"pts": round(float(row["points"]), 2), "opp": _text(row.get("opponent_team")),
                     "ch": row.get("channels") or {}}
            note = _text(row.get("note"))
            if note:
                entry["note"] = note
            if int(row["week"]) == week:
                extra = nxt.get((player["name"], player["position"]))
                if extra:
                    entry.update({"floor": extra["floor"], "ceil": extra["ceiling"]})
                    if extra["why"]:
                        entry["why"] = extra["why"]
            weeks[str(int(row["week"]))] = entry
        players.append({
            "id": int(player["espn_id"]), "name": player["name"], "pos": player["position"],
            "team": player["pro_team"], "status": player["injury_status"],
            "owned": round(float(player["percent_owned"]), 1),
            "adp": round(float(player["adp"]), 1) if pd.notna(player.get("adp")) and player["adp"] > 0 else None,
            "weeks": weeks,
        })

    # The league rules the channels were computed with (so the web app can convert them)
    try:
        with open(os.path.join(PROJECT_DIR, "league_config.json")) as fh:
            base_rules = {r["stat"]: r["points"] for r in json.load(fh).get("scoring_rules", [])}
    except FileNotFoundError:
        base_rules = {}
    rules = load_league_scoring_rules()
    base_rules = {**{"PY": 1 / rules["passing_yards_per_point"], "RY": 1 / rules["rushing_yards_per_point"],
                     "REY": 1 / rules["receiving_yards_per_point"], "REC": rules["reception"],
                     "PTD": rules["passing_td"], "RTD": rules["rushing_td"], "RETD": rules["receiving_td"],
                     "INTT": rules["interceptions"], "FUML": rules["fumbles_lost"],
                     "2PC": rules["two_pt_conversion"]}, **base_rules}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "season": int(season),
        "start_week": int(week),
        "last_week": LAST_WEEK,
        "base_rules": base_rules,
        "benchmark": benchmark_summary(),
        "players": players,
    }
    os.makedirs(os.path.dirname(EXPORT_PATH), exist_ok=True)
    with open(EXPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    sync_trade_engine()
    size_mb = os.path.getsize(EXPORT_PATH) / 1e6
    log(f"saved {len(players)} players to {os.path.relpath(EXPORT_PATH, PROJECT_DIR)} "
        f"({size_mb:.1f} MB) in {time.time() - started:.0f}s")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--no-weather", action="store_true")
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE)
    args = parser.parse_args()
    export(args.season, args.week, use_weather=not args.no_weather, pool_size=args.pool_size)
