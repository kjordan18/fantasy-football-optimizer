"""
Everything the web app does for one league, given a league URL (and ESPN
cookies for a private league):

  1. pull every roster, the free-agent pool and the league settings from ESPN
  2. re-score the precomputed projections (ffweb/data/projections.json, made
     by export_web_data.py from our own model) with that league's rules
  3. build the same LeagueModel the Streamlit trade app uses and return the
     lineup, waiver moves, power rankings, positional scarcity, trade ideas,
     and anything the trade simulator needs

Cookies are only passed to ESPN for this request and are never logged or saved.
"""

import hashlib
import json
import math
import os
import re
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from ffweb.scoring import Rescorer
from trade.engine import LeagueModel
from trade.lineup import SLOT_LABELS, best_lineup, eligibility_matrix
from trade.market import market_balance, market_values

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "projections.json")
FREE_AGENTS_PER_POSITION = 40
POSITIONS = ("QB", "RB", "WR", "TE", "K", "D/ST")
CACHE_SECONDS = 15 * 60
DEMO_TEAM = 3                    # demo opens on a team with a typical set of trade ideas
TRADE_SEARCH_PER_TEAM = 6          # best players per side considered by the trade finder

_DATA = None
_CACHE = {}


class UserError(Exception):
    """Something the visitor can fix (bad URL, private league, wrong cookies)."""


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def parse_league_url(url):
    """League ID (and season / team when present) from a league link, an ESPN app share text, or a bare ID."""
    text = (url or "").strip()
    if text.isdigit():
        return {"league_id": int(text)}
    out = {}
    for key, name in (("leagueid", "league_id"), ("seasonid", "season"), ("teamid", "team_id")):
        match = re.search(rf"[?&#/]{key}[=/](\d+)", text, flags=re.IGNORECASE)
        if match:
            out[name] = int(match.group(1))
    if "league_id" not in out:
        raise UserError("Couldn't find a league ID in that. Paste your league link (it contains leagueId=) "
                        "or just the league ID number. On a phone, see 'On your phone?' below the box.")
    return out


def projections():
    global _DATA
    if _DATA is None:
        if not os.path.exists(DATA_PATH):
            raise RuntimeError("No projections exported yet (run export_web_data.py)")
        with open(DATA_PATH, encoding="utf-8") as fh:
            _DATA = json.load(fh)
        _DATA["by_id"] = {p["id"]: p for p in _DATA["players"]}
        _DATA["by_name"] = {(p["name"].casefold(), p["pos"]): p for p in _DATA["players"]}
    return _DATA


# --------------------------------------------------------------------------
# ESPN
# --------------------------------------------------------------------------
def _owner_ids(team):
    owners = getattr(team, "owners", None) or []
    ids = [o.get("id") if isinstance(o, dict) else o for o in owners]
    return {str(i).strip("{}").lower() for i in ids if i}


def fetch_league(league_id, season, espn_s2=None, swid=None):
    from espn_api.football import League
    from espn_api.requests.espn_requests import ESPNAccessDenied, ESPNInvalidLeague, ESPNUnknownError

    espn_s2 = (espn_s2 or "").strip() or None
    swid = (swid or "").strip() or None
    if swid and not swid.startswith("{"):
        swid = "{" + swid.strip("{}") + "}"
    if bool(espn_s2) != bool(swid):
        raise UserError("Paste both cookies (espn_s2 and SWID), or neither for a public league.")
    kwargs = {"league_id": league_id, "year": season}
    if espn_s2:
        kwargs.update(espn_s2=espn_s2, swid=swid)
    try:
        return League(**kwargs)
    except ESPNAccessDenied:
        if espn_s2:
            raise UserError("ESPN rejected those cookies. Copy fresh espn_s2 and SWID values while signed in.")
        raise UserError("This league is private. Add your espn_s2 and SWID cookies (see 'Private league?').")
    except ESPNInvalidLeague:
        raise UserError(f"ESPN has no league {league_id} for the {season} season.")
    except ESPNUnknownError as exc:
        raise UserError(f"ESPN returned an error: {exc}")


def _player_row(player, team_id, team_name):
    return {
        "fantasy_team_id": team_id,
        "fantasy_team": team_name,
        "espn_id": getattr(player, "playerId", None),
        "name": player.name,
        "position": player.position,
        "pro_team": player.proTeam,
        "lineup_slot": getattr(player, "lineupSlot", "") or ("FA" if team_id == 0 else "BE"),
        "eligible_slots": "|".join(getattr(player, "eligibleSlots", []) or []),
        "injury_status": getattr(player, "injuryStatus", "") or "",
        "ppg": getattr(player, "avg_points", None) or None,
    }


def draft_picks(league):
    """{espn_id: overall pick} from this league's draft (auction leagues: rank by winning bid)."""
    try:
        picks = list(league.draft or [])
    except Exception:  # noqa: BLE001
        return {}
    n_teams = max(len(league.teams), 1)
    if picks and any((getattr(p, "bid_amount", 0) or 0) > 0 for p in picks):
        ordered = sorted(picks, key=lambda p: -(getattr(p, "bid_amount", 0) or 0))
        return {str(p.playerId): i + 1 for i, p in enumerate(ordered)}
    return {str(p.playerId): (p.round_num - 1) * n_teams + p.round_pick for p in picks if p.round_num}


def league_snapshot(league, my_team_id=None, swid=None):
    """Same snapshot trade/league_data.py builds, for any league."""
    rows, teams = [], []
    for team in league.teams:
        name = (team.team_name or f"Team {team.team_id}").strip()
        teams.append({"team_id": team.team_id, "name": name, "abbrev": getattr(team, "team_abbrev", ""),
                      "wins": getattr(team, "wins", 0), "losses": getattr(team, "losses", 0),
                      "ties": getattr(team, "ties", 0),
                      "points_for": round(float(getattr(team, "points_for", 0) or 0), 1),
                      "standing": getattr(team, "standing", None)})
        rows += [_player_row(p, team.team_id, name) for p in team.roster]

    if my_team_id is None and swid:
        key = swid.strip().strip("{}").lower()
        mine = next((t for t in league.teams if key in _owner_ids(t)), None)
        my_team_id = mine.team_id if mine else None
    if my_team_id is not None and my_team_id not in {t["team_id"] for t in teams}:
        my_team_id = None

    rostered = {r["espn_id"] for r in rows}
    for position in POSITIONS:
        try:
            for player in league.free_agents(size=FREE_AGENTS_PER_POSITION, position=position):
                if player.playerId not in rostered:
                    rows.append(_player_row(player, 0, "Free agent"))
                    rostered.add(player.playerId)
        except Exception:  # noqa: BLE001  (some leagues hide free agents without a login)
            pass

    settings = league.settings
    periods = {int(k): [int(w) for w in v] for k, v in (settings.matchup_periods or {}).items()}
    regular = sorted(w for k, ws in periods.items() if k <= settings.reg_season_count for w in ws)
    playoffs = sorted(w for k, ws in periods.items() if k > settings.reg_season_count for w in ws)
    final = int(getattr(league, "finalScoringPeriod", 0) or (max(regular + playoffs) if periods else 17))
    slot_counts = {k: int(v) for k, v in settings.position_slot_counts.items() if int(v or 0) > 0}
    rules = {}
    for item in settings.scoring_format or []:
        abbr = item.get("abbr") or item.get("label") or str(item.get("id"))
        rules[abbr] = float(item.get("points") or 0)
    snapshot = {
        "league_name": getattr(settings, "name", "") or "",
        "season": league.year,
        "current_week": getattr(league, "current_week", None),
        "final_week": final,
        "playoff_weeks": [w for w in playoffs if w <= final],
        "slot_counts": slot_counts,
        "roster_size": sum(v for k, v in slot_counts.items() if k != "IR"),
        "my_team_id": my_team_id,
        "teams": teams,
        "scoring": rules,
        "draft": draft_picks(league),
        "schedule": league_schedule(league, periods),
    }
    return snapshot, pd.DataFrame(rows)


def league_schedule(league, periods):
    """{week: {team_id: opponent_team_id}} for every scoring week ESPN has a matchup for."""
    out = {}
    for team in league.teams:
        for index, opponent in enumerate(getattr(team, "schedule", None) or []):
            opp_id = getattr(opponent, "team_id", None)
            if opp_id is None or opp_id == team.team_id:
                continue                                   # bye (playoff byes show the team itself)
            for week in periods.get(index + 1, [index + 1]):
                out.setdefault(int(week), {})[team.team_id] = opp_id
    return out


def demo_schedule(n_teams, weeks):
    """Round-robin schedule (circle method) for the demo league."""
    ids = list(range(1, n_teams + 1))
    out = {}
    for week in weeks:
        rot = (week - 1) % (n_teams - 1)
        order = [ids[0]] + ids[1:][rot:] + ids[1:][:rot]
        out[week] = {}
        for i in range(n_teams // 2):
            a, b = order[i], order[-1 - i]
            out[week][a], out[week][b] = b, a
    return out


# --------------------------------------------------------------------------
# Demo league (no ESPN account needed)
# --------------------------------------------------------------------------
DEMO_TEAMS = ["Gridiron Gurus", "Red Zone Rebels", "Fourth & Long", "Hail Mary Heroes", "Blitz Brigade",
              "The Audibles", "Two-Minute Drill", "Pick Six Posse", "Sunday Scaries", "Waiver Wire Warriors"]
DEMO_ROSTER = {"QB": 2, "RB": 5, "WR": 5, "TE": 2, "K": 1, "D/ST": 1}
DEMO_SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "D/ST": 1, "K": 1, "BE": 7, "IR": 1}


def demo_league():
    """A made-up 10-team half-PPR league, drafted from our own projections with some noise.

    Same every time (fixed seed), so visitors see stable results. Players are real NFL
    players with this week's projections; the league, teams and records are fictional.
    """
    data = projections()
    rng = np.random.default_rng(2026)
    pool = []
    for p in data["players"]:
        total = sum(w.get("pts", 0.0) for w in p["weeks"].values())
        pool.append((total * rng.lognormal(0, 0.18), p))
    pool.sort(key=lambda x: -x[0])
    n = len(DEMO_TEAMS)
    counts = {t: dict.fromkeys(DEMO_ROSTER, 0) for t in range(1, n + 1)}
    taken, rows, draft = set(), [], {}
    rounds = sum(DEMO_ROSTER.values())
    for rnd in range(rounds):
        order = range(1, n + 1) if rnd % 2 == 0 else range(n, 0, -1)
        for tid in order:
            need_k_dst = rnd >= rounds - 2
            for value, p in pool:
                pos = p["pos"]
                if p["id"] in taken or counts[tid][pos] >= DEMO_ROSTER[pos]:
                    continue
                if (pos in ("K", "D/ST")) != need_k_dst:   # kickers and defenses go in the last two rounds
                    continue
                taken.add(p["id"])
                counts[tid][pos] += 1
                rows.append(_demo_row(p, tid, DEMO_TEAMS[tid - 1], rnd + 1))
                draft[str(p["id"])] = len(draft) + 1
                break
    for p in data["players"]:
        if p["id"] not in taken:
            rows.append(_demo_row(p, 0, "Free agent", None))
    wins = rng.integers(3, 10, size=n)
    start = int(data["start_week"])
    played = max(start - 1, 1)
    teams = [{"team_id": i + 1, "name": name, "abbrev": "", "wins": int(min(wins[i], played)),
              "losses": int(played - min(wins[i], played)), "ties": 0, "points_for": 0.0, "standing": None}
             for i, name in enumerate(DEMO_TEAMS)]
    final = 17
    snapshot = {
        "league_name": "Demo League (fictional teams, real projections)",
        "season": data["season"], "current_week": start, "final_week": final,
        "playoff_weeks": [15, 16, 17], "slot_counts": DEMO_SLOTS,
        "roster_size": sum(v for k, v in DEMO_SLOTS.items() if k != "IR"),
        "my_team_id": None, "teams": teams, "scoring": dict(data["base_rules"]), "demo": True, "draft": draft,
        "schedule": demo_schedule(n, range(start, final + 1)),
    }
    return snapshot, pd.DataFrame(rows)


def _demo_row(p, team_id, team_name, draft_round):
    return {"fantasy_team_id": team_id, "fantasy_team": team_name, "espn_id": p["id"], "name": p["name"],
            "position": p["pos"], "pro_team": p["team"], "lineup_slot": "BE" if team_id else "FA",
            "eligible_slots": "", "injury_status": p.get("status", ""), "draft_round": draft_round}


# --------------------------------------------------------------------------
# Projections for this league
# --------------------------------------------------------------------------
def league_weekly(players, snapshot):
    """ros_weekly-style table (one row per player-week) in this league's scoring."""
    data = projections()
    rescorer = Rescorer(data["base_rules"], snapshot["scoring"])
    start = max(int(data["start_week"]), int(snapshot.get("current_week") or 0))   # never project played weeks
    weeks = [w for w in range(start, int(snapshot["final_week"]) + 1) if str(w) in _any_weeks(data)]
    playoff = set(snapshot.get("playoff_weeks", []))
    rows, nxt, missing = [], {}, []
    for _, player in players.iterrows():
        position = str(player["position"]).upper()
        if position not in POSITIONS:
            continue
        proj = data["by_id"].get(int(player["espn_id"])) if pd.notna(player["espn_id"]) else None
        proj = proj or data["by_name"].get((str(player["name"]).casefold(), position))
        if proj is None and int(player["fantasy_team_id"]) != 0:
            missing.append(player["name"])
        for week in weeks:
            entry = (proj or {}).get("weeks", {}).get(str(week), {})
            pts, floor, ceil = rescorer.convert(entry.get("pts", 0.0), entry.get("ch"),
                                                entry.get("floor"), entry.get("ceil"))
            rows.append({
                "espn_id": player["espn_id"], "name": player["name"], "position": position,
                "fantasy_team_id": int(player["fantasy_team_id"]), "fantasy_team": player["fantasy_team"],
                "nfl_team": player["pro_team"], "eligible_slots": player["eligible_slots"],
                "injury_status": player["injury_status"], "week": week, "is_playoff": week in playoff,
                "opponent_team": entry.get("opp", ""), "points": round(float(pts or 0.0), 2),
                "note": entry.get("note", "" if proj else "not in the projection pool"),
            })
            if week == start and int(data["start_week"]) == start:
                nxt[str(int(player["espn_id"]))] = {
                    "floor": None if floor is None else round(floor, 1),
                    "ceil": None if ceil is None else round(ceil, 1),
                    "why": entry.get("why", ""),
                }
    return pd.DataFrame(rows), nxt, missing, weeks


def _any_weeks(data):
    if "_weeks" not in data:
        data["_weeks"] = set().union(*(p["weeks"].keys() for p in data["players"])) if data["players"] else set()
    return data["_weeks"]


# --------------------------------------------------------------------------
# Model (cached per league for a few minutes so the trade simulator is fast)
# --------------------------------------------------------------------------
def league_model(payload):
    data = projections()
    if payload.get("demo"):
        team_id = int(payload.get("team_id") or DEMO_TEAM)
        key = f"demo|{team_id}|{data['generated_at']}"
        hit = _CACHE.get(key)
        if hit and time.time() - hit["at"] < CACHE_SECONDS:
            return hit
        snapshot, players = demo_league()
        snapshot["my_team_id"] = team_id if team_id in {t["team_id"] for t in snapshot["teams"]} else 1
        return _build(key, snapshot, players, "demo")
    parsed = parse_league_url(payload.get("league_url", ""))
    season = int(parsed.get("season") or data["season"])
    if season != int(data["season"]):
        raise UserError(f"Projections are for the {data['season']} season; that link is for {season}.")
    team_id = payload.get("team_id") or parsed.get("team_id")
    team_id = int(team_id) if team_id not in (None, "") else None
    s2, swid = payload.get("espn_s2"), payload.get("swid")
    key = hashlib.sha256(f"{parsed['league_id']}|{season}|{team_id}|{s2}|{swid}|{data['generated_at']}"
                         .encode()).hexdigest()
    hit = _CACHE.get(key)
    if hit and time.time() - hit["at"] < CACHE_SECONDS:
        return hit
    league = fetch_league(parsed["league_id"], season, s2, swid)
    snapshot, players = league_snapshot(league, team_id, swid)
    return _build(key, snapshot, players, parsed["league_id"])


def _build(key, snapshot, players, league_id):
    weekly, nxt, missing, weeks = league_weekly(players, snapshot)
    if weekly.empty:
        raise UserError("No projections left for this league's season (the fantasy season may be over).")
    model = LeagueModel(weekly, snapshot)
    ids = pd.to_numeric(weekly["espn_id"], errors="coerce")
    notes = weekly[weekly["note"].astype(str).str.len() > 0]
    model.notes = {(str(int(ids[i])) if pd.notna(ids[i]) else f"{r['name']}|{r['position']}", int(r["week"])): str(r["note"])
                   for i, r in notes.iterrows()}
    data = projections()
    adp = {str(p["id"]): p.get("adp") for p in data["players"]}
    ppg = {}
    if "ppg" in players:
        ppg = {str(int(i)): float(v) for i, v in zip(players["espn_id"], players["ppg"])
               if pd.notna(i) and pd.notna(v) and v}
    model.market, signals = market_values(model.info, snapshot.get("draft"), adp, ppg)
    snapshot["market_signals"] = signals
    entry = {"at": time.time(), "model": model, "snapshot": snapshot, "next": nxt, "missing": missing,
             "weeks": weeks, "league_id": league_id}
    for old in [k for k, v in _CACHE.items() if time.time() - v["at"] > CACHE_SECONDS]:
        _CACHE.pop(old, None)
    _CACHE[key] = entry
    return entry


def _label(slot):
    return SLOT_LABELS.get(slot, slot)


def _player(model, pid, nxt=None):
    info = model.info.loc[pid]
    out = {"id": pid, "mkt": round(float((model.market or {}).get(pid, 0.0)), 2), "name": info["name"], "pos": info["position"], "team": info["nfl_team"],
           "status": str(info.get("injury_status") or ""), "ros": round(float(model.ros[pid]), 1),
           "vor": round(float(model.vor.get(pid, 0.0)), 1), "next": round(float(model.points[pid][0]), 1),
           "opp": str(model.opponents.loc[pid].iloc[0]) if len(model.weeks) else "",
           "wk": [round(float(x), 1) for x in model.points[pid]],
           "wk_opp": [str(x) for x in model.opponents.loc[pid]]}
    if nxt is not None:
        extra = nxt.get(pid, {})
        out.update({"floor": extra.get("floor"), "ceil": extra.get("ceil"), "why": extra.get("why", "")})
    return out


def _week_player(model, pid, w, nxt=None):
    """A player's row for week index w (points and NFL opponent that week)."""
    out = _player(model, pid, nxt if w == 0 else None)
    out["next"] = round(float(model.points[pid][w]), 1)
    out["opp"] = str(model.opponents.loc[pid].iloc[w])
    note = model.notes.get((pid, model.weeks[w]), "") if hasattr(model, "notes") else ""
    if note:
        out["note"] = note
    return out


def lineup_for_week(model, ids, nxt, w=0):
    """Best starting lineup for week index w (0 = next week), plus the bench."""
    if not ids:
        return [], []
    if w:
        pts = np.array([model.points[p][w] for p in ids])
        elig = eligibility_matrix([model.pos[p] for p in ids],
                                  model.info.loc[ids, "eligible_slots"].fillna("").tolist(), model.slots)
        _, assignment = best_lineup(pts, elig)
        starters = sorted(((s, ids[r]) for r, s in assignment.items()), key=lambda x: x[0])
        used, filled = {pid for _, pid in starters}, {s for s, _ in starters}
        lineup = [{"slot": _label(model.slots[s]), **_week_player(model, pid, w)} for s, pid in starters]
        lineup += [{"slot": _label(model.slots[s]), "name": "(empty)", "next": 0.0}
                   for s in range(len(model.slots)) if s not in filled]
        bench = sorted((_week_player(model, p, w) for p in ids if p not in used), key=lambda r: -r["next"])
        return lineup, bench
    pts = np.array([model.points[p][0] for p in ids])
    elig = eligibility_matrix([model.pos[p] for p in ids], model.info.loc[ids, "eligible_slots"].fillna("").tolist(),
                              model.slots)
    _, assignment = best_lineup(pts, elig)
    starters = sorted(((s, ids[r]) for r, s in assignment.items()), key=lambda x: x[0])
    used = {pid for _, pid in starters}
    filled = {s for s, _ in starters}
    lineup = [{"slot": _label(model.slots[s]), **_week_player(model, pid, 0, nxt)} for s, pid in starters]
    lineup += [{"slot": _label(model.slots[s]), "name": "(empty)", "next": 0.0}
               for s in range(len(model.slots)) if s not in filled]
    bench = sorted((_week_player(model, p, 0, nxt) for p in ids if p not in used), key=lambda r: -r["next"])
    return lineup, bench


# Spread of one player's weekly score as a share of his projection, by position.
# Measured from the model's own floor / ceiling (10th / 90th percentile of past misses).
_SPREAD = {}


def spread_ratios():
    if not _SPREAD:
        by_pos = {}
        for p in projections()["players"]:
            for e in p["weeks"].values():
                if e.get("floor") is not None and e.get("ceil") is not None and e.get("pts", 0) > 3:
                    by_pos.setdefault(p["pos"], []).append((e["ceil"] - e["floor"]) / 2.563 / e["pts"])
        _SPREAD.update({pos: float(np.median(v)) for pos, v in by_pos.items() if len(v) >= 10})
        _SPREAD.setdefault("K", 0.45)
        _SPREAD.setdefault("D/ST", 0.75)
    return _SPREAD


def team_spread(lineup):
    ratios = spread_ratios()
    return math.sqrt(sum((ratios.get(r.get("pos"), 0.5) * max(r.get("next") or 0, 0)) ** 2 for r in lineup))


def win_probability(mine, theirs):
    """P(my starters outscore theirs), treating each player's score as independent and normal."""
    diff = sum(r.get("next") or 0 for r in mine) - sum(r.get("next") or 0 for r in theirs)
    sd = math.hypot(team_spread(mine), team_spread(theirs)) or 1.0
    return 0.5 * (1 + math.erf(diff / (sd * math.sqrt(2))))


def week_views(model, snapshot, me, nxt):
    """ESPN-style week-by-week view: your lineup, this week's opponent, and the league scoreboard."""
    schedule = {int(k): {int(a): int(b) for a, b in v.items()} for k, v in (snapshot.get("schedule") or {}).items()}
    names = model.team_names
    views = []
    for w, week in enumerate(model.weeks):
        lineups = {tid: lineup_for_week(model, ids, nxt, w) for tid, ids in model.rosters.items()}
        totals = {tid: round(sum(r["next"] for r in lu[0]), 1) for tid, lu in lineups.items()}
        pairs, seen = [], set()
        for a, b in sorted(schedule.get(week, {}).items()):
            if a in seen or b not in lineups or a not in lineups:
                continue
            seen |= {a, b}
            prob = win_probability(lineups[a][0], lineups[b][0])
            pairs.append({"a": a, "a_name": names.get(a, str(a)), "a_total": totals[a],
                          "b": b, "b_name": names.get(b, str(b)), "b_total": totals[b],
                          "a_win": round(prob, 3)})
        view = {"week": week, "playoff": week in model.playoff_weeks, "scoreboard": pairs,
                "rank": sorted(totals, key=lambda t: -totals[t]).index(me) + 1 if me in totals else None}
        if me in lineups:
            view["lineup"], view["bench"] = lineups[me]
            view["total"] = totals[me]
            opp = schedule.get(week, {}).get(me)
            if opp in lineups:
                view["opponent"] = {"id": opp, "name": names.get(opp, str(opp)), "total": totals[opp],
                                    "lineup": lineups[opp][0],
                                    "win": round(win_probability(lineups[me][0], lineups[opp][0]), 3)}
        views.append(view)
    return views


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
def clean(value):
    """JSON-safe copy: numpy numbers to Python, NaN / inf to None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def analyze(payload):
    started = time.time()
    entry = league_model(payload)
    model, snapshot, nxt = entry["model"], entry["snapshot"], entry["next"]
    data = projections()
    me = snapshot.get("my_team_id")
    teams = [{"id": t["team_id"], "name": t["name"],
              "record": f"{t['wins']}-{t['losses']}" + (f"-{t['ties']}" if t.get("ties") else "")}
             for t in snapshot["teams"]]
    result = {
        "league": {"id": entry["league_id"], "demo": bool(snapshot.get("demo")), "name": snapshot.get("league_name") or f"League {entry['league_id']}",
                   "season": snapshot["season"], "teams": teams, "my_team_id": me,
                   "slots": [_label(s) for s in model.slots], "weeks": model.weeks,
                   "playoff_weeks": model.playoff_weeks},
        "projections": {"generated_at": data["generated_at"], "start_week": data["start_week"],
                        "benchmark": data.get("benchmark")},
        "missing": entry["missing"][:20],
        "power_rankings": model.power_rankings().to_dict("records"),
        "scarcity": model.scarcity.to_dict("records"),
        "market_signals": snapshot.get("market_signals", []),
        "rosters": {str(tid): [_player(model, p) for p in sorted(ids, key=lambda p: -model.ros[p])]
                    for tid, ids in model.rosters.items()},
        "free_agents": sorted((_player(model, p, nxt) for p in model.free_agents), key=lambda r: -r["ros"]),
    }
    if me is not None and me in model.rosters:
        mine = model.rosters[me]
        lineup, bench = lineup_for_week(model, mine, nxt)
        _, swaps = model.improve_with_waivers(mine, max_moves=3, fa_per_position=3, drop_candidates=4)
        base = model.lineup_value(mine)[0]
        moves, ids = [], list(mine)
        for add, drop in swaps:
            new = [q for q in ids if q != drop] + [add]
            moves.append({"add": _player(model, add, nxt), "drop": _player(model, drop, nxt),
                          "gain": round(model.lineup_value(new)[0] - model.lineup_value(ids)[0], 1)})
            ids = new
        ideas = model.find_trades(me, top_n=TRADE_SEARCH_PER_TEAM, min_my_gain=2.0, their_tolerance=0.0,
                                  max_overpay=0.15, per_partner=2, per_player=3)
        result["my_team"] = {
            "lineup": lineup, "bench": bench,
            "weeks": week_views(model, snapshot, me, nxt),
            "lineup_total": round(sum(r["next"] for r in lineup), 1),
            "ros_lineup_points": round(base, 1),
            "waiver_moves": moves,
            "trade_ideas": [] if ideas.empty else [
                {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
                for row in ideas.head(12).to_dict("records")],
        }
    result["seconds"] = round(time.time() - started, 1)
    return clean(result)


def trade(payload):
    entry = league_model(payload)
    model = entry["model"]
    a, b = int(payload["team_a"]), int(payload["team_b"])
    if a == b or a not in model.rosters or b not in model.rosters:
        raise UserError("Pick two different teams.")
    a_sends = [str(p) for p in payload.get("a_sends", []) if str(p) in model.rosters[a]]
    b_sends = [str(p) for p in payload.get("b_sends", []) if str(p) in model.rosters[b]]
    if not a_sends and not b_sends:
        raise UserError("Add at least one player to the trade.")
    res = model.evaluate(a, b, a_sends, b_sends)

    def names(ids):
        return [model.info.at[p, "name"] for p in ids]

    def side(s):
        return {
            "team": s["team"], "before": s["before"], "after": s["after"], "delta": s["delta"],
            "weekly_before": s["weekly_before"], "weekly_after": s["weekly_after"],
            "sends": names(s["sends"]), "gets": names(s["gets"]),
            "dropped": names(s["dropped"]), "added": names(s["added"]),
            "waivers_with_trade": [f"add {model.info.at[x, 'name']} / drop {model.info.at[y, 'name']}"
                                   for x, y in s["waivers_with_trade"]],
            "vor_sent": s["vor_sent"], "vor_received": s["vor_received"],
            "depth_change": {k: list(v) for k, v in s["depth_change"].items()},
        }

    market = {}
    if model.market:
        market = {"a_view": round(market_balance(model.market, gets=b_sends, sends=a_sends), 3),
                  "b_view": round(market_balance(model.market, gets=a_sends, sends=b_sends), 3)}
    return clean({"weeks": res["weeks"], "playoff_weeks": res["playoff_weeks"], "a": side(res["a"]),
                  "b": side(res["b"]), "vor_balance": res["vor_balance"], "verdict": res["verdict"],
                  "market": market})


def meta(payload=None):
    """When the projections were made and how they compare with ESPN (for the methodology page)."""
    data = projections()
    by_pos = {}
    for p in data["players"]:
        by_pos[p["pos"]] = by_pos.get(p["pos"], 0) + 1
    return clean({"generated_at": data["generated_at"], "season": data["season"],
                  "start_week": data["start_week"], "players": len(data["players"]), "by_position": by_pos,
                  "benchmark": data.get("benchmark")})
