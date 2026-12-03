"""
Situation features: who is really starting, who is coming back, who is new, who is a rookie
==========================================================================================

Built from the gap analysis (espn_gap_analysis.py): most of ESPN's edge came from a
few situations our model handled badly. Everything here uses only information known
before kickoff, from nflverse (player stats, schedules, depth charts, player database).

Groups (added by matchup.features.attach_matchup_features):

  sit_qb       QB depth-chart rank at the QB slot and whether his team lists another QB1.
               Also drives two hand rules (apply_qb_rules): a QB who is not his team's
               QB1 gets the learned backup expectation, and anyone listed as his team's
               QB1 at another position (Taysom Hill) is also projected by the QB model.
  sit_return   consecutive team games missed right before this one, weeks since his last
               game, first game back, team games missed this season
  sit_newteam  changed teams flag, games in the current stint with this team, points per
               game in the current stint vs before it, weight of the new-team sample
  sit_rookie   rookie flag, years of experience, draft pick/round, career games, a prior
               (half-PPR points by position x draft bucket x experience, learned only from
               earlier seasons) and that prior blended with his own recent average

The backtest that decides which groups each position keeps is situations_benchmark.py;
its choice is saved in matchup/output/situation_groups.json.
"""

import json
import os
from bisect import bisect_left

import numpy as np
import pandas as pd

from matchup.common import CACHE_DIR, OUTPUT_DIR

GROUPS = {
    "sit_qb": ["sit_qb_rank", "sit_team_has_qb1", "sit_qb1_doubtful", "sit_last_attempts", "sit_not_qb1"],
    "sit_return": ["sit_missed_streak", "sit_weeks_since_last", "sit_first_back", "sit_season_missed"],
    "sit_newteam": ["sit_changed_team", "sit_stint_games", "sit_stint_ppg", "sit_pre_stint_ppg",
                    "sit_stint_weight", "sit_stint_vs_before"],
    "sit_rookie": ["sit_rookie", "sit_years_exp", "sit_draft_pick", "sit_draft_round", "sit_career_games",
                   "sit_prior_pts", "sit_prior_weight", "sit_prior_blend"],
}
GROUP_LABELS = {
    "sit_qb": "QB depth-chart gating",
    "sit_return": "Return from absence",
    "sit_newteam": "New team",
    "sit_rookie": "Rookie / draft-capital prior",
}
SELECTION_PATH = os.path.join(OUTPUT_DIR, "situation_groups.json")
_MEMO = {}


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------
def _players_db():
    if "players" in _MEMO:
        return _MEMO["players"]
    path = os.path.join(CACHE_DIR, "players_db.parquet")
    import time
    db = None
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 24 * 3600:
        db = pd.read_parquet(path)
    else:
        try:
            import nflreadpy as nfl
            db = nfl.load_players().to_pandas()[["gsis_id", "rookie_season", "draft_year", "draft_round", "draft_pick"]]
            db = db.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")
            db.to_parquet(path)
        except Exception:  # noqa: BLE001
            db = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(
                columns=["gsis_id", "rookie_season", "draft_year", "draft_round", "draft_pick"])
    _MEMO["players"] = db
    return db


def qb_depth(seasons, current_season):
    """(season, week, team, gsis_id) -> rank at the QB slot, pre-game. Past seasons cached on disk."""
    import availability
    seasons = sorted({int(s) for s in seasons if int(s) >= 2001})
    key = ("qb", tuple(seasons), int(current_season))
    if key in _MEMO:
        return _MEMO[key]
    past = [s for s in seasons if s < current_season]
    parts = []
    if past:
        path = os.path.join(CACHE_DIR, f"qb_depth_{past[0]}_{past[-1]}.pkl")
        if os.path.exists(path):
            parts.append(pd.read_pickle(path))
        else:
            d = _qb_rows(past, availability)
            d.to_pickle(path)
            parts.append(d)
    if current_season in seasons:
        try:
            parts.append(_qb_rows([current_season], availability))
        except Exception:  # noqa: BLE001
            pass
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["season", "week", "team", "gsis_id", "qb_rank"])
    _MEMO[key] = out
    return out


def _qb_rows(seasons, availability):
    old = [s for s in seasons if s <= availability.OLD_FORMAT_LAST_SEASON]
    new = [s for s in seasons if s > availability.OLD_FORMAT_LAST_SEASON]
    parts = []
    if old:
        parts.append(availability._old_depth(old))
    if new:
        parts.append(availability._new_depth(new))
    d = pd.concat(parts, ignore_index=True)
    d = d[d["position"] == "QB"]
    d = (d.groupby(["season", "week", "team", "gsis_id"], as_index=False)["rank"].min()
         .rename(columns={"rank": "qb_rank"}))
    d["season"], d["week"] = d["season"].astype(int), d["week"].astype(int)
    return d


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------
def attach_situations(frame, ctx):
    """Add every sit_* column to player-week rows (needs player_id, team, season, week, position)."""
    out = frame.copy()
    out = out.drop(columns=[c for g in GROUPS.values() for c in g if c in out.columns])
    stats = ctx["player_stats"]
    stats = stats[stats["season_type"] == "REG"] if "season_type" in stats else stats
    keep = ["player_id", "season", "week", "team", "position", "fantasy_points", "fantasy_points_ppr", "attempts"]
    stats = stats[[c for c in keep if c in stats]].copy()
    if "attempts" not in stats:
        stats["attempts"] = 0.0
    stats["half_ppr"] = (pd.to_numeric(stats["fantasy_points"], errors="coerce").fillna(0)
                         + pd.to_numeric(stats["fantasy_points_ppr"], errors="coerce").fillna(0)) / 2
    stats["t"] = stats["season"].astype(int) * 100 + stats["week"].astype(int)
    stats = stats.sort_values(["player_id", "t"])

    sched = ctx["schedules"]
    if "game_type" in sched:
        sched = sched[sched["game_type"] == "REG"]
    team_games = pd.concat([sched[["season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                            sched[["season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    team_weeks = {k: sorted(set(g["week"].astype(int))) for k, g in team_games.groupby(["team", "season"])}

    by_player = {pid: (g["t"].to_numpy(), g["team"].to_numpy(), g["half_ppr"].to_numpy(),
                       pd.to_numeric(g["attempts"], errors="coerce").fillna(0).to_numpy())
                 for pid, g in stats.groupby("player_id", sort=False)}

    n = len(out)
    cols = {c: np.full(n, np.nan) for c in GROUPS["sit_return"] + GROUPS["sit_newteam"]
            + ["sit_career_games", "sit_last_attempts"]}
    pids = out["player_id"].to_numpy()
    teams = out["team"].astype(str).to_numpy()
    seasons = out["season"].astype(int).to_numpy()
    weeks = out["week"].astype(int).to_numpy()
    for i in range(n):
        rec = by_player.get(pids[i])
        t_now = seasons[i] * 100 + weeks[i]
        if rec is None:
            ts, tm, pts, att = np.array([], int), np.array([], object), np.array([], float), np.array([], float)
        else:
            ts, tm, pts, att = rec
            k = bisect_left(ts, t_now)
            ts, tm, pts, att = ts[:k], tm[:k], pts[:k], att[:k]
        cols["sit_career_games"][i] = len(ts)
        cols["sit_last_attempts"][i] = float(att[-1]) if len(att) else 0.0
        played = set(int(x) for x in ts)
        tw = [w for w in team_weeks.get((teams[i], seasons[i]), []) if w < weeks[i]]
        season_played = [w for w in tw if seasons[i] * 100 + w in played]
        streak = 0
        for w in reversed(tw):
            if seasons[i] * 100 + w in played:
                break
            streak += 1
        if len(ts) == 0:
            cols["sit_missed_streak"][i] = 0
            cols["sit_weeks_since_last"][i] = 40
            cols["sit_first_back"][i] = 0
            cols["sit_season_missed"][i] = 0
        else:
            last = int(ts[-1])
            since = (seasons[i] - last // 100) * 18 + (weeks[i] - last % 100)
            cols["sit_missed_streak"][i] = streak
            cols["sit_weeks_since_last"][i] = min(since, 40)
            cols["sit_first_back"][i] = int(streak >= 1 and (len(season_played) > 0 or since <= 18 + weeks[i]))
            cols["sit_season_missed"][i] = len(tw) - len(season_played)
        # current stint with this team
        stint = 0
        for team in tm[::-1]:
            if team != teams[i]:
                break
            stint += 1
        before = len(ts) - stint
        cols["sit_stint_games"][i] = stint
        cols["sit_changed_team"][i] = int(len(ts) > 0 and before > 0 and stint < 17)
        stint_ppg = float(np.mean(pts[len(ts) - stint:][-8:])) if stint else np.nan
        pre_ppg = float(np.mean(pts[:before][-8:])) if before else np.nan
        cols["sit_stint_ppg"][i] = stint_ppg
        cols["sit_pre_stint_ppg"][i] = pre_ppg
        w = min(stint / 6.0, 1.0)
        cols["sit_stint_weight"][i] = w
        if before and stint:
            cols["sit_stint_vs_before"][i] = stint_ppg - pre_ppg
    for c, v in cols.items():
        out[c] = v

    # rookie / draft capital
    db = _players_db()
    info = db.set_index("gsis_id")
    rookie_season = out["player_id"].map(info["rookie_season"]) if len(info) else np.nan
    out["sit_years_exp"] = pd.to_numeric(out["season"] - rookie_season, errors="coerce").clip(lower=0)
    out["sit_rookie"] = (out["sit_years_exp"] == 0).astype(float)
    pick = pd.to_numeric(out["player_id"].map(info["draft_pick"]), errors="coerce") if len(info) else np.nan
    rnd = pd.to_numeric(out["player_id"].map(info["draft_round"]), errors="coerce") if len(info) else np.nan
    out["sit_draft_pick"] = pd.Series(pick, index=out.index).fillna(300)
    out["sit_draft_round"] = pd.Series(rnd, index=out.index).fillna(8)
    out = _rookie_prior(out, stats, info)

    # QB depth gating
    cur = int(ctx.get("current_season", out["season"].max()))
    qb = qb_depth(sorted(set(out["season"].astype(int))), cur)
    if not qb.empty:
        qb1_teams = set(map(tuple, qb.loc[qb["qb_rank"] == 1, ["season", "week", "team"]].to_numpy()))
        ranks = qb.rename(columns={"gsis_id": "player_id"}).drop(columns="team")
        ranks = ranks.groupby(["player_id", "season", "week"], as_index=False)["qb_rank"].min()
        out = out.merge(ranks.rename(columns={"qb_rank": "sit_qb_rank"}), on=["player_id", "season", "week"], how="left")
        out["sit_team_has_qb1"] = [float((int(s), int(w), str(t)) in qb1_teams)
                                   for s, w, t in zip(out["season"], out["week"], out["team"])]
        # is the listed QB1 doubtful/out on this week's injury report? then the "backup" may start
        hurt = _injured_ids(ctx)
        qb1 = qb[qb["qb_rank"] == 1]
        # ... or didn't play his team's previous game (IR / benched players drop off the injury report)
        appeared = set(zip(stats["player_id"], stats["t"].astype(int)))
        def missed_last(s, w, t, g):
            prev = [x for x in team_weeks.get((t, int(s)), []) if x < int(w)]
            return bool(prev) and (g, int(s) * 100 + prev[-1]) not in appeared
        hurt_teams = {(int(s), int(w), str(t)) for s, w, t, g in
                      qb1[["season", "week", "team", "gsis_id"]].itertuples(index=False)
                      if (int(s), int(w), g) in hurt or missed_last(s, w, str(t), g)}
        out["sit_qb1_doubtful"] = [float((int(s), int(w), str(t)) in hurt_teams)
                                   for s, w, t in zip(out["season"], out["week"], out["team"])]
    else:
        out["sit_qb_rank"], out["sit_team_has_qb1"], out["sit_qb1_doubtful"] = np.nan, 0.0, 0.0
    is_qb = out["position"].astype(str).str.upper() == "QB"
    # a real backup: another QB is listed #1, that QB1 isn't doubtful/out, and he didn't start his last game
    out["sit_not_qb1"] = (is_qb & (out["sit_team_has_qb1"] == 1) & (out["sit_qb_rank"] != 1)
                          & (out["sit_qb1_doubtful"] == 0) & (out["sit_last_attempts"] < 15)).astype(float)
    return out


def _injured_ids(ctx):
    """{(season, week, gsis_id)} listed doubtful or out on that week's final injury report."""
    inj = ctx.get("injuries")
    if inj is None or "report_status" not in inj:
        return set()
    if "game_type" in inj:
        inj = inj[inj["game_type"] == "REG"]
    st = inj["report_status"].astype(str).str.lower()
    bad = inj[st.isin(["doubtful", "out"])]
    return set(zip(bad["season"].astype(int), bad["week"].astype(int), bad["gsis_id"]))


def _bucket(pick):
    return pd.cut(pick, [0, 32, 64, 100, 180, 400], labels=["r1", "r2", "r3", "mid", "late/udfa"]).astype(str)


def _rookie_prior(out, stats, info):
    """Half-PPR points per game by position x draft bucket x (rookie / year 2), from seasons before this one."""
    s = stats.copy()
    if len(info):
        s["rookie_season"] = s["player_id"].map(info["rookie_season"])
        s["pick"] = pd.to_numeric(s["player_id"].map(info["draft_pick"]), errors="coerce").fillna(300)
    else:
        s["rookie_season"], s["pick"] = np.nan, 300
    s["exp"] = (s["season"] - s["rookie_season"]).clip(lower=0, upper=2)
    s = s.dropna(subset=["exp"])
    s["bucket"] = _bucket(s["pick"])
    s["pos"] = s["position"].astype(str).str.upper()
    out["sit_prior_pts"] = np.nan
    ob = _bucket(out["sit_draft_pick"])
    oexp = out["sit_years_exp"].clip(upper=2)
    for season in sorted(out["season"].unique()):
        hist = s[s["season"] < season]
        table = hist.groupby(["pos", "bucket", "exp"])["half_ppr"].mean()
        rows = out["season"] == season
        keys = zip(out.loc[rows, "position"].astype(str).str.upper(), ob[rows], oexp[rows])
        out.loc[rows, "sit_prior_pts"] = [table.get((p, b, e), np.nan) for p, b, e in keys]
    games = out["sit_career_games"].fillna(0)
    out["sit_prior_weight"] = 1.0 / (1.0 + games / 4.0)
    avg_cols = [c for c in out.columns if c.startswith("own_") and c.endswith("_points_avg6")]
    own = out[avg_cols].sum(axis=1, min_count=1) if avg_cols else pd.Series(np.nan, index=out.index)
    out["sit_prior_blend"] = np.where(
        out["sit_prior_pts"].notna(),
        out["sit_prior_weight"] * out["sit_prior_pts"] + (1 - out["sit_prior_weight"]) * own.fillna(out["sit_prior_pts"]),
        own)
    return out


# --------------------------------------------------------------------------
# selection + hand rules
# --------------------------------------------------------------------------
def load_selection(path=SELECTION_PATH):
    """{"groups": {position: [group, ...]}, "qb_rule": bool, "backup_qb_points": float} or None."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def extra_groups(position, groups, selection=None):
    """Situation groups to add for this position (from the saved backtest choice)."""
    selection = selection if selection is not None else load_selection()
    if not selection:
        return []
    return [g for g in selection.get("groups", {}).get(position, []) if groups.get(g)]


def backup_qb_points(train):
    """Median league points of QBs who were not their team's QB1 (training rows only)."""
    rows = train[(train["position"].astype(str).str.upper() == "QB") & (train.get("sit_not_qb1", 0) == 1)]
    target = "league_points" if "league_points" in rows else "actual"
    return float(rows[target].median()) if len(rows) >= 20 else 0.0


def apply_qb_rules(rows, pred, qb_pred=None, backup_points=0.0):
    """pred: projections for `rows` (same index). Returns adjusted projections.

    * QB who isn't his team's QB1 (another QB is) -> backup expectation
    * non-QB listed as his team's QB1 -> max(own projection, QB-model projection)
    """
    pred = pd.Series(pred, index=rows.index, dtype=float).copy()
    is_qb = rows["position"].astype(str).str.upper() == "QB"
    gate = is_qb & (rows.get("sit_not_qb1", 0) == 1)
    pred[gate] = backup_points
    if qb_pred is not None:
        qb1_other = ~is_qb & (rows.get("sit_qb_rank") == 1)
        qp = pd.Series(qb_pred, index=rows.index, dtype=float)
        pred[qb1_other] = np.maximum(pred[qb1_other], qp[qb1_other])
    return pred
