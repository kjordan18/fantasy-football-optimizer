"""
Playoff stakes: who is eliminated, who has clinched, who has nothing left to play for
=====================================================================================

For every team before every week, plays out the rest of the regular season many
times and applies the NFL's division and wild-card tiebreakers to each finish.
Only results from earlier weeks are used, so it is safe for backtests and works
the same way for next week's projection.

Two sets of simulations:
  coin flips      every remaining game is 50/50. A team that never makes the
                  playoffs in these is treated as eliminated, one that always
                  does has clinched, one that always gets the same seed is locked.
  team strength   each game's odds come from both teams' point difference so
                  far. These give realistic playoff odds.

Columns (one row per team per week, keyed by team/season/week):
  stk_playoff_odds   chance of making the playoffs (team strength)
  stk_eliminated     1 = out of the race
  stk_clinched       1 = has a playoff spot
  stk_locked         1 = clinched and its seed can't change, so the game is meaningless
  stk_seed_swing     expected seeds gained by winning this game instead of losing it

What the study found (stakes_benchmark.py, regular starters, 2018-2025):
  eliminated   no measurable effect on playing time or points once a team is
               compared with itself before elimination, so nothing is adjusted
  locked       in the last week of the season only 44% of regulars played, and
               those who did scored 61% of their projection. It repeated in all
               eight seasons, so apply_locked_rule() cuts those projections.
  clinched     otherwise about normal. With little seeding left to gain, some
               teams rest people in the last week: flagged in the notes only.
As model features the stk_* columns didn't lower the error (18 locked teams are
too few to learn from), so they aren't given to the boosted trees.

Before FIRST_WEEK nobody is eliminated or clinched, so those weeks are filled
with neutral values without simulating.

Tiebreakers used: head-to-head, division record (within a division), common games,
conference record, strength of victory, then a coin toss. The rarely needed later
steps are left out, so a race that hangs on them counts as still open.
"""

import os

import numpy as np
import pandas as pd

from matchup.common import CACHE_DIR, ensure_dirs

DIVISIONS = {
    "AFC": [["BUF", "MIA", "NE", "NYJ"], ["BAL", "CIN", "CLE", "PIT"],
            ["HOU", "IND", "JAX", "TEN"], ["DEN", "KC", "LAC", "LV"]],
    "NFC": [["DAL", "NYG", "PHI", "WAS"], ["CHI", "DET", "GB", "MIN"],
            ["ATL", "CAR", "NO", "TB"], ["ARI", "LA", "SEA", "SF"]],
}
TEAMS = [t for conf in DIVISIONS.values() for div in conf for t in div]     # 4 teams x 8 divisions, in order
INDEX = {t: i for i, t in enumerate(TEAMS)}
RELOCATED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
FEATURES = ["stk_playoff_odds", "stk_eliminated", "stk_clinched", "stk_locked", "stk_seed_swing"]
FIRST_WEEK = 10
SIMS = 4000
HOME_EDGE = 1.5          # points
MARGIN_SD = 13.0         # spread of real margins around the expected one
RATING_PRIOR_GAMES = 6   # shrink point difference toward zero by this many average games
LOCKED_PLAY = 0.44       # share of regulars on locked teams who played in the last week
LOCKED_WORKLOAD = 0.61   # points vs projection for the ones who did
LOW_SWING = 0.7          # clinched with fewer expected seeds than this at stake: starters may rest
REGULAR_SNAPS = {"QB": 0.8, "RB": 0.4, "WR": 0.6, "TE": 0.6}     # recent snap share that makes a regular
OUT_SEED = 8             # value given to missing the playoffs when averaging seeds


def wildcards(season):
    return 3 if season >= 2020 else 2


def _best(cand, alive, pct, tables, same_division):
    """Pick one club per simulation from `cand` (S x 4 team indexes, `alive` = still available).

    Follows the NFL order, and starts again at head-to-head whenever a step
    knocks a club out of the tie. Returns the winner's column in `cand`.
    """
    rows = np.arange(len(cand))[:, None]
    p = np.where(alive, pct[rows, cand], -1.0)
    left = np.abs(p - p.max(axis=1, keepdims=True)) < 1e-9
    a, b = cand[:, :, None], cand[:, None, :]
    w = tables["h2h_w"][rows[:, :, None], a, b]
    n = tables["h2h_n"][a, b]
    shared = tables["common"][rows[:, :, None], a, b]
    others = ~np.eye(4, dtype=bool)

    def keep_max(left, value):
        value = np.where(left, value, -np.inf)
        return left & (value >= value.max(axis=1, keepdims=True) - 1e-6)

    def head_to_head(left):
        tied = left[:, :, None] & left[:, None, :] & others
        played = tied & (n > 0)
        if same_division:
            games = np.where(tied, n, 0).sum(axis=2)
            return keep_max(left, np.where(games > 0, np.where(tied, w, 0).sum(axis=2) / np.maximum(games, 1), 0.5))
        # wild card: with three or more clubs only a clean sweep counts; with two it is their record
        size = tied.sum(axis=2)
        swept = (size > 0) & (~tied | (played & (w == n))).all(axis=2)
        lost = (size > 0) & (~tied | (played & (w == 0))).all(axis=2)
        return keep_max(left, np.where(swept, 1.0, np.where(lost, 0.0, 0.5)))

    def common_games(left):
        tied = left[:, :, None] & left[:, None, :] & others
        return keep_max(left, np.where(tied, shared, 0).sum(axis=2) / np.maximum(tied.sum(axis=2), 1))

    def by(table):
        return lambda left: keep_max(left, tables[table][rows, cand])

    steps = ([by("div_pct"), common_games, by("conf_pct"), by("sov")] if same_division
             else [by("conf_pct"), common_games, by("sov")])
    for depth in range(1, len(steps) + 1):
        for _ in range(3):                       # at most three clubs can be knocked out
            left = head_to_head(left)
            for step in steps[:depth]:
                left = step(left)
    return np.argmax(np.where(left, tables["toss"][rows, cand], -1.0), axis=1)


def seeds_from_results(home, away, result, season, rng):
    """Playoff seed of all 32 teams (0 = missed) for each simulated season.

    home, away: team index per game. result: S x G, 1 = home win, 0.5 = tie, 0 = away win.
    """
    S, G = result.shape
    T = len(TEAMS)
    division = np.arange(T) // 4
    conference = np.arange(T) // 16
    onehot_h = np.zeros((G, T), dtype=np.float32); onehot_h[np.arange(G), home] = 1
    onehot_a = np.zeros((G, T), dtype=np.float32); onehot_a[np.arange(G), away] = 1
    res = result.astype(np.float32)

    def record(mask):
        wins = (res * mask) @ onehot_h + ((1 - res) * mask) @ onehot_a
        games = mask @ (onehot_h + onehot_a)
        return wins / np.maximum(games, 1)

    pct = record(np.ones(G, dtype=np.float32)).astype(float)
    pct = np.round(pct, 6)
    div_pct = record((division[home] == division[away]).astype(np.float32))
    conf_pct = record((conference[home] == conference[away]).astype(np.float32))

    flat = np.zeros((G, T * T), dtype=np.float32); flat[np.arange(G), home * T + away] = 1
    flat_r = np.zeros((G, T * T), dtype=np.float32); flat_r[np.arange(G), away * T + home] = 1
    h2h_w = (res @ flat + (1 - res) @ flat_r).reshape(S, T, T)
    h2h_n = (flat + flat_r).sum(axis=0).reshape(T, T)
    total_w = h2h_w.sum(axis=2)
    sov = np.einsum("sij,sj->si", h2h_w, pct.astype(np.float32)) / np.maximum(total_w, 1)
    toss = rng.random((S, T))
    # record of i against opponents that i and j have both played
    both = (h2h_n > 0)[:, None, :] & (h2h_n > 0)[None, :, :]
    common = np.empty((S, T, T), dtype=np.float32)
    for i in range(T):
        n_common = both[i] @ h2h_n[i]
        common[:, i] = (h2h_w[:, i] @ both[i].T.astype(np.float32)) / np.maximum(n_common, 1)

    tables = {"h2h_w": h2h_w, "h2h_n": h2h_n, "common": common, "div_pct": div_pct,
              "conf_pct": conf_pct, "sov": sov, "toss": toss}
    s_ix = np.arange(S)

    # order inside each division
    order = np.empty((S, 8, 4), dtype=int)
    for d in range(8):
        cand = np.tile(np.arange(d * 4, d * 4 + 4), (S, 1))
        alive = np.ones((S, 4), dtype=bool)
        for place in range(4):
            pick = _best(cand, alive, pct, tables, same_division=True)
            order[:, d, place] = cand[s_ix, pick]
            alive[s_ix, pick] = False

    seeds = np.zeros((S, T), dtype=np.int8)
    for c in range(2):
        divs = order[:, c * 4:c * 4 + 4]
        # division winners take seeds 1-4, then wild cards go to the best club left in each division
        cand, alive = divs[:, :, 0], np.ones((S, 4), dtype=bool)
        for seed in range(1, 5):
            pick = _best(cand, alive, pct, tables, same_division=False)
            seeds[s_ix, cand[s_ix, pick]] = seed
            alive[s_ix, pick] = False
        ptr = np.ones((S, 4), dtype=int)
        for seed in range(5, 5 + wildcards(season)):
            cand = divs[s_ix[:, None], np.arange(4)[None, :], np.minimum(ptr, 3)]
            pick = _best(cand, ptr < 4, pct, tables, same_division=False)
            seeds[s_ix, cand[s_ix, pick]] = seed
            ptr[s_ix, pick] += 1
    return seeds


def _season_games(schedules, season):
    g = schedules[schedules["season"] == season]
    if "game_type" in g:
        g = g[g["game_type"] == "REG"]
    g = g.sort_values(["week", "game_id"]).reset_index(drop=True)
    home = g["home_team"].replace(RELOCATED).map(INDEX).to_numpy()
    away = g["away_team"].replace(RELOCATED).map(INDEX).to_numpy()
    margin = pd.to_numeric(g["home_score"], errors="coerce") - pd.to_numeric(g["away_score"], errors="coerce")
    return home, away, margin.to_numpy(dtype=float), g["week"].astype(int).to_numpy()


def week_stakes(schedules, season, week, sims=SIMS, seed=7):
    """One row per team for a week, from results of earlier weeks only."""
    from scipy.stats import norm

    home, away, margin, weeks = _season_games(schedules, season)
    past = weeks < week
    known = past & ~np.isnan(margin)
    rng = np.random.default_rng([seed, season, week])

    diff = np.zeros(len(TEAMS)); games = np.zeros(len(TEAMS))
    np.add.at(diff, home[known], margin[known]); np.add.at(diff, away[known], -margin[known])
    np.add.at(games, home[known], 1); np.add.at(games, away[known], 1)
    rating = diff / (games + RATING_PRIOR_GAMES)
    p_home = norm.cdf((rating[home] - rating[away] + HOME_EDGE) / MARGIN_SD)

    fixed = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))

    def simulate(prob):
        result = (rng.random((sims, len(home))) < prob).astype(float)
        result[:, known] = fixed[known]
        return result, seeds_from_results(home, away, result, season, rng)

    _, coin = simulate(np.full(len(home), 0.5))
    result, real = simulate(p_home)
    seed_value = np.where(real == 0, OUT_SEED, real).astype(float)
    in_both = np.vstack([coin, real])

    this_week = np.flatnonzero(weeks == week)
    game_of = {}
    for g in this_week:
        game_of[home[g]] = (g, 1.0)
        game_of[away[g]] = (g, 0.0)

    rows = []
    for t, team in enumerate(TEAMS):
        s = in_both[:, t]
        swing = 0.0
        if t in game_of:
            g, win_value = game_of[t]
            won = result[:, g] == win_value
            if 20 < won.sum() < len(won) - 20:
                swing = seed_value[~won, t].mean() - seed_value[won, t].mean()
        clinched = bool((s > 0).all())
        rows.append({
            "team": team, "season": season, "week": week,
            "stk_playoff_odds": float((real[:, t] > 0).mean()),
            "stk_eliminated": int((s == 0).all()),
            "stk_clinched": int(clinched),
            "stk_locked": int(clinched and s.min() == s.max()),
            "stk_seed_swing": float(swing),
        })
    return pd.DataFrame(rows)


def build_stakes(schedules, season_weeks, current_season=None, sims=SIMS):
    """Stakes for every (season, week) from FIRST_WEEK on. Finished seasons are cached on disk."""
    ensure_dirs()
    wanted = sorted({(int(s), int(w)) for s, w in season_weeks if int(w) >= FIRST_WEEK})
    parts = []
    for season in sorted({s for s, _ in wanted}):
        sched = schedules[schedules["season"] == season]
        finished = pd.to_numeric(sched["home_score"], errors="coerce").notna().all()
        path = os.path.join(CACHE_DIR, f"stakes_{season}_{sims}.parquet")
        if finished and os.path.exists(path):
            parts.append(pd.read_parquet(path))
            continue
        weeks = range(FIRST_WEEK, int(sched["week"].max()) + 1) if finished else [w for s, w in wanted if s == season]
        table = pd.concat([week_stakes(schedules, season, w, sims) for w in weeks], ignore_index=True)
        if finished:
            table.to_parquet(path, index=False)
        parts.append(table)
    if not parts:
        return pd.DataFrame(columns=["team", "season", "week"] + FEATURES)
    return pd.concat(parts, ignore_index=True)


def attach_stakes(frame, schedules):
    """Add the stk_* columns to rows with team, season, week."""
    keys = frame[["season", "week"]].drop_duplicates().itertuples(index=False, name=None)
    table = build_stakes(schedules, keys)
    out = frame.drop(columns=[c for c in FEATURES if c in frame.columns])
    out = out.merge(table, on=["team", "season", "week"], how="left")
    early = {"stk_playoff_odds": 0.5, "stk_eliminated": 0, "stk_clinched": 0, "stk_locked": 0, "stk_seed_swing": 0.0}
    return out.fillna(early)


def apply_locked_rule(output, schedules, season, week, chance=None, gameday=False, skip=None):
    """Cut projections for regulars whose team has nothing to play for in the season's last week.

    output: projection rows with player_id, team, position, pred_*, use_snap_share_avg3.
    chance: {player_id: probability of playing} already applied to pred_median (questionable tags,
            news). The lower of the two chances is used, so a player isn't discounted twice.
    gameday: inactives are already known, so only the lighter workload is applied.
    skip: rows already ruled out.
    """
    out = output.copy()
    if int(week) < FIRST_WEEK or out.empty or "team" not in out:
        return out
    chance = chance or {}
    table = build_stakes(schedules, [(season, week)])
    table = table[(table["season"] == season) & (table["week"] == week)].set_index("team")
    final_week = int(schedules.loc[schedules["season"] == season, "week"].max())
    out["team_playoff_odds"] = out["team"].map(table["stk_playoff_odds"])
    if int(week) != final_week:          # never seen a locked team earlier than this since 2021
        return out
    if "projection_note" not in out:
        out["projection_note"] = ""
    skip = pd.Series(False, index=out.index) if skip is None else skip
    totals = {"pred_median", "pred_floor", "pred_ceiling", "pred_if_plays"}
    channels = [c for c in out.columns if c.startswith("pred_") and c not in totals]
    for idx in out.index[out["team"].isin(table.index) & ~skip & out["pred_median"].notna()]:
        row = out.loc[idx]
        limit = REGULAR_SNAPS.get(str(row["position"]).upper())
        snaps = pd.to_numeric(row.get("use_snap_share_avg3"), errors="coerce")
        if limit is None or pd.isna(snaps) or snaps < limit:
            continue
        stakes = table.loc[row["team"]]
        old_note = row["projection_note"] if isinstance(row["projection_note"], str) else ""
        if stakes["stk_locked"] == 1:
            before = 1.0 if gameday else float(chance.get(row["player_id"], 1.0))
            after = 1.0 if gameday else min(before, LOCKED_PLAY)
            factor = LOCKED_WORKLOAD * after / before
            for col in ("pred_median", "pred_floor", "pred_ceiling"):
                if col in out and pd.notna(row.get(col)):
                    scale = LOCKED_WORKLOAD if col == "pred_ceiling" else factor
                    out.loc[idx, col] = round(float(row[col]) * scale, 2)
            for col in channels:             # keep the scoring channels in step (the weather step reads them)
                if pd.notna(row.get(col)):
                    out.loc[idx, col] = round(float(row[col]) * factor, 3)
            if not gameday and "pred_floor" in out:
                out.loc[idx, "pred_floor"] = 0.0
            if "pred_if_plays" in out and pd.notna(row.get("pred_if_plays")):
                out.loc[idx, "pred_if_plays"] = round(float(row["pred_if_plays"]) * LOCKED_WORKLOAD, 2)
            note = "may rest: team's playoff seed is locked"
            # a questionable note quotes the points before this cut, so replace it
            old_note = f"questionable: {before:.0%} chance to play before this" if before < 1 else old_note
        elif stakes["stk_clinched"] == 1 and stakes["stk_seed_swing"] < LOW_SWING:
            note = "may rest: team has clinched with little seeding left to play for (not adjusted)"
        else:
            continue
        out.loc[idx, "projection_note"] = "; ".join(t for t in (note, old_note) if t)
    return out
