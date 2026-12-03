"""
Position-group ratings (own and opposing units)
================================================

Rates every team's units from play-by-play, adjusted for the opponents they
faced. For each stat (e.g. sack+QB-hit rate on dropbacks) the model is

    play result = league average + offense team effect + defense team effect

fit by weighted ridge regression on all plays before the week being rated.
Recent games count more (6-week half-life) and last season counts less
(it's treated as 10 extra weeks old), so early-season ratings lean on last
year and shift toward this year as games come in. Ridge shrinks small
samples toward average.

Because offense and defense are fit together, a pass rush that racked up
sacks against weak lines gets less credit, and a line that held up against
good rushes gets more. That's the "opponent-adjusted" part.

Units rated (offense / defense side):
  pass_epa      passing offense (QB+line+receivers) / pass defense overall
  pass_success  same, as success rate
  sack_hit      pass protection (OL) / pass rush           -- per dropback
  explosive_pass  20+ yard completions / big plays allowed
  rush_epa      run game / run defense                     -- designed runs
  stuff         run blocking (runs for 0 or less) / run-stopping front
  explosive_rush 10+ yard runs
  tgt_epa_WR, tgt_epa_TE, tgt_epa_RB
                EPA on targets to each position: the receiving room /
                coverage against that position

Plus offense-only tendencies (decayed averages, no opponent adjustment):
  neutral_proe  pass rate over expected in neutral game states
  plays_pg      offensive plays per game (pace)

Sign convention: every offense AND defense effect is in units of the
offense's result. A positive def_pass_epa means that defense ALLOWS more
EPA than average (good for opposing players); a positive off_sack_hit means
that line ALLOWS more pressure than average (bad for its QB).
"""

import numpy as np
import pandas as pd

from matchup.common import load_pbp

HALF_LIFE_WEEKS = 6.0
OFFSEASON_GAP_WEEKS = 10.0
RIDGE_PLAYS = {          # prior strength, in plays, per team effect
    "pass_epa": 250, "pass_success": 250, "sack_hit": 150, "explosive_pass": 250,
    "rush_epa": 200, "stuff": 150, "explosive_rush": 200,
    "tgt_epa_WR": 150, "tgt_epa_TE": 120, "tgt_epa_RB": 120,
}
METRICS = list(RIDGE_PLAYS)
UNIT_LABELS = {
    "off_pass_epa": "Pass offense", "off_sack_hit": "Pass protection (OL)",
    "off_rush_epa": "Run game", "off_stuff": "Run blocking (OL)",
    "off_tgt_epa_WR": "WR room", "off_tgt_epa_TE": "TE room", "off_tgt_epa_RB": "RB receiving",
    "def_pass_epa": "Pass defense", "def_sack_hit": "Pass rush",
    "def_rush_epa": "Run defense", "def_stuff": "Run-stopping front",
    "def_tgt_epa_WR": "Coverage vs WR", "def_tgt_epa_TE": "Coverage vs TE", "def_tgt_epa_RB": "Coverage vs RB",
}
# For ranking: True when a HIGHER raw number is BETTER for that unit
HIGHER_IS_BETTER = {
    "off_pass_epa": True, "off_sack_hit": False, "off_rush_epa": True, "off_stuff": False,
    "off_tgt_epa_WR": True, "off_tgt_epa_TE": True, "off_tgt_epa_RB": True,
    "def_pass_epa": False, "def_sack_hit": True, "def_rush_epa": False, "def_stuff": True,
    "def_tgt_epa_WR": False, "def_tgt_epa_TE": False, "def_tgt_epa_RB": False,
}


def prepare_plays(pbp, receiver_positions):
    """Turn raw play-by-play into one row per play with each metric (NaN when not applicable)."""
    plays = pbp[(pbp["two_point_attempt"].fillna(0) == 0) & pbp["posteam"].notna() & pbp["defteam"].notna()].copy()
    plays = plays[plays["play_type"].isin(["pass", "run", "qb_kneel", "qb_spike"]) | (plays["sack"] == 1)]
    plays = plays[~plays["play_type"].isin(["qb_kneel", "qb_spike"])]
    dropback = plays["qb_dropback"].fillna(0) == 1
    designed_run = (plays["rush"].fillna(0) == 1) & (plays["qb_scramble"].fillna(0) == 0) & ~dropback
    yards = plays["yards_gained"].fillna(0)

    out = plays[["season", "week", "game_id", "posteam", "defteam"]].copy()
    out["pass_epa"] = np.where(dropback, plays["epa"], np.nan)
    out["pass_success"] = np.where(dropback, plays["success"], np.nan)
    out["sack_hit"] = np.where(dropback, ((plays["sack"] == 1) | (plays["qb_hit"] == 1)).astype(float), np.nan)
    out["explosive_pass"] = np.where(dropback, ((plays["pass"] == 1) & (yards >= 20)).astype(float), np.nan)
    out["rush_epa"] = np.where(designed_run, plays["epa"], np.nan)
    out["stuff"] = np.where(designed_run, (yards <= 0).astype(float), np.nan)
    out["explosive_rush"] = np.where(designed_run, (yards >= 10).astype(float), np.nan)
    receiver_pos = plays["receiver_player_id"].map(receiver_positions)
    for pos in ("WR", "TE", "RB"):
        out[f"tgt_epa_{pos}"] = np.where(dropback & (receiver_pos == pos), plays["epa"], np.nan)

    neutral = (
        plays["wp"].between(0.2, 0.8) & plays["down"].isin([1, 2, 3])
        & (plays["half_seconds_remaining"] > 120)
    )
    out["neutral_proe"] = np.where(neutral, plays["pass_oe"], np.nan)
    return out


def _week_index(season, week):
    """A running week counter that adds an offseason gap between seasons."""
    return season * (18 + OFFSEASON_GAP_WEEKS) + week


def _fit_one(agg, metric, teams, ridge):
    """Weighted ridge: metric ~ mu + offense effect + defense effect, from (off, def) aggregates."""
    sub = agg[agg[f"w_{metric}"] > 0]
    if sub.empty:
        return None
    n_teams = len(teams)
    index = {t: i for i, t in enumerate(teams)}
    off_idx = sub["posteam"].map(index).to_numpy()
    def_idx = sub["defteam"].map(index).to_numpy() + n_teams
    w = sub[f"w_{metric}"].to_numpy()
    wy = sub[f"wy_{metric}"].to_numpy()
    mu = wy.sum() / w.sum()
    resid_wy = wy - mu * w      # fit effects on the residual from the league mean

    size = 2 * n_teams
    A = np.zeros((size, size))
    b = np.zeros(size)
    np.add.at(A, (off_idx, off_idx), w)
    np.add.at(A, (def_idx, def_idx), w)
    np.add.at(A, (off_idx, def_idx), w)
    np.add.at(A, (def_idx, off_idx), w)
    np.add.at(b, off_idx, resid_wy)
    np.add.at(b, def_idx, resid_wy)
    A[np.diag_indices(size)] += ridge
    effects = np.linalg.solve(A, b)
    return mu, effects[:n_teams], effects[n_teams:]


def build_unit_ratings(pbp, receiver_positions, target_weeks):
    """
    Ratings as of kickoff for every (season, week) in target_weeks.

    Returns one row per team per target week with off_* / def_* effects,
    league means (lg_*), and offense tendencies.
    """
    plays = prepare_plays(pbp, receiver_positions)
    plays["widx"] = _week_index(plays["season"], plays["week"])
    teams = sorted(set(plays["posteam"]).union(plays["defteam"]))
    rows = []
    target_weeks = sorted(set(map(tuple, target_weeks)))

    games_per_team_week = plays.groupby(["posteam", "season", "week"]).size().rename("plays").reset_index()
    games_per_team_week["widx"] = _week_index(games_per_team_week["season"], games_per_team_week["week"])

    for season, week in target_weeks:
        now = _week_index(season, week)
        window = plays[(plays["widx"] < now) & (plays["season"] >= season - 1)]
        if window.empty:
            continue
        weight = 0.5 ** ((now - window["widx"]) / HALF_LIFE_WEEKS)
        agg_parts = {}
        frame = window[["posteam", "defteam"]].copy()
        for metric in METRICS + ["neutral_proe"]:
            values = window[metric]
            mask = values.notna()
            frame[f"w_{metric}"] = np.where(mask, weight, 0.0)
            frame[f"wy_{metric}"] = np.where(mask, values.fillna(0) * weight, 0.0)
        agg = frame.groupby(["posteam", "defteam"], as_index=False).sum()

        record = {t: {"team": t, "season": season, "week": week} for t in teams}
        for metric in METRICS:
            fit = _fit_one(agg, metric, teams, RIDGE_PLAYS[metric])
            if fit is None:
                continue
            mu, off, de = fit
            for i, t in enumerate(teams):
                record[t][f"off_{metric}"] = off[i]
                record[t][f"def_{metric}"] = de[i]
                record[t][f"lg_{metric}"] = mu

        # offense tendencies: decayed means, shrunk toward the league
        by_off = agg.groupby("posteam")[["w_neutral_proe", "wy_neutral_proe"]].sum()
        lg_proe = by_off["wy_neutral_proe"].sum() / max(by_off["w_neutral_proe"].sum(), 1e-9)
        for t in teams:
            if t in by_off.index:
                w_t, wy_t = by_off.loc[t]
                record[t]["neutral_proe"] = (wy_t + lg_proe * 100) / (w_t + 100)
        pace = games_per_team_week[(games_per_team_week["widx"] < now) & (games_per_team_week["season"] >= season - 1)]
        if not pace.empty:
            pw = 0.5 ** ((now - pace["widx"]) / HALF_LIFE_WEEKS)
            lg_pace = pace["plays"].mean()
            for t, grp in pace.assign(pw=pw).groupby("posteam"):
                record[t]["plays_pg"] = ((grp["plays"] * grp["pw"]).sum() + lg_pace * 2) / (grp["pw"].sum() + 2)
        rows.extend(record.values())

    return pd.DataFrame(rows)


def receiver_position_map(player_stats):
    """gsis player_id -> fantasy position (most common), for labeling targets."""
    pos = player_stats[["player_id", "position"]].dropna()
    pos = pos[pos["position"].isin(["WR", "TE", "RB", "FB", "QB"])]
    pos["position"] = pos["position"].replace({"FB": "RB"})
    return pos.groupby("player_id")["position"].agg(lambda s: s.mode().iat[0]).to_dict()


def unit_rankings(ratings, season, week):
    """A readable rank table (1 = best) for every team's units as of one week."""
    snap = ratings[(ratings["season"] == season) & (ratings["week"] == week)].copy()
    if snap.empty:
        return snap
    out = snap[["team"]].copy()
    for column, label in UNIT_LABELS.items():
        if column not in snap.columns:
            continue
        out[label] = snap[column].rank(ascending=not HIGHER_IS_BETTER[column], method="min").astype(int)
    return out.sort_values("team").reset_index(drop=True)


def player_unit_features(ratings, games):
    """
    Attach own-team and opponent unit ratings to each team-game, plus the
    combined matchup expectations (offense effect + opposing defense effect).

    games: frame with team, opponent, season, week.
    Returns team/season/week keyed features (position-specific target
    columns are resolved later, in features.py).
    """
    rate_cols = [c for c in ratings.columns if c.startswith(("off_", "def_", "lg_"))] + ["neutral_proe", "plays_pg"]
    rate_cols = [c for c in rate_cols if c in ratings.columns]
    own = ratings[["team", "season", "week"] + rate_cols]
    opp = ratings[["team", "season", "week"] + rate_cols].rename(
        columns={"team": "opponent", **{c: f"opp_{c}" for c in rate_cols}}
    )
    merged = games[["team", "opponent", "season", "week"]].merge(own, on=["team", "season", "week"], how="left")
    merged = merged.merge(opp, on=["opponent", "season", "week"], how="left")

    feats = merged[["team", "season", "week"]].copy()
    # own units
    for m in METRICS:
        if f"off_{m}" in merged:
            feats[f"unit_own_off_{m}"] = merged[f"off_{m}"]
            feats[f"unit_opp_def_{m}"] = merged[f"opp_def_{m}"]
            # expected result for this matchup, relative to league average
            feats[f"unit_matchup_{m}"] = merged[f"off_{m}"] + merged[f"opp_def_{m}"]
    # the other side of the ball drives game script
    feats["unit_opp_off_pass_epa"] = merged.get("opp_off_pass_epa")
    feats["unit_opp_off_rush_epa"] = merged.get("opp_off_rush_epa")
    feats["unit_own_def_pass_epa"] = merged.get("def_pass_epa")
    feats["unit_own_neutral_proe"] = merged.get("neutral_proe")
    feats["unit_own_plays_pg"] = merged.get("plays_pg")
    feats["unit_opp_plays_pg"] = merged.get("opp_plays_pg")
    return feats
