"""
Teammate availability model
===========================

When a teammate who normally soaks up targets or carries is out, that
opportunity goes to someone. This model measures how much opportunity is
missing from the lineup each week and who the quarterback is.

Per player-game:
  tm_vacated_targets      sum of the prior-6-game target shares of regular
                          teammates who are NOT playing this week
  tm_vacated_targets_WR / _TE / _RB   the same, split by the absent player's position
  tm_vacated_carries      same idea for carry share (RBs and QBs)
  tm_vacated_air_yards    same for air-yards share
  tm_qb_rating            the starting QB's shrunk EPA per dropback over
                          his last ~16 games (career, any team)
  tm_qb_change            1 when this week's starter isn't last game's starter
  tm_qb_rating_vs_usual   starter's rating minus the rating of the team's
                          usual starter (negative = backup is in)

"Regular" means the teammate played in at least one of the team's last 3
games and has a prior-6 share of at least 5%.

Who's "not playing":
  * Training: anyone who logged no offensive snaps that week.
  * Next week: players listed Out or Doubtful on that week's NFL injury
    report, plus anyone whose latest roster status is injured reserve,
    inactive, cut or traded off the team. Before the week's injury report is
    published (Wednesday), only roster status is used.
  * Questionable players (final game-status report only) count as partly
    absent: they play with the chance from matchup/questionable.py (injury
    type, practice, history, role), so teammates get the rest of their work.
    Q_PLAY_PROB (by practice status) is the fallback when the model can't run.
  * Game day (gameday.py, after inactives are announced): ESPN's live status
    overrides the report, so a late scratch is fully out and a Questionable
    player who is active is fully in.
"""

import numpy as np
import pandas as pd

from matchup.common import cached_load

REGULAR_MIN_SHARE = 0.05
# Share of Questionable QB/RB/WR/TE who played, 2018-2024 regular season, by last practice
Q_PLAY_PROB = {"Did": 0.38, "Limited": 0.60, "Full": 0.69}
Q_PLAY_DEFAULT = 0.59
GAMEDAY_OUT = {"OUT", "INJURY_RESERVE", "SUSPENSION", "DOUBTFUL"}


def questionable_play_prob(practice_status):
    """Chance a player listed Questionable actually plays."""
    key = str(practice_status or "").split(" ")[0]
    return Q_PLAY_PROB.get(key, Q_PLAY_DEFAULT)


Q_MODEL = {}      # {(gsis_id, season, week): chance of playing}, filled by matchup.features.build_context
NEWS = {}         # {(gsis_id, season, week): chance of playing after player news}, filled by matchup.news.prepare
NEWS_NOTES = {}   # {gsis_id: {"signals", "headline", "p_before_news"}} for projection notes


def report_status(injuries, season, week):
    """{gsis_id: chance of playing} from that week's final injury report (players on it only)."""
    if injuries is None or injuries.empty:
        return {}
    inj = injuries[(injuries["season"] == season) & (injuries["week"] == week)]
    out = {}
    for row in inj.itertuples(index=False):
        status = getattr(row, "report_status", None)
        if status in ("Out", "Doubtful"):
            out[row.gsis_id] = 0.0
        elif status == "Questionable":
            key = (row.gsis_id, season, week)
            out[row.gsis_id] = NEWS.get(key, Q_MODEL.get(key, questionable_play_prob(getattr(row, "practice_status", None))))
    # news after (or before) the final report: late downgrades and "unlikely to play"
    for (pid, s, w), prob in NEWS.items():
        if s == season and w == week and pid not in out:
            out[pid] = prob
    return out
QB_PRIOR_DROPBACKS = 150      # shrink QB ratings toward league average
QB_HALF_LIFE_GAMES = 16

FEATURES = [
    "tm_vacated_targets", "tm_vacated_targets_WR", "tm_vacated_targets_TE",
    "tm_vacated_targets_RB", "tm_vacated_carries", "tm_vacated_air_yards",
    "tm_qb_rating", "tm_qb_change", "tm_qb_rating_vs_usual",
]


def load_injuries(seasons, current_season=None):
    import nflreadpy as nfl
    return cached_load("injuries", nfl.load_injuries, seasons, current_season, max_age_hours=4)


def _player_share_history(raw_usage, positions):
    """Prior-6 shares per player-game, with team, for regular-teammate lookups."""
    use = raw_usage[["player_id", "season", "week", "team", "snap_share",
                     "target_share", "carry_share", "air_yards_share"]].copy()
    use = use.dropna(subset=["team"])
    use["position"] = use["player_id"].map(positions)
    use = use[use["position"].isin(["QB", "RB", "WR", "TE"])]
    return use.sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def _team_game_order(schedule_games):
    order = schedule_games[["team", "season", "week"]].drop_duplicates().sort_values(["team", "season", "week"])
    order["team_game_no"] = order.groupby("team").cumcount()
    return order


def build_team_absences(raw_usage, positions, schedule_games, availability=None, pregame=None):
    """
    Vacated opportunity per team-week.

    availability (optional): frame of player_id, season, week, team, playing
    (0 to 1, the chance he plays) for weeks not yet played. For played weeks,
    playing = logged snaps.
    pregame (optional): (injuries, rosters, seasons). For played weeks in those
    seasons, ignore who actually played and use only what was known before
    kickoff (injury report + IR/cut roster status), like a live projection.
    """
    use = _player_share_history(raw_usage, positions)
    order = _team_game_order(schedule_games)
    use = use.merge(order, on=["team", "season", "week"], how="left").dropna(subset=["team_game_no"])

    # prior-6 shares for each player (any team), as of each game they played
    grouped = use.groupby("player_id", sort=False)
    for col in ("target_share", "carry_share", "air_yards_share"):
        use[f"{col}_p6"] = grouped[col].transform(lambda s: s.rolling(6, min_periods=1).mean())

    rows = []
    weeks = order[["team", "season", "week", "team_game_no"]]
    played = use[use["snap_share"].fillna(0) > 0]
    # For each team-week, regulars = players on that team in any of the last 3 team games
    last_seen = played[["player_id", "team", "team_game_no", "season", "week",
                        "target_share_p6", "carry_share_p6", "air_yards_share_p6", "position"]]
    for lag in (1, 2, 3):
        shifted = last_seen.copy()
        shifted["team_game_no"] = shifted["team_game_no"] + lag
        shifted = shifted.drop(columns=["season", "week"])
        shifted["lag"] = lag
        rows.append(shifted)
    candidates = pd.concat(rows, ignore_index=True)
    # keep the most recent appearance per player for each target team game
    candidates = candidates.sort_values("lag").drop_duplicates(["player_id", "team", "team_game_no"])
    candidates = candidates.merge(weeks, on=["team", "team_game_no"], how="inner")
    candidates = candidates[
        (candidates[["target_share_p6", "carry_share_p6"]].max(axis=1) >= REGULAR_MIN_SHARE)
    ]

    # who actually played (history) or is expected to play (future)
    actual = played[["player_id", "team", "season", "week"]].assign(playing=1)
    status = actual
    if availability is not None and not availability.empty:
        status = pd.concat([actual, availability[["player_id", "team", "season", "week", "playing"]]])
        status = status.drop_duplicates(["player_id", "team", "season", "week"], keep="first")
    candidates = candidates.merge(status, on=["player_id", "team", "season", "week"], how="left")
    played_weeks = set(map(tuple, played[["team", "season", "week"]].drop_duplicates().to_numpy()))
    is_future = ~pd.Series(
        [tuple(x) in played_weeks for x in candidates[["team", "season", "week"]].to_numpy()],
        index=candidates.index,
    )
    # future week with no availability info -> assume the regular plays
    candidates["playing"] = np.where(
        candidates["playing"].notna(), candidates["playing"], np.where(is_future, 1, 0)
    )
    if pregame is not None:
        candidates = _pregame_status(candidates, *pregame)
    # partly absent players (Questionable) vacate their share times the chance they sit
    absent = candidates[candidates["playing"] < 1].copy()
    miss = 1.0 - absent["playing"].astype(float)
    for col in ("target_share_p6", "carry_share_p6", "air_yards_share_p6"):
        absent[col] = absent[col] * miss

    def vacated(frame, col, name):
        return frame.groupby(["team", "season", "week"])[col].sum().rename(name)

    parts = [
        vacated(absent, "target_share_p6", "tm_vacated_targets"),
        vacated(absent, "carry_share_p6", "tm_vacated_carries"),
        vacated(absent, "air_yards_share_p6", "tm_vacated_air_yards"),
    ]
    for pos in ("WR", "TE", "RB"):
        parts.append(vacated(absent[absent["position"] == pos], "target_share_p6", f"tm_vacated_targets_{pos}"))
    team_abs = pd.concat(parts, axis=1).reset_index()
    team_abs = weeks[["team", "season", "week"]].merge(team_abs, on=["team", "season", "week"], how="left")
    team_abs = team_abs.fillna({c: 0.0 for c in team_abs.columns if c.startswith("tm_")})
    # absent players per team-week, for removing a player's own share later
    return team_abs, absent[["player_id", "team", "season", "week", "target_share_p6", "carry_share_p6",
                             "air_yards_share_p6", "position"]]


def qb_ratings(pbp):
    """Starting QB per team-game and each QB's shrunk EPA/dropback entering the game."""
    drop = pbp[(pbp["qb_dropback"] == 1) & pbp["passer_player_id"].notna() & (pbp["two_point_attempt"].fillna(0) == 0)]
    per_game = drop.groupby(["passer_player_id", "posteam", "season", "week"]).agg(
        dropbacks=("epa", "size"), epa_sum=("epa", "sum")
    ).reset_index().rename(columns={"passer_player_id": "qb_id", "posteam": "team"})
    lg = per_game["epa_sum"].sum() / per_game["dropbacks"].sum()

    per_game = per_game.sort_values(["qb_id", "season", "week"])
    decay = 0.5 ** (1 / QB_HALF_LIFE_GAMES)

    def entering(group):
        num = den = 0.0
        out = []
        for d, e in zip(group["dropbacks"], group["epa_sum"]):
            out.append((num + lg * QB_PRIOR_DROPBACKS) / (den + QB_PRIOR_DROPBACKS))
            num = num * decay + e
            den = den * decay + d
        after = (num + lg * QB_PRIOR_DROPBACKS) / (den + QB_PRIOR_DROPBACKS)
        return pd.Series(out, index=group.index), after

    entering_vals = []
    latest = {}
    for qb, group in per_game.groupby("qb_id", sort=False):
        vals, after = entering(group)
        entering_vals.append(vals)
        latest[qb] = after
    per_game["qb_rating"] = pd.concat(entering_vals)
    starters = per_game.sort_values("dropbacks", ascending=False).drop_duplicates(["team", "season", "week"])
    starters = starters.sort_values(["team", "season", "week"])
    return starters[["team", "season", "week", "qb_id", "qb_rating"]], latest, lg


def qb_features(starters, latest_rating, league_avg, future_starters=None):
    """
    Starter rating, change flag and rating vs the team's usual starter.

    future_starters: optional frame team, season, week, qb_id for weeks not
    yet played (the projected starter).
    """
    games = starters.copy()
    if future_starters is not None and not future_starters.empty:
        fut = future_starters.copy()
        fut["qb_rating"] = fut["qb_id"].map(latest_rating).fillna(league_avg)
        games = pd.concat([games, fut[["team", "season", "week", "qb_id", "qb_rating"]]], ignore_index=True)
        games = games.drop_duplicates(["team", "season", "week"], keep="first")
    games = games.sort_values(["team", "season", "week"]).reset_index(drop=True)
    prev_qb = games.groupby("team")["qb_id"].shift(1)
    games["tm_qb_change"] = (prev_qb.notna() & (prev_qb != games["qb_id"])).astype(int)
    usual = games.groupby("team")["qb_rating"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).median())
    games["tm_qb_rating"] = games["qb_rating"]
    games["tm_qb_rating_vs_usual"] = (games["qb_rating"] - usual).fillna(0.0)
    return games[["team", "season", "week", "qb_id", "tm_qb_rating", "tm_qb_change", "tm_qb_rating_vs_usual"]]


def _pregame_status(candidates, injuries, rosters, seasons):
    """Replace hindsight (who logged snaps) with what was known before kickoff, for these seasons."""
    seasons = set(seasons)
    mask = candidates["season"].isin(seasons)
    if not mask.any():
        return candidates
    sub = candidates[mask]
    ros = rosters[rosters["season"].isin(seasons)][["gsis_id", "season", "week", "status"]]
    # IR / cut / retired etc. are announced before game day; INA (game-day inactive) is not
    long_out = set(map(tuple, ros[ros["status"].isin(["RES", "CUT", "RET", "EXE", "SUS"])]
                       [["gsis_id", "season", "week"]].to_numpy()))
    probs = {}
    for season, week in sub[["season", "week"]].drop_duplicates().itertuples(index=False):
        for pid, prob in report_status(injuries, season, week).items():
            probs[(pid, season, week)] = prob
    keys = list(zip(sub["player_id"], sub["season"], sub["week"]))
    playing = np.array([0.0 if k in long_out else probs.get(k, 1.0) for k in keys])
    candidates = candidates.copy()
    candidates.loc[mask, "playing"] = playing
    return candidates


def project_availability(rosters, injuries, season, week, regular_ids, gameday=None):
    """
    Expected availability for an unplayed week: Out/Doubtful on the injury
    report, or IR/inactive/cut/traded on the latest roster -> not playing;
    Questionable -> the chance he plays. gameday: {gsis_id: ESPN status} from
    game-day statuses, which override the report.
    """
    rows = []
    probs = report_status(injuries, season, week)
    out_ids = {pid for pid, prob in probs.items() if prob == 0.0}
    ros = rosters[rosters["season"] == season]
    if not ros.empty:
        latest_week = ros["week"].max()
        latest = ros[ros["week"] == latest_week].drop_duplicates("gsis_id")
        team_of = dict(zip(latest["gsis_id"], latest["team"]))
        bad_status = set(latest[latest["status"].isin(["RES", "INA", "CUT", "TRD", "RET", "EXE", "SUS"])]["gsis_id"])
    else:
        team_of, bad_status = {}, set()
    gameday = gameday or {}
    for player_id, team in regular_ids:
        playing = probs.get(player_id, 1.0)
        live = gameday.get(player_id)
        if live is not None:
            playing = 0.0 if live in GAMEDAY_OUT else 1.0
        if player_id in bad_status:
            playing = 0
        if team_of.get(player_id, team) != team:
            playing = 0
        rows.append({"player_id": player_id, "team": team, "season": season, "week": week, "playing": playing})
    return pd.DataFrame(rows), bool(probs)


def teammate_features(targets, team_abs, absent, qb_frame):
    """
    Attach vacated opportunity (excluding the player's own share, in case the
    player himself is the absent one) and QB features to player-games.
    targets: player_id, team, season, week.
    """
    out = targets[["player_id", "team", "season", "week"]].merge(team_abs, on=["team", "season", "week"], how="left")
    own = absent.rename(columns={"target_share_p6": "_own_t", "carry_share_p6": "_own_c",
                                 "air_yards_share_p6": "_own_a", "position": "_own_pos"})
    out = out.merge(own, on=["player_id", "team", "season", "week"], how="left")
    for col, own_col in (("tm_vacated_targets", "_own_t"), ("tm_vacated_carries", "_own_c"),
                         ("tm_vacated_air_yards", "_own_a")):
        out[col] = out[col] - out[own_col].fillna(0)
    for pos in ("WR", "TE", "RB"):
        out[f"tm_vacated_targets_{pos}"] = out[f"tm_vacated_targets_{pos}"] - np.where(
            out["_own_pos"] == pos, out["_own_t"].fillna(0), 0
        )
    out = out.drop(columns=["_own_t", "_own_c", "_own_a", "_own_pos"])
    out = out.merge(qb_frame.drop(columns=["qb_id"]), on=["team", "season", "week"], how="left")
    return out
