"""
Will a Questionable player play?
================================

A Questionable tag alone says little: a veteran resting a sore ankle plays
almost every time, a player with a fresh hamstring who missed Friday's
practice often doesn't. This model estimates the chance a player listed
Questionable on the *final* game-status report (Friday, or the day before a
Thursday/Monday game) is active on game day, from:

  injury        body part / reason on the report (grouped; rare ones = "other")
  practice      final practice participation: full / limited / did not practice
  history       weeks in a row on the report, whether he played last week,
                whether he was Questionable last week too, and how many of his
                last 4 Questionable tags he played through
  role          position, share of team snaps in his recent games (starters
                play through more), week of the season

Label: active on the weekly roster for that game (nflverse status ACT), so a
player who dressed but didn't touch the ball still counts as playing.

Mid-week practice reports (Wednesday/Thursday) are never used for a discount:
only the final game-status designation is.

    from matchup.questionable import play_probabilities
    probs = play_probabilities(season, week)     # {gsis_id: chance he plays}

    python -m matchup.questionable               # train on 2018-2024, test on 2025+, save model
"""

import os
import pickle

import numpy as np
import pandas as pd

from matchup.common import CACHE_DIR

MODEL_PATH = os.path.join(CACHE_DIR, "questionable_model.pkl")
FIRST_SEASON = 2018
INJURY_GROUPS = {
    "knee": "knee", "ankle": "ankle", "hamstring": "hamstring", "shoulder": "shoulder",
    "illness": "illness", "groin": "groin", "back": "back", "foot": "foot", "calf": "calf",
    "hip": "hip", "concussion": "concussion", "neck": "neck", "quadricep": "quad", "quad": "quad",
    "thigh": "quad", "toe": "toe", "ribs": "ribs", "rib": "ribs", "chest": "ribs", "elbow": "arm",
    "wrist": "hand", "hand": "hand", "thumb": "hand", "finger": "hand", "abdomen": "core",
    "oblique": "core", "pectoral": "core", "heel": "foot", "achilles": "achilles",
    "not injury related": "rest", "rest": "rest", "personal": "personal",
}
PRACTICE = {"Did": "dnp", "Limited": "limited", "Full": "full"}
FEATURES_NUM = ["weeks_on_report", "played_last_week", "q_last_week", "q_history_played",
                "q_history_n", "snap_share_recent", "week", "secondary_injury"]
FEATURES_CAT = ["injury", "practice", "pos_group"]


def _injury_group(text):
    text = str(text or "").lower()
    for key, group in INJURY_GROUPS.items():
        if key in text:
            return group
    return "other" if text and text != "none" else "none"


def _pos_group(pos):
    pos = str(pos or "").upper()
    if pos in ("QB", "RB", "WR", "TE"):
        return pos
    if pos in ("K", "P", "LS"):
        return "ST"
    if pos in ("T", "G", "C", "OL", "OT", "OG"):
        return "OL"
    return "DEF"


def load_tables(seasons):
    from matchup.common import cached_load
    import nflreadpy as nfl
    seasons = list(seasons)
    cur = max(seasons)
    injuries = cached_load("injuries", nfl.load_injuries, seasons, cur, max_age_hours=4)
    rosters = cached_load("rosters_weekly", nfl.load_rosters_weekly, seasons, cur)
    snaps = cached_load("snap_counts", nfl.load_snap_counts, seasons, cur)
    return injuries, rosters, snaps


def build_frame(injuries, rosters, snaps):
    """One row per player-week on the injury report (any status), with features + label."""
    inj = injuries[injuries["game_type"].fillna("REG") == "REG"].copy() if "game_type" in injuries else injuries.copy()
    inj = inj.dropna(subset=["gsis_id"]).drop_duplicates(["gsis_id", "season", "week"], keep="last")
    inj = inj.sort_values(["gsis_id", "season", "week"])
    g = inj.groupby(["gsis_id", "season"])
    prev_week = g["week"].shift(1)
    consecutive = (inj["week"] - prev_week == 1).astype(int)
    # weeks in a row on the report (this week counts as 1)
    run = consecutive.groupby([inj["gsis_id"], inj["season"], (consecutive == 0).cumsum()]).cumsum()
    inj["weeks_on_report"] = run + 1

    ros = rosters[["gsis_id", "season", "week", "status"]].drop_duplicates(["gsis_id", "season", "week"])
    active = set(map(tuple, ros[ros["status"] == "ACT"][["gsis_id", "season", "week"]].to_numpy()))
    known = set(map(tuple, ros[["gsis_id", "season", "week"]].to_numpy()))
    keys = list(zip(inj["gsis_id"], inj["season"], inj["week"]))
    inj["played"] = [1.0 if k in active else (0.0 if k in known else np.nan) for k in keys]
    last = list(zip(inj["gsis_id"], inj["season"], inj["week"] - 1))
    inj["played_last_week"] = [1.0 if k in active else 0.0 for k in last]

    q = (inj["report_status"] == "Questionable").astype(float)
    inj["is_q"] = q
    inj["q_last_week"] = ((inj.groupby(["gsis_id", "season"])["is_q"].shift(1) == 1) & (consecutive == 1)).astype(float)
    # career record when Questionable: share of his previous Q tags he played through
    qrows = inj[q == 1].sort_values(["gsis_id", "season", "week"]).copy()
    gp = qrows.groupby("gsis_id")["played"]
    qrows["q_history_n"] = gp.cumcount().clip(upper=4)
    qrows["q_history_played"] = gp.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    inj = inj.merge(qrows[["gsis_id", "season", "week", "q_history_n", "q_history_played"]],
                    on=["gsis_id", "season", "week"], how="left")

    # recent snap share (last 3 games before this week), offense or defense
    if snaps is not None and not snaps.empty:
        sn = snaps.copy()
        sn["share"] = sn[["offense_pct", "defense_pct"]].max(axis=1)
        ids = rosters[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
        sn = sn.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        sn = sn.sort_values(["gsis_id", "season", "week"])
        sn["snap_share_recent"] = sn.groupby(["gsis_id", "season"])["share"].transform(
            lambda s: s.rolling(3, min_periods=1).mean())
        sn = sn[["gsis_id", "season", "week", "snap_share_recent"]].copy()
        sn["week"] = (sn["week"] + 1).astype("int64")       # known before the next game
        sn["season"] = sn["season"].astype("int64")
        inj["week"] = inj["week"].astype("int64")
        inj["season"] = inj["season"].astype("int64")
        inj = pd.merge_asof(inj.sort_values("week"), sn.sort_values("week"),
                            on="week", by=["gsis_id", "season"], direction="backward")
    else:
        inj["snap_share_recent"] = np.nan

    inj["injury"] = inj["report_primary_injury"].map(_injury_group)
    inj["practice"] = inj["practice_status"].astype(str).str.split(" ").str[0].map(PRACTICE).fillna("none")
    inj["pos_group"] = inj["position"].map(_pos_group)
    inj["secondary_injury"] = inj["report_secondary_injury"].notna().astype(float)
    return inj


def _design(frame, columns=None):
    X = pd.get_dummies(frame[FEATURES_CAT].astype(str), prefix=FEATURES_CAT)
    X = pd.concat([frame[FEATURES_NUM].astype(float).reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def fit(frame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    train = frame[(frame["is_q"] == 1) & frame["played"].notna()]
    X = _design(train)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    model.fit(X, train["played"].astype(int))
    return {"model": model, "columns": list(X.columns), "base_rate": float(train["played"].mean()),
            "seasons": sorted(train["season"].unique().tolist())}


def predict(bundle, frame):
    if frame.empty:
        return np.array([])
    X = _design(frame, bundle["columns"])
    return bundle["model"].predict_proba(X)[:, 1]


def evaluate(frame, test_from):
    """Train before test_from, score Questionable tags from test_from on (skill positions shown too)."""
    from sklearn.metrics import brier_score_loss, log_loss
    bundle = fit(frame[frame["season"] < test_from])
    test = frame[(frame["season"] >= test_from) & (frame["is_q"] == 1) & frame["played"].notna()].copy()
    test["p_model"] = predict(bundle, test)
    test["p_flat"] = bundle["base_rate"]
    tr = frame[(frame["season"] < test_from) & (frame["is_q"] == 1) & frame["played"].notna()]
    test["p_practice"] = test["practice"].map(tr.groupby("practice")["played"].mean()).fillna(bundle["base_rate"])
    rows = []
    for name, sub in (("all positions", test), ("QB/RB/WR/TE", test[test["pos_group"].isin(["QB", "RB", "WR", "TE"])])):
        for col in ("p_flat", "p_practice", "p_model"):
            rows.append({"sample": name, "method": col, "n": len(sub), "played": sub["played"].mean(),
                         "brier": brier_score_loss(sub["played"], sub[col]),
                         "log_loss": log_loss(sub["played"], sub[col].clip(0.01, 0.99))})
    return pd.DataFrame(rows), test


def train_and_save(last_season):
    injuries, rosters, snaps = load_tables(range(FIRST_SEASON, last_season + 1))
    frame = build_frame(injuries, rosters, snaps)
    bundle = fit(frame[frame["season"] <= last_season])
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(bundle, fh)
    return bundle, frame


def all_probabilities(injuries, rosters, snaps, seasons, say=print):
    """{(gsis_id, season, week): chance of playing} for every final-report Questionable tag in
    these seasons, walk-forward: each season scored by a model trained on earlier seasons only."""
    frame = build_frame(injuries, rosters, snaps)
    out = {}
    for season in sorted(set(seasons)):
        train = frame[frame["season"] < season]
        test = frame[(frame["season"] == season) & (frame["is_q"] == 1)]
        if test.empty or train["season"].nunique() < 2:
            continue
        bundle = fit(train)
        out.update(zip(zip(test["gsis_id"], test["season"], test["week"]), predict(bundle, test)))
    say(f"    questionable model: {len(out):,} tags scored (injury, practice, history, role)")
    return out


def play_probabilities(season, week, injuries=None, rosters=None, snaps=None):
    """{gsis_id: chance of playing} for players Questionable on this week's final report."""
    if not os.path.exists(MODEL_PATH):
        train_and_save(season)
    with open(MODEL_PATH, "rb") as fh:
        bundle = pickle.load(fh)
    if injuries is None:
        injuries, rosters, snaps = load_tables(range(season - 1, season + 1))
    frame = build_frame(injuries[injuries["season"] >= season - 1], rosters[rosters["season"] >= season - 1],
                        snaps[snaps["season"] >= season - 1] if snaps is not None else None)
    now = frame[(frame["season"] == season) & (frame["week"] == week) & (frame["is_q"] == 1)]
    return dict(zip(now["gsis_id"], predict(bundle, now)))


if __name__ == "__main__":
    import env_config  # noqa: F401
    season = env_config.SEASON_ID
    injuries, rosters, snaps = load_tables(range(FIRST_SEASON, season + 1))
    frame = build_frame(injuries, rosters, snaps)
    table, test = evaluate(frame, season - 1)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    bundle = fit(frame)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(bundle, fh)
    print(f"saved {MODEL_PATH} (trained on {bundle['seasons'][0]}-{bundle['seasons'][-1]})")
