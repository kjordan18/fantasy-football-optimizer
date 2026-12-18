"""
How much accuracy do late availability changes cost us?
=======================================================

    python availability_benchmark.py              # last season + this season

espn_benchmark.py scores past weeks knowing who actually played, so a
teammate's late scratch is "known" there even though a live Friday-night
projection can't know it. This script re-scores the same weeks three ways,
changing only what the projection is allowed to know about availability
(the models are the same walk-forward models: each season trained on earlier
seasons only):

  game_day   who actually played (what a run after inactives approximates)
  friday     Friday injury report only; Questionable counted as playing
             (how live projections worked before Dec 2026)
  friday_p   Friday injury report; Questionable = chance of playing, for the
             player himself and his teammates' share of his work (current)

Sample: fantasy-relevant player-weeks from espn_benchmark_player_weeks.csv
(the player played), plus Questionable players who then sat (scored 0). A
scratched player has no feature row, so his "if he plays" projection is his
projection from his previous game.

Output: benchmark/output/availability_benchmark.csv (+ _player_weeks.csv)
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

import env_config  # noqa: E402,F401
import espn_benchmark as eb  # noqa: E402
from matchup import teammates  # noqa: E402

OUT = os.path.join(PROJECT_DIR, "benchmark", "output")


TRAIN_PREGAME = "--train-pregame" in sys.argv   # also train on pre-game availability, not hindsight


def predictions(base, ctx, season, mode):
    """Walk-forward matchup predictions for one season with the given availability knowledge."""
    saved = dict(teammates.Q_PLAY_PROB), teammates.Q_PLAY_DEFAULT, dict(teammates.Q_MODEL)
    try:
        test = [] if mode == "game_day" else [season]
        train = list(range(eb.FIRST_SEASON, season)) if TRAIN_PREGAME else []
        ctx["pregame_seasons"] = (train + test) or None
        if mode == "friday":                       # Questionable = playing
            teammates.Q_PLAY_PROB.update({k: 1.0 for k in teammates.Q_PLAY_PROB})
            teammates.Q_PLAY_DEFAULT = 1.0
            teammates.Q_MODEL.clear()
        sub = base[base["season"] <= season]
        preds = eb.matchup_model_predictions(sub, ctx, [season])
    finally:
        teammates.Q_PLAY_PROB.clear()
        teammates.Q_PLAY_PROB.update(saved[0])
        teammates.Q_PLAY_DEFAULT = saved[1]
        teammates.Q_MODEL.clear()
        teammates.Q_MODEL.update(saved[2])
        ctx["pregame_seasons"] = None
    return preds[["player_id", "season", "week", "matchup_proj"]].rename(columns={"matchup_proj": mode})


def main():
    from matchup.evaluate import build_base_features
    from matchup.features import build_context

    current = env_config.SEASON_ID
    seasons = [current - 1, current]
    bench = pd.read_csv(os.path.join(OUT, "espn_benchmark_player_weeks.csv"))
    bench = bench[bench["position"].isin(["QB", "RB", "WR", "TE"]) & bench["espn_proj"].notna()]
    base = build_base_features(range(eb.FIRST_SEASON, current + 1))
    base = base[base["position"].isin(eb.POSITIONS)]
    ctx = build_context(range(eb.FIRST_SEASON, current + 1), current_season=current)

    parts = []
    for season in seasons:
        frames = [predictions(base, ctx, season, m) for m in ("game_day", "friday", "friday_p")]
        merged = frames[0]
        for f in frames[1:]:
            merged = merged.merge(f, on=["player_id", "season", "week"], how="outer")
        parts.append(merged)
    preds = pd.concat(parts, ignore_index=True)

    # injury report: own Questionable status + practice, and who sat
    inj = ctx["injuries"]
    inj = inj[inj["season"].isin(seasons) & inj["position"].isin(["QB", "RB", "WR", "TE"])]
    q = inj[inj["report_status"] == "Questionable"][["gsis_id", "season", "week", "full_name", "position",
                                                      "team", "practice_status"]].drop_duplicates(
        ["gsis_id", "season", "week"])
    q["p_play"] = [teammates.Q_MODEL.get((g, s, w), teammates.questionable_play_prob(ps))
                   for g, s, w, ps in zip(q["gsis_id"], q["season"], q["week"], q["practice_status"])]

    played = bench.merge(preds, on=["player_id", "season", "week"], how="inner")
    played = played.merge(q[["gsis_id", "season", "week", "p_play"]].rename(columns={"gsis_id": "player_id"}),
                          on=["player_id", "season", "week"], how="left")
    played["questionable"] = played["p_play"].notna()
    played.loc[played["questionable"], "friday_p"] *= played.loc[played["questionable"], "p_play"]

    # Questionable players who sat: actual 0, projection = their previous game's projection
    stats = ctx["player_stats"]
    played_keys = set(zip(stats["player_id"], stats["season"], stats["week"]))
    finished = set(zip(bench["season"], bench["week"]))
    sat = q[[(s, w) in finished and (p, s, w) not in played_keys
             for p, s, w in zip(q["gsis_id"], q["season"], q["week"])]].rename(columns={"gsis_id": "player_id"})
    hist = played.sort_values(["season", "week"])
    rows = []
    for r in sat.itertuples(index=False):
        prev = hist[(hist["player_id"] == r.player_id) & (hist["season"] == r.season) & (hist["week"] < r.week)]
        if prev.empty:
            continue
        last = prev.iloc[-1]
        rows.append({"player_id": r.player_id, "player_name": r.full_name, "position": r.position,
                     "team": r.team, "season": r.season, "week": r.week, "actual": 0.0, "questionable": True, "sat": True,
                     "p_play": r.p_play, "game_day": 0.0, "friday": last["friday"],
                     "friday_p": last["friday"] * r.p_play, "espn_proj": np.nan})
    sat_rows = pd.DataFrame(rows)
    played["sat"] = False
    frame = pd.concat([played, sat_rows], ignore_index=True)
    frame = frame[(frame[["friday", "espn_proj"]].max(axis=1) >= eb.RELEVANT_POINTS) | frame["sat"]]

    def summarize(x):
        out = {"player_weeks": len(x)}
        for col in ("game_day", "friday", "friday_p"):
            err = x[col] - x["actual"]
            out[f"{col}_mae"] = err.abs().mean()
            out[f"{col}_bias"] = err.mean()
        return pd.Series(out)

    frame["group"] = np.select([frame["sat"], frame["questionable"]],
                               ["Questionable, sat", "Questionable, played"], "Not questionable")
    table = pd.concat([frame.groupby("group").apply(summarize),
                       summarize(frame).to_frame("All").T]).round(3)
    affected = frame.groupby(["season", "week", "team"])["sat"].transform("any") & ~frame["sat"] \
        if "team" in frame else pd.Series(False, index=frame.index)
    if affected.any():
        table.loc["Teammates of a late scratch"] = summarize(frame[affected]).round(3)
    table.to_csv(os.path.join(OUT, "availability_benchmark" + ("_train_pregame" if TRAIN_PREGAME else "") + ".csv"))
    frame.to_csv(os.path.join(OUT, "availability_benchmark" + ("_train_pregame" if TRAIN_PREGAME else "") + "_player_weeks.csv"), index=False)
    pd.set_option("display.width", 200)
    print(table)


if __name__ == "__main__":
    main()
