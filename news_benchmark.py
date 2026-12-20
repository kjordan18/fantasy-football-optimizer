"""
Does player news predict who plays (and how much)?
==================================================

    python news_benchmark.py             # last season + this season; fits and saves the news weights
    python news_benchmark.py --no-save   # report only

For every Questionable tag on a final injury report in the test seasons, this
reads the player's ESPN news feed (RotoWire blurbs) as it stood at two
moments, and compares three estimates of whether he played:

  model        the Questionable model alone (injury, practice, history, role),
               walk-forward: each season scored by a model trained on earlier ones
  news_prior   model + news, with the hand-set starting weights in matchup/news.py
  news_fit     model + news, weights fitted on the other season (last season ->
               this season, this season -> last season), so no tag scores itself

Cutoffs:
  night_before   20 hours before kickoff (Saturday ~5 PM ET for a 1 PM Sunday game)
  pre_inactives  2 hours before kickoff, just before teams announce inactives

Only tags whose news feed reaches back before that week are scored (ESPN keeps
the most recent ~200 items per player).

Role check: if benchmark/output/espn_benchmark_player_weeks.csv exists (step 11),
it also shows our average miss for players whose news said "will start",
"committee", "snap count" and so on, to see whether those words carry points
the model is missing.

Saves cache weights to matchup/cache/news_model.json and the scored tags to
benchmark/output/news_benchmark_tags.csv.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

from matchup import news, questionable  # noqa: E402

OUT = os.path.join(PROJECT_DIR, "benchmark", "output")
CUTOFFS = {"night_before": pd.Timedelta(hours=20), "pre_inactives": pd.Timedelta(hours=2)}
SKILL = ["QB", "RB", "WR", "TE"]


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def questionable_tags(seasons):
    injuries, rosters, snaps = questionable.load_tables(range(questionable.FIRST_SEASON, max(seasons) + 1))
    frame = questionable.build_frame(injuries, rosters, snaps)
    parts = []
    for season in seasons:
        bundle = questionable.fit(frame[frame["season"] < season])
        tags = frame[(frame["season"] == season) & (frame["is_q"] == 1) & frame["played"].notna()].copy()
        tags["p_model"] = questionable.predict(bundle, tags)
        parts.append(tags)
    return pd.concat(parts, ignore_index=True), rosters


def main(save=True):
    import nflreadpy as nfl
    import env_config
    current = env_config.SEASON_ID
    seasons = [current - 1, current]
    print(f"Questionable tags {seasons[0]}-{seasons[1]}: building the play-probability model walk-forward ...")
    tags, rosters = questionable_tags(seasons)

    ros = rosters.dropna(subset=["espn_id"]).sort_values(["season", "week"]).drop_duplicates("gsis_id", keep="last")
    ros["espn_id"] = ros["espn_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    tags = tags.merge(ros[["gsis_id", "espn_id", "first_name", "last_name"]], on="gsis_id", how="inner")
    names = dict(zip(ros["espn_id"], zip(ros["first_name"].fillna(""), ros["last_name"].fillna(""))))

    print(f"  {len(tags):,} tags, {tags['espn_id'].nunique():,} players: reading their news feeds ...")
    archive = news.update_archive(tags["espn_id"].unique(), refresh_minutes=24 * 60)
    parsed = news.parsed_archive(archive[archive["espn_id"].isin(set(tags["espn_id"]))], names)

    games = news.kickoff_table(nfl.load_schedules(seasons).to_pandas())
    tags = tags.merge(games, on=["season", "week", "team"], how="inner")
    tags["window_start"] = news.window_start(tags["prev_kickoff"], tags["kickoff"])

    results, scored_all = [], []
    for label, before in CUTOFFS.items():
        keys = tags.copy()
        keys["cutoff"] = keys["kickoff"] - before
        sig = news.player_signals(parsed, keys[["gsis_id", "season", "week", "espn_id", "cutoff", "window_start"]])
        scored = keys.merge(sig.drop(columns=["espn_id", "cutoff", "window_start"]), on=["gsis_id", "season", "week"])
        scored = scored[scored["news_covered"] == 1].copy()
        scored["p_prior"] = news.adjust_play_probability(scored["p_model"], scored, news.PRIOR_WEIGHTS)
        scored["p_fit"] = np.nan
        for season in seasons:
            other = scored[scored["season"] != season]
            if len(other) >= 100:
                w = news.fit_weights(other)
                m = scored["season"] == season
                scored.loc[m, "p_fit"] = news.adjust_play_probability(scored.loc[m, "p_model"], scored[m], w)
        scored["cutoff_label"] = label
        scored_all.append(scored)
        for name, sub in (("all positions", scored), ("QB/RB/WR/TE", scored[scored["pos_group"].isin(SKILL)])):
            sub = sub.dropna(subset=["p_fit"])
            row = {"cutoff": label, "sample": name, "tags": len(sub), "played": sub["played"].mean(),
                   "with_news": (sub["n_news"] > 0).mean()}
            for col, tag in (("p_model", "model"), ("p_prior", "news_prior"), ("p_fit", "news_fit")):
                row[f"brier_{tag}"] = brier(sub["played"], sub[col])
                row[f"logloss_{tag}"] = log_loss(sub["played"], sub[col])
            results.append(row)

    table = pd.DataFrame(results)
    pd.set_option("display.width", 220)
    print("\nChance of playing for Questionable players (lower is better)")
    print(table.round(3).to_string(index=False))

    scored = pd.concat(scored_all, ignore_index=True)
    pre = scored[scored["cutoff_label"] == "pre_inactives"]
    print("\nHow often players played, by the last thing the news said (2 hours before kickoff)")
    last = np.select([pre["inactive"] == 1, pre["active"] == 1, pre["ruled_out"] == 1, pre["last_lean_out"] == 1,
                      pre["last_gtd"] == 1, pre["last_lean_in"] == 1, pre["n_news"] > 0],
                     ["inactive", "active", "ruled out", "leaning out", "game-time decision", "leaning in",
                      "news, no availability word"], "no news")
    calib = pre.assign(last=last).groupby("last").agg(tags=("played", "size"), played=("played", "mean"),
                                                      model_said=("p_model", "mean"), with_news=("p_fit", "mean"))
    print(calib.sort_values("tags", ascending=False).round(2).to_string())

    # weights for live use: all tags, at the cutoff a live run will usually have (night before)
    fit_on = scored[scored["cutoff_label"] == "night_before"]
    weights = news.fit_weights(fit_on)
    print("\nFitted news weights (logit scale; a multiplies the model's logit):")
    print("  " + ", ".join(f"{k} {v:+.2f}" for k, v in weights.items()))
    if save:
        news.save_weights(weights, {"seasons": seasons, "tags": int(len(fit_on)), "cutoff": "night_before",
                                    "table": table.round(4).to_dict("records")})
        print(f"  saved {news.MODEL_PATH}")
    os.makedirs(OUT, exist_ok=True)
    cols = ["season", "week", "team", "full_name", "position", "report_primary_injury", "practice", "played",
            "cutoff_label", "p_model", "p_prior", "p_fit", "n_news", "news_text"] + news.SIGNALS
    scored[[c for c in cols if c in scored]].to_csv(os.path.join(OUT, "news_benchmark_tags.csv"), index=False)
    table.to_csv(os.path.join(OUT, "news_benchmark.csv"), index=False)

    role_check(parsed, ros, games)


def role_check(parsed, ros, games):
    """Average miss of our projection for players with role words in their news, if step 11 has run."""
    path = os.path.join(OUT, "espn_benchmark_player_weeks.csv")
    if not os.path.exists(path):
        print("\nRole check skipped: run the ESPN benchmark (run_all step 11) first to create", path)
        return
    bench = pd.read_csv(path)
    proj_col = next((c for c in ("matchup_proj", "our_proj", "proj") if c in bench), None)
    if proj_col is None or "actual" not in bench:
        print("\nRole check skipped: benchmark file has no projection/actual columns")
        return
    bench = bench[bench["position"].isin(SKILL)].merge(
        ros[["gsis_id", "espn_id", "team"]].rename(columns={"gsis_id": "player_id"}), on="player_id", how="inner")
    bench = bench.merge(games, on=["season", "week", "team"], how="inner")
    bench["cutoff"] = bench["kickoff"] - CUTOFFS["night_before"]
    bench["window_start"] = news.window_start(bench["prev_kickoff"], bench["kickoff"])
    sig = news.player_signals(parsed[parsed["espn_id"].isin(set(bench["espn_id"]))],
                              bench[["player_id", "season", "week", "espn_id", "cutoff", "window_start"]])
    bench = bench.merge(sig[["player_id", "season", "week", "news_covered"] + news.ROLE],
                        on=["player_id", "season", "week"])
    bench = bench[bench["news_covered"] == 1]
    bench["miss"] = bench["actual"] - bench[proj_col]
    rows = [{"news said": "nothing about role", "player_weeks": int((bench[news.ROLE].sum(axis=1) == 0).sum()),
             "avg actual - ours": bench.loc[bench[news.ROLE].sum(axis=1) == 0, "miss"].mean()}]
    for s in news.ROLE:
        sub = bench[bench[s] == 1]
        rows.append({"news said": s.replace("_", " "), "player_weeks": len(sub), "avg actual - ours": sub["miss"].mean()})
    print("\nRole words vs our projection's miss (positive = we projected too low)")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main(save="--no-save" not in sys.argv)
