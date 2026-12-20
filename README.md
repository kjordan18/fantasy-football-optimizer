# Weekly Fantasy Points Projection Model

Projects every player on your ESPN roster for the upcoming week using your
league's exact scoring, picks the best lineup, ranks waiver pickups, and
ranks every team in the league.

## Setup

```bash
pip install -r requirements.txt
```

Point it at your league. Copy `.env.example` to `.env` and paste your ESPN
league URL (any page with `leagueId=` in the address, ideally your team page so
it includes `teamId=`):

```
ESPN_LEAGUE_URL=https://fantasy.espn.com/football/team?leagueId=123456&seasonId=2026&teamId=1
```

Private leagues also need your ESPN login cookies (browser DevTools ->
Application -> Cookies -> fantasy.espn.com -> `espn_s2` and `SWID`). Put them in
`.env` too, or set them in your shell, which wins over `.env`:

```powershell
$env:ESPN_S2 = "your_espn_s2_value"
$env:ESPN_SWID = "{your-swid-value}"
```

`.env` is git-ignored, so your league ID and cookies never get committed.
Check what was picked up with `python env_config.py`. If you leave out
`teamId`, your team is found from the owner of the `SWID` cookie.

Then pull your league settings and roster once (and whenever your roster changes):

```bash
python espn_league_config.py
```

## Weekly run

```bash
python weekly_projection_model.py              # normal run, ~10 seconds
python weekly_projection_model.py --week 14    # project a specific week
python weekly_projection_model.py --retrain    # force a full retrain + backtest
```

The week defaults to the upcoming NFL week.

### Saved models (why most runs are fast)

Training and backtesting only run when the saved models in `model_cache/`
are missing, older than 7 days (`MODEL_MAX_AGE_DAYS`), or your league's
scoring rules changed. Otherwise the script loads the saved models, downloads
only the current season's stats, and goes straight to projections.
Past seasons of player stats and D/ST scores are also cached in
`model_cache/`. Delete that folder any time to start fresh.

## Outputs

Every run:
- `roster_projection.csv` - each player's projection by scoring channel,
  with a `projection_note` for bye week / OUT / IR / no match
- `optimized_lineup.csv` - best lineup for QB, 2 RB, 2 WR, TE, FLEX, OP, K, D/ST
- `waiver_pickups.csv` - top free agents per position (needs ESPN cookies)
- `team_projection_rankings.csv` - every league team's optimized lineup total

Only when the models retrain:
- `component_backtest_metrics.csv` - 2025 MAE with vs. without matchup features
- `dst_component_backtest_metrics.csv` - same for D/ST
- `backtest_metrics.csv` / `weekly_predictions.csv` - naive vs. linear vs.
  gradient boosting on total points

## How it works

1. **Data** - weekly player stats from nflverse (`nflreadpy`), 2018 on.
   D/ST scores are built from play-by-play.
2. **Scoring** - `custom_scoring.py` applies your ESPN rules (half PPR,
   4-pt passing TDs, ESPN D/ST points/yards-allowed tiers, etc.).
3. **Features** - 3- and 6-game trailing averages of each scoring channel and
   usage stat (shifted so a week never sees its own result), plus what the
   opponent has allowed to that position over its last 6 games.
4. **Models** - one gradient-boosting model per scoring channel per position
   (passing yards, receiving TDs, sacks, ...); the channel projections are
   summed to a total.
5. **Lineup** - an assignment solver maximizes projected points across slots.

## How do we compare with ESPN?

```bash
python espn_benchmark.py                    # last season + this season, every finished week
python espn_benchmark.py --seasons 2026     # one season
python espn_benchmark.py --main-only        # skip the matchup model (faster)
python run_all.py --benchmark               # same thing as step 11 of the weekly run
```

Downloads ESPN's projection for every past week (ESPN keeps them; uses your
league's scoring with the cookies in `.env`), re-creates our projection for the
same weeks walk-forward (each season predicted only from earlier seasons), and
scores both against what actually happened. Tables print by position, by
scoring category (yards, TDs, receptions, field goals...), and by week, and
are saved in `benchmark/output/`. ESPN downloads are cached in `benchmark/cache/`.

Shelved: `espn_blend.py` and `espn_correction.py` (ESPN as a model input) are kept for reference but unused; ESPN is a diagnostic only (`python run_all.py --espn-blend` re-enables the blend), and `espn_gap_analysis.py` studies where ESPN beats us.

## Web app

`web/` is a public page (deployed on Vercel) where anyone pastes an ESPN
league link and gets a lineup, waiver moves, power rankings, trade ideas and
a trade simulator from this model. `python export_web_data.py` (step 14 of
`run_all.py`) exports this week's projections for it. See `web/README.md`.

## Checking the scoring

```bash
python custom_scoring.py --player "Jordan Love" --season 2026 --week 10 --espn-score 18.4
python custom_scoring.py --defense-team PIT --season 2026 --week 10 --espn-score 7
```

## Game day (after inactives)

`python gameday.py --push` re-runs the week with ESPN's live player statuses
(about 11:45 ET Sunday, after inactives for the early games), so late scratches
are zeroed and their teammates get the extra work, then pushes the refreshed
projections to the web app. Before that, players listed Questionable on the
final game-status report are projected at their chance of playing, from
`matchup/questionable.py` (injury type, final practice, weeks on the report,
record playing through past Questionable tags, snap share; trained on past
seasons). Mid-week practice tags are not discounted.
`python availability_benchmark.py` measures what this is worth on past weeks.

## Player news

Between the Friday injury report and kickoff, coaches and beat writers say
things the report can't: "expected to play", "game-time decision", "the team
plans to make him inactive", "downgraded to out". `matchup/news.py` reads every
RotoWire blurb in ESPN's player-news feed (text and timestamp only, never ESPN's
projections), works out which parts are about the player himself, and turns
the phrases into signals: inactive / active / ruled out / leaning out /
game-time decision / leaning in / no designation / setback, the latest
practice note, and role words (will start, committee, snap count).

Each weekly run (`USE_PLAYER_NEWS` in `run_all.py`):

- **Questionable players**: the Questionable model's chance of playing is moved
  by the news (for example, "expected to play" 83% -> 90%; "ruled out" -> 0).
- **Late downgrades**: a player with no Out tag whose latest news says ruled
  out, inactive or placed on IR is projected at 0, and his teammates get his work.
- **Mid-week**: "unlikely to play" news counts before the final report is out.
- Every projection gets `news_signals` and `news_headline` columns.

Every blurb read is kept in `matchup/cache/news_archive.parquet`, so the
history grows past the ~200 items ESPN keeps per player.

```bash
python news_benchmark.py    # backtest on last + this season's Questionable tags, refit the weights
```

On 2025-2026 Questionable tags at QB/RB/WR/TE (Brier score, lower is better):
model alone 0.217; with news read the night before 0.189; read 2 hours before
kickoff 0.151. Of players whose latest news said "ruled out", 3% played;
"leaning out" 16%; "leaning in" 89%. Role words are shown but don't change
points yet: the benchmark's role check (needs step 11's output) measures
whether they should.
