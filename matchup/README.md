# Matchup models

Five add-on models that feed extra features into the per-channel projection
models. Like `weather/`, they live in their own folder and don't change
`weekly_projection_model.py`. They import its functions and train the same
kind of per-channel models with the extra features added.

## Running it

The easy way is `run_all.py` in the project folder (see the top of that file).
Open it in VS Code and click **Run Cell** on each step, or run
`python run_all.py` from a terminal.

If you want to run just this folder, from the project folder:

```bash
python -m matchup.evaluate                           # backtest + choose feature groups (~2 min)
python -m matchup.project_week --season 2026 --week 13
```

The first run downloads about 1 GB of nflverse data (play-by-play is the big
part) into `matchup/cache/`. Past seasons are never downloaded again. The
current season refreshes every 12 hours, and injuries every 4.

## The five models

| Group | File | What it measures |
|---|---|---|
| Vegas lines | `vegas.py` | Implied team total, opponent implied total, spread, over/under, and this week's implied total vs the team's usual |
| Usage / opportunity | `usage.py` | Snap share, target share, air-yards share, WOPR, carry share, red-zone target share, goal-line carry share, expected fantasy points (xFP) by channel, points over expected. All are trailing 3- and 6-game averages |
| Teammate availability + QB | `teammates.py` | Targets, carries and air yards vacated by injured or departed regulars (split by WR, TE and RB). Also the starting QB's shrunk EPA per dropback, a QB-change flag, and the starter vs the team's usual QB |
| Position-group ratings | `unit_ratings.py` | Opponent-adjusted ratings for every team's units, on offense and defense |
| Rest and travel | `rest_travel.py` | Rest days, rest advantage, short week, off a bye, home, neutral site, division game, dome, time zones crossed, West-coast team in an early game, prime time |

### How the unit ratings work

Every play before the week being rated is modeled as league average plus an
offense effect plus a defense effect. The fit is a weighted ridge regression
(`unit_ratings.py`):

* Recent games count more (6-week half-life). Last season fades out, since
  it's treated as 10 extra weeks old.
* Offense and defense are fit together, so a pass rush that piled up sacks
  against weak lines gets less credit.
* Ridge shrinks small samples toward average.

| Own team (helps or hurts your player) | Opposing team |
|---|---|
| Pass offense (EPA per dropback) | Pass defense |
| Pass protection (sack + QB hit rate allowed) | Pass rush |
| Run game (EPA per designed run) | Run defense |
| Run blocking (stuff rate) | Run-stopping front |
| WR room, TE room, RB receiving (EPA on targets to that position) | Coverage vs WR, vs TE, vs RB |
| Pass rate over expected, plays per game | Opponent's pass offense (shootout risk) |

Each player also gets matchup terms that add his own unit's rating to the
opposing unit's rating (for example, his line's pressure allowed plus the
other team's pressure created). He also gets the coverage numbers for his
own position.

**Public data replacing PFF grades:** the ratings come from nflverse
play-by-play. NGS, FTN charting and the participation data (man/zone
coverage, pressure, time to throw) are also free in nflverse, but they only
cover recent seasons, so they aren't used yet.

## Backtest results (2025 holdout)

`evaluate.py` picks each position's groups using 2024 only (models trained
on 2018-2023). It then reports 2025 with models trained on 2018-2024. The
numbers are the average miss in league points per player-week, so lower is
better.

| Feature set | QB | RB | WR | TE | K |
|---|---|---|---|---|---|
| Current model | 6.80 | 4.27 | 3.76 | 3.26 | 3.89 |
| + Vegas lines | 6.67 | 4.23 | 3.75 | 3.21 | 3.84 |
| + Usage | 6.79 | 4.26 | 3.75 | 3.19 | 3.90 |
| + Teammates + QB | 6.59 | 4.20 | 3.76 | 3.22 | 3.86 |
| + Unit ratings | 6.70 | 4.27 | 3.77 | 3.23 | 3.82 |
| + Rest and travel | 6.80 | 4.27 | 3.77 | 3.26 | 3.86 |
| + every group | 6.44 | 4.19 | 3.73 | 3.13 | 3.76 |
| **Chosen for each position** | **6.44** | **4.19** | **3.73** | **3.15** | **3.76** |

The groups chosen for each position are saved in
`output/selected_feature_groups.json`.

`output/unit_influence.csv` shows how far each factor moves a player beyond
what his recent form already predicts, in points per 1 standard deviation.
Positive means the player tends to outscore his form when the factor is high.
The biggest effects:

* **Kickers:** Vegas implied total and spread, about +0.6.
* **RBs:** snap share +0.5, implied total +0.5, starting QB quality +0.4,
  vacated carries +0.3.
* **TEs:** snap share +0.5, implied total +0.35, opponent pass D allowing
  more +0.3, opponent pass rush -0.26.
* **WRs:** snap share +0.4, vacated targets +0.26, implied total +0.2.
* **QBs:** QBs on strong offenses tend to come in a bit under their recent
  form. That's regression to the mean, which the new features now correct
  for.

## Playoff stakes (`stakes.py`)

Works out whether each team is eliminated, has clinched, or is locked into its
playoff seed before every week, by playing out the rest of the schedule with
the NFL tiebreakers. `python stakes_benchmark.py` re-runs the study.

* **Eliminated teams:** regulars play and score about as usual. No adjustment.
* **Clinched teams:** normal until the last week of the season. In that week
  some rest people when there's little seeding left to gain, so those players
  get a note but no cut.
* **Locked seed, last week of the season:** only 44% of regulars played, and
  the ones who did scored 61% of their projection. Projections are cut to
  match. If a player is also Questionable, the lower chance of playing is
  used, not both. On game day only the lighter workload is applied, because
  inactives are already known.

## Files in `output/`

| File | Contents |
|---|---|
| `feature_group_backtest.csv` | Every position, feature set and season, with average miss, improvement and 95% CI |
| `selected_feature_groups.json` | The groups used for each position |
| `unit_influence.csv` | Points per SD for each factor |
| `residual_quantiles.json` | Floor and ceiling spreads (10th and 90th percentile misses, by projection size) |
| `unit_rankings_<season>_wk<week>.csv` | Every team's unit ranks going into the week (1 = best) |
| `roster_projection_matchup.csv` | Your roster: each channel, floor, median, ceiling, change vs the main model, and why |
| `optimized_lineup_matchup.csv` | Lineup from those numbers (before weather) |

## Notes and limits

* **Injury report timing:** next week's vacated-opportunity numbers use the
  NFL injury report (Out or Doubtful) once it's published, from Wednesday
  on. Before that they use roster status only (IR, inactive, cut, traded).
  Rerun later in the week for the best numbers.
* **D/ST:** D/ST still comes from the main model.
* **Floor and ceiling:** these are the 10th and 90th percentile outcomes for
  similar projections at that position. Don't add them up across a lineup,
  because players don't all hit their floor in the same week.
* **Kickers:** the unit ratings use passing ratings for kickers. That's a
  rough proxy for drives that stall in field-goal range.
