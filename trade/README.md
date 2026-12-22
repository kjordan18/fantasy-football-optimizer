# Rest-of-season projections and trade simulator

## Run it

```bash
python run_all.py                 # steps 12 and 13 build ROS projections and trade ideas
streamlit run trade/app.py        # opens the trade simulator at http://localhost:8501
```

Or on their own, from the project folder:

```bash
python -m trade.league_data       # pull every roster + free agents from ESPN
python -m trade.ros               # ROS projections (about 1-2 minutes)
python -m trade.ros --refresh-league --start-week 14
```

Needs `pip install streamlit` once (scipy is already installed for the lineup optimizer).
It uses the same `.env` login as the rest of the project.

## Rest-of-season (ROS) projections (`ros.py`)

Every rostered player in the league, plus the top 40 free agents at each
position, is projected for every week from next week through the league's
last scoring period (playoffs included).

* Each week uses that week's real opponent, through the same per-scoring-channel
  models as the weekly projection. Bye weeks are 0.
* Next week uses the full matchup + weather projection for every team.
* Short-term injuries (OUT, doubtful, questionable) only cost next week.
  IR players are assumed back after `IR_WEEKS_OUT` (4) weeks.
* Weeks after next are multiplied by a per-position availability factor
  (`AVAILABILITY`, for example RB 0.89), because players miss games.
* To correct the model by hand, edit `trade/ros_overrides.csv`:

  | name | return_week | ros_multiplier | comment |
  |---|---|---|---|
  | C.J. Stroud | 16 | | back from IR in week 16 |
  | Some Player | 0 | | out for the season |
  | Another Guy | | 0.8 | losing snaps |

Outputs go to `trade/output/`: `ros_weekly.csv` (one row per player-week) and
`ros_players.csv` (one row per player, weeks as columns).

## How a trade is scored (`engine.py`)

For both teams:

1. **Lineup impact (the main number).** For every remaining week, the best
   starting lineup is built before and after the trade, using your league's
   real lineup slots (FLEX, OP and so on). The change in total starter points
   is the trade's value to that team. A player you'd never start adds about
   0. Covering a bye or a weak slot adds a lot.
2. **Roster spots.** A team that gets more players than it sends drops
   whoever hurts its lineup least. A team that gets fewer picks up the best
   free agent.
3. **Free agents.** Before and after the trade, each team also makes its best
   waiver swaps. That way a trade isn't credited with a pickup the team could
   make anyway.
4. **Positional scarcity.** Replacement level is the best free agent at each
   position. Value over replacement (VOR) is ROS points minus that. Positions
   where starters sit far above replacement (usually RB and WR) get a higher
   `scarcity_index`.
5. **Fairness.** VOR sent vs. received shows whether the other manager is
   likely to see the trade as fair, apart from whether it helps you.

A playoff-week weight slider lets playoff weeks count more, for example
when you've already clinched a spot.

## The app (`app.py`)

* **Trade simulator.** Pick a partner and players on each side. You get the
  verdict for both teams, lineup points before and after, roster moves, a
  week-by-week chart, and the starting lineups for any week.
* **Trade finder.** Searches 1-for-1, 2-for-1, 1-for-2 and 2-for-2 trades
  that raise your lineup without lowering theirs (the allowed loss is
  adjustable). Click a row to open that trade in the simulator.
* **Rest-of-season rankings** for everyone, your team, free agents or the
  other teams.
* **League + scarcity.** ROS power rankings and the positional scarcity table.

## Position value and manager habits

```bash
python -m trade.position_value        # what each position is worth vs. its draft price
python -m trade.manager_tendencies    # what each manager in your league pays for it
```

`position_value.py` re-scores every season since 2020 with your rules, fills
the whole league's lineup slots each week to find replacement level, and
compares what players returned with what their preseason rank costs. It uses
the league size from the step 12 snapshot (`--teams 12` overrides it). D/ST
isn't covered.

`manager_tendencies.py` reads your league's drafts, pickups and trades from
ESPN and estimates how far each manager leans toward or away from each
position, counting the players they passed on as well as the ones they took.
It handles snake drafts, not auctions. With a single draft the leans are weak
evidence. Its output names your leaguemates, so it stays in `trade/output/`,
which git ignores.

## Later: web app

`engine.py` takes two plain inputs, the ROS table and the league snapshot
JSON, and returns plain dicts and DataFrames. A Vercel or other web front
end can call the same functions behind an API without changing the math.
