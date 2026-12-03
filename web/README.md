# Web app

A public page where anyone pastes an ESPN league link (plus two login cookies
if the league is private) and gets:

- the best lineup for the coming week, with floor / projection / ceiling and why
- waiver moves that raise their rest-of-season starting lineup, and the best
  free agents per position
- rest-of-season power rankings and positional scarcity
- trade ideas, and a trade simulator for any two teams

## How it is split

Retraining the models takes minutes and about 200 MB of cached data, too much
for a serverless request. So the work is split in two:

| Where | What | When |
|---|---|---|
| Your PC | `export_web_data.py` runs **our** model for the ~700 most-owned players, every remaining week, and saves points per scoring channel to `ffweb/data/projections.json` | weekly (step 14 of `run_all.py`) |
| Vercel | `app.py` (one WSGI app: `POST /api/analyze`, `POST /api/trade`) pulls the visitor's league from ESPN, re-score the channels with that league's rules (`ffweb/scoring.py`), then run the same `LeagueModel` the Streamlit app uses | every visit, a few seconds |

`trade/` in this folder is a generated copy of the project's `trade/engine.py`
and `trade/lineup.py` (the export refreshes it), so both apps share one trade engine.
ESPN projections are never used; ESPN only supplies league data.

## Run it locally

```bash
pip install -r web/requirements.txt
python web/dev_server.py        # http://localhost:8000
python web/dev_server.py --use-my-login   # private league: uses the cookies in your .env
```

## Weekly update

```bash
python run_all.py               # step 14 writes web/ffweb/data/projections.json
git add web && git commit -m "Week N projections" && git push
```

Vercel redeploys on every push to the main branch.

## Deploy (first time)

1. Import the GitHub repo at [vercel.com/new](https://vercel.com/new).
2. Set **Root Directory** to `web`. Framework preset: **Other**. No build command.
3. Deploy. `pyproject.toml` points Vercel at `app:app`; the page itself is in `public/`.

## Privacy

Cookies are sent to ESPN for that one request and never stored or logged.
The page remembers only the league link, in the visitor's own browser.
