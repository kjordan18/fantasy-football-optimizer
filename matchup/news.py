"""
Player news: real-time text turned into features
================================================

The Friday injury report is a snapshot. Between it and kickoff, coaches and
beat writers say things the report can't: "expected to play", "game-time
decision", "the team plans to make him inactive", "he'll be on a snap
count", "Jones will start in place of Purdy". This module reads that text
and turns it into numbers the projection can use.

Source: ESPN's fantasy player-news feed, one request per player. It carries
every RotoWire blurb for the player (timestamped, usually within minutes of
the report it cites) plus ESPN's own stories. ESPN keeps months of history
per player, which is what lets us backtest. We read only the text and its
timestamp, never ESPN's projections.

    from matchup import news
    archive = news.update_archive(espn_ids)              # fetch + keep every blurb on disk
    sig = news.player_signals(archive, keys)             # one row of signals per player-game
    p = news.adjust_play_probability(p_model, sig)       # Questionable model + news

What a blurb becomes
--------------------
Each blurb is split into clauses, and only clauses about the player count
(RotoWire calls the player by his last name and everyone else by full name,
so "With Jahmyr Gibbs unlikely to play, Vaki is trending toward an expanded
workload" is a role signal for Vaki, not an injury signal). Each clause is
matched against a phrase list, most decisive first, so "isn't expected to
play" is read as lean-out before "expected to play" can match:

  availability  inactive, active, ruled_out, lean_out, gtd (game-time decision),
                lean_in, no_designation, setback
  practice      practice_dnp, practice_limited, practice_full
  role          role_up (will start, lead back, expanded workload),
                role_down (benched, committee), snap_limit (snap/pitch count)

For each player-game we keep the blurbs published after his previous game
and before the cutoff (kickoff, or Saturday night for a backtest of the
Friday/Saturday run), and summarise them: which signals appeared, and which
availability signal came last (the most recent word usually wins).

How the signals change the chance of playing
--------------------------------------------
A logistic layer on top of the Questionable model:
    logit(p) = a * logit(p_model) + sum(w_k * signal_k)
The weights are fitted by news_benchmark.py on past Questionable tags and
saved to cache/news_model.json; PRIOR_WEIGHTS below holds the December 2026
fit, used until that file exists.

Every fetched blurb is also appended to cache/news_archive.parquet, so the
history keeps growing past what ESPN serves.
"""

import concurrent.futures as cf
import json
import os
import re
import time

import numpy as np
import pandas as pd

from matchup.common import CACHE_DIR, ensure_dirs

FEED_URL = "https://site.api.espn.com/apis/fantasy/v2/games/ffl/news/players"
ARCHIVE_PATH = os.path.join(CACHE_DIR, "news_archive.parquet")
MODEL_PATH = os.path.join(CACHE_DIR, "news_model.json")
REFRESH_MINUTES = 30          # a player's feed is re-fetched when our copy is older than this
FETCH_WORKERS = 8

# ---------------------------------------------------------------- phrase lists
# Order matters: earlier categories consume their text first (negations before positives).
_P = [
    ("inactive", r"\b(?:is|been|will be|are) (?:listed as |officially |ruled )?inactive\b|\binactive (?:for|against|versus|vs\.?) "),
    ("active", r"\b(?:is|will be) (?:listed as )?active\b|\bactive (?:for|against|versus|vs\.?) "),
    ("ruled_out", r"ruled out|won'?t play|will not play|won'?t suit up|will not suit up|will miss|is out for|officially out|"
                  r"downgraded to out|has been downgraded|out indefinitely|won'?t be available|will not be available|"
                  r"placed .{0,30}on (?:injured reserve|ir\b|the reserve)|season-ending|will sit out|"
                  r"won'?t take the field|won'?t be activated|(?:aren'?t|isn'?t|are not|is not|not) activating|(?:didn'?t|did not|won'?t|will not) activate|(?:was|were|is) not activated|not (?:be )?activated|not going to play|isn'?t going to play"),
    ("lean_out", r"unlikely to (?:play|suit|be available|go)|(?:isn'?t|is not|not|aren'?t) expected to (?:play|suit up|be available|go)|"
                 r"doubtful|trending toward (?:sitting|not playing|missing|being inactive)|expected to (?:miss|sit)|likely to (?:miss|sit)|"
                 r"will likely (?:miss|sit)|plans? to (?:make|list) \w+(?: \w+)? inactive|"
                 r"not on track|long shot|week-to-week|doesn'?t expect to play|does not expect to play|"
                 r"in danger of missing|leaning toward (?:sitting|holding)|considered unlikely|"
                 r"(?:is|was) not seen (?:at|during)|absent from|no-?show"),
    ("gtd", r"game-?time decision|gametime decision|truly questionable|50-50|fifty-fifty|up in the air|"
            r"touch-and-go|not a slam dunk|(?:isn'?t|not) a lock|no guarantee|uncertain|unclear whether|will test .{0,30}(?:before|prior|pregame|warmups|warm-ups)|"
            r"pregame (?:workout|warmups|warm-ups)|will be a decision|day-to-day|work out (?:before|prior)"),
    ("role_down", r"benched|demoted|healthy scratch|lost (?:his|the) (?:starting )?(?:job|role)|backup role|reduced role|"
                  r"lesser role|(?:backfield |rb )?committee|timeshare|time-share|split (?:work|carries|reps|snaps|time)|"
                  r"won'?t start|will not start|not start|out of the starting lineup|move(?:d)? to the bench|"
                  r"behind \w+ on the depth chart|lose (?:snaps|work|touches)"),
    ("snap_limit", r"pitch count|snap count|snaps? (?:could|will|may|might) be (?:limited|monitored|managed)|limited snaps|"
                   r"workload (?:could|will|may|might) be (?:limited|managed|monitored)|eased? (?:him )?back|managed workload|"
                   r"limited role|(?:on|under) a snap|monitor(?:ed)? (?:his|the) (?:snaps|workload|reps)|not (?:be )?a full workload"),
    ("lean_in", r"expected to (?:play|suit up|be available|go|start|return|be active|be ready|face)|should (?:be )?good to go|good to go|"
                r"will play|(?:planning|in line|poised|primed) to (?:play|suit up|return)|plans to suit up|on track to (?:play|suit up|return|face)|trending (?:toward|towards) playing|trending in the right direction|"
                r"plans? to play|intends? to play|should play|will be available|expects? to play|optimistic|"
                r"in the clear|activated (?:\w+ )?(?:from|off)|trending (?:toward|towards) (?:a return|suiting up|being active)|set to (?:play|return|suit up)|fully expects|feels (?:good|great|fine)|on schedule|"
                r"no limitations|without limitations|will be ready|full go|ready to go|cleared"),
    ("no_designation", r"(?:no|without an?|without|not carry an?|doesn'?t carry an?|doesn'?t have an?|does not have an?|won'?t carry an?) "
                       r"(?:injury |game )?designation|(?:isn'?t|is not|wasn'?t|not) listed on|removed from the injury report|"
                       r"off the injury report|no injury status|won'?t be listed"),
    ("setback", r"setback|aggravated|re-?aggravat|re-?injur|tweaked|suffered a new|another injury|flare-?up|flared up"),
    ("practice_dnp", r"didn'?t practice|did not practice|non-?participant|not participat|sat out (?:of )?(?:\w+ )?practice|"
                     r"held out of (?:\w+ )?practice|missed (?:\w+ )?practice|absent from practice|didn'?t participate|did not participate|"
                     r"remained sidelined|wasn'?t spotted|was not spotted|no practice"),
    ("practice_limited", r"limited (?:participant|basis|practice|session|participation|in practice)|practiced on a limited|"
                         r"was limited|been limited|remained limited|limited during|limited again"),
    ("practice_full", r"full participant|full practice|practiced fully|practiced in full|full participation|full speed|"
                      r"fully participat|without restriction|upgraded to full|full-go|returned to practice|took part in practice|"
                      r"practiced (?:\w+ )?(?:monday|tuesday|wednesday|thursday|friday|saturday)|was spotted (?:at|taking part)"),
    ("role_up", r"will start|expected to start|in line to start|set to start|slated to start|named (?:the )?starter|"
                r"start in place of|starting role|take over|lead (?:back|role|the backfield)|top option|featured role|"
                r"bell-?cow|workhorse|expanded (?:role|workload)|increased? (?:role|workload|usage|snaps|work)|heavier workload|"
                r"increase in (?:\w+ )?(?:workload|role|snaps|targets|touches|work)|bigger role|more (?:work|touches|snaps|opportunities|targets|carries)|added opportunities|"
                r"elevated (?:from|to)|promoted|first-team reps|lead (?:the )?(?:team|backfield)|step into|bulk of the"),
]
PATTERNS = [(name, re.compile(rx, re.I)) for name, rx in _P]
AVAIL = ["inactive", "active", "ruled_out", "lean_out", "gtd", "lean_in", "no_designation"]
PRACTICE = ["practice_dnp", "practice_limited", "practice_full"]
ROLE = ["role_up", "role_down", "snap_limit"]
SIGNALS = [name for name, _ in _P]
# in-game news ("questionable to return", "won't return") is about the previous game
IN_GAME = re.compile(r"\bto return\b|\b(?:remainder|rest) of (?:the |sunday|monday|thursday|saturday|friday|tonight)|\bwon'?t return\b|\bwill not return\b|\breturned to (?:sunday|monday|thursday|saturday)'?s? (?:game|contest)|"
                     r"\bleft (?:sunday|monday|thursday|saturday)'?s?\b|\bexited\b|\bin the (?:first|second|third|fourth) quarter\b", re.I)

# Weights on the logit scale (a multiplies the Questionable model's logit), fitted by
# news_benchmark.py on 1,969 Questionable tags from 2025-2026 (night-before cutoff).
# inactive / active are almost never seen before inactives are announced, so they keep
# hand-set values. A newer fit in cache/news_model.json, if present, is used instead.
PRIOR_WEIGHTS = {
    "a": 0.83, "b": 0.03, "inactive": -5.00, "active": 4.00, "ruled_out": -1.83, "lean_out": 0.14,
    "gtd": -0.24, "lean_in": -0.22, "no_designation": 1.20, "setback": -0.60,
    "practice_dnp": -0.32, "practice_limited": 0.11, "practice_full": 0.11, "last_lean_out": -1.36,
    "last_gtd": 0.23, "last_lean_in": 1.01,
}


# ---------------------------------------------------------------- parsing
def _subject_clauses(text, first, last):
    """
    Pieces of text that are about this player. Every RotoWire blurb in a player's feed is
    filed under that player, who is called by his bare last name; anyone else is named in
    full ("Brock Purdy") or is a bare surname opening a statement ("Vaki is ..."). The text
    is cut at every name, and each piece belongs to the name that opens it (text before the
    first name belongs to the first name). Pieces after "if"/"whether"/"unless" are hypothetical
    and dropped.
    """
    if not text or not last:
        return [text] if text else []
    spans = []
    for m in re.finditer(rf"\b{re.escape(last)}\b", text):
        before = text[:m.start()].rstrip()
        prev = before.split(" ")[-1] if before else ""
        if prev and prev[:1].isupper() and prev not in _NOT_FIRST and prev != first and prev.isalpha():
            spans.append((m.start(), "other"))      # a different player with his surname
        else:
            start = m.start() - (len(first) + 1 if prev == first and first else 0)
            spans.append((start, "him"))
    mine = [s for s, _ in spans]
    for m in _FULL_NAME.finditer(text):
        a, b = m.group(1), m.group(2)
        if a in _NOT_FIRST or b in _NOT_FIRST or b.split(" ")[0] == last:
            continue
        if not any(abs(m.start() - s) < len(a) + len(b) + 2 for s in mine):
            spans.append((m.start(), "other"))
    for m in _BARE_SUBJECT.finditer(text):
        if m.group(1) not in _NOT_FIRST and m.group(1) != last and not any(abs(m.start() - s) < 30 for s, _ in spans):
            spans.append((m.start(), "other"))
    if not spans:
        return [text]
    spans.sort()
    pieces = []
    for i, (s, who) in enumerate(spans):
        e = spans[i + 1][0] if i + 1 < len(spans) else len(text)
        s0 = 0 if i == 0 else s
        if who == "him" and not _HYPOTHETICAL.search(text[max(0, s - 12):s]):
            pieces.append(text[s0:e])
    return pieces


_FULL_NAME = re.compile(r"(?=\b([A-Z][a-zA-Z'\.\-]+) ((?:St\. |Mc|Van |De)?[A-Z][a-zA-Z'\-]+(?: (?:Jr|Sr|II|III|IV)\.?)?)\b)")
_BARE_SUBJECT = re.compile(r"(?:^|[,;] |\bthat |\band )([A-Z][a-z'\-]+) (?:is|was|will|has|had|should|could|would|may|might|"
                           r"figures|appears|remains|isn't|won't|projects|looks|seems|took|saw|handled|played)\b")
_HYPOTHETICAL = re.compile(r"\b(?:if|whether|unless)\s*$", re.I)


# capitalised words that start sentences or name teams/titles, not first names
_NOT_FIRST = {
    "The", "With", "Head", "Coach", "Offensive", "Defensive", "General", "Manager", "Per", "According", "After",
    "Before", "If", "When", "Although", "Though", "Despite", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Week", "NFL", "ESPN", "Pro", "Bowl", "Super", "Team", "In", "On", "As", "His", "He",
    "Lions", "Bears", "Packers", "Vikings", "Cowboys", "Giants", "Eagles", "Commanders", "Saints", "Falcons",
    "Panthers", "Buccaneers", "Rams", "Seahawks", "Cardinals", "Chiefs", "Raiders", "Chargers", "Broncos",
    "Bills", "Dolphins", "Patriots", "Jets", "Ravens", "Steelers", "Browns", "Bengals", "Texans", "Colts",
    "Jaguars", "Titans", "Niners", "San", "New", "Los", "Las", "Green", "Kansas", "Tampa", "Fantasy", "Matt", "Mike",
}


STORY_SIGNALS = {"lean_out", "gtd", "lean_in", "snap_limit", "role_up", "role_down"}
_STORY_SKIP = re.compile(r"\bif\b|\bunless\b|\bshould he\b|\bwas (?:inactive|ruled|limited|held|sidelined|unable|out)\b|"
                         r"\blast (?:week|sunday|monday|thursday|game|season)\b|\bprevious\b|\bprior to\b|\bbefore being\b|"
                         r"\bin week \d|\bweek \d+ (?:loss|win|game)\b|\bhad been\b|\bmissed\b", re.I)


def parse_blurb(headline, story, first, last):
    """{signal: 1} for every signal found in clauses about this player."""
    found = {}
    if IN_GAME.search(headline or ""):
        return found
    # the headline is the news itself; the analysis paragraph adds hedges ("should be good to
    # go", "could be a game-time decision") but also recaps the past ("was inactive Week 2") and
    # what-ifs ("if he's inactive"), so from it we take only forward-looking hedges, and only
    # from sentences without past-tense recaps or "if"
    texts = [(headline or "", None)]
    if story:
        keep = [x for x in re.split(r"(?<=\.)\s+", story)[:3] if not _STORY_SKIP.search(x)]
        texts.append((" ".join(keep), STORY_SIGNALS))
    for text, allowed in texts:
        for clause in _subject_clauses(text, first, last):
            if IN_GAME.search(clause):
                continue
            rest = clause
            for name, rx in PATTERNS:
                if rx.search(rest):
                    if allowed is None or name in allowed:
                        found[name] = 1
                    rest = rx.sub(" ", rest)
    # "listed as questionable ... but expected to play" stays lean_in; an explicit "inactive"/"ruled out"
    # outranks practice notes in the same blurb
    return found


# ---------------------------------------------------------------- fetching + archive
def fetch_feed(espn_id, limit=200, session=None):
    import requests
    get = (session or requests).get
    r = get(FEED_URL, params={"limit": limit, "playerId": str(espn_id)}, timeout=30)
    r.raise_for_status()
    rows = []
    for item in r.json().get("feed", []):
        if item.get("type") not in ("Rotowire", "Story", "HeadlineNews"):
            continue
        # ESPN stories cover many players; keep only ones tagged to this player alone
        if item.get("type") != "Rotowire" and str(item.get("playerId", "")) != str(espn_id):
            continue
        rows.append({
            "news_id": str(item.get("id")), "espn_id": str(espn_id), "source": item.get("type"),
            "published": item.get("published") or item.get("lastModified"),
            "headline": item.get("headline") or "", "story": item.get("story") or "",
        })
    return rows


def load_archive():
    if os.path.exists(ARCHIVE_PATH):
        return pd.read_parquet(ARCHIVE_PATH)
    return pd.DataFrame(columns=["news_id", "espn_id", "source", "published", "headline", "story", "fetched_at"])


def update_archive(espn_ids, refresh_minutes=REFRESH_MINUTES, say=print):
    """Fetch the feed of every player whose copy is stale, merge into the archive, return it."""
    ensure_dirs()
    archive = load_archive()
    ids = sorted({str(e).replace(".0", "") for e in espn_ids if pd.notna(e) and str(e) not in ("", "nan")})
    now = pd.Timestamp.now(tz="UTC")
    if not archive.empty:
        last = pd.to_datetime(archive.groupby("espn_id")["fetched_at"].max(), utc=True)
        fresh = set(last[now - last < pd.Timedelta(minutes=refresh_minutes)].index)
        ids = [e for e in ids if e not in fresh]
    if not ids:
        return archive
    import requests
    session = requests.Session()
    rows, failed = [], 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(FETCH_WORKERS) as pool:
        futures = {pool.submit(fetch_feed, e, 200, session): e for e in ids}
        for fut in cf.as_completed(futures):
            try:
                got = fut.result()
                if not got:     # remember we looked, so an empty feed isn't re-fetched every run
                    got = [{"news_id": f"empty-{futures[fut]}", "espn_id": futures[fut], "source": "none",
                            "published": None, "headline": "", "story": ""}]
                rows.extend(got)
            except Exception:      # noqa: BLE001  (one player's feed failing shouldn't stop the run)
                failed += 1
    new = pd.DataFrame(rows)
    if not new.empty:
        new["fetched_at"] = now.isoformat()
        archive = pd.concat([archive, new], ignore_index=True)
        archive = archive.drop_duplicates("news_id", keep="last").reset_index(drop=True)
        archive.to_parquet(ARCHIVE_PATH, index=False)
    say(f"    player news: {len(ids) - failed} feeds fetched in {time.time() - t0:.0f}s"
        f"{f', {failed} failed' if failed else ''}; archive holds {int((archive['source'] != 'none').sum()):,} items")
    return archive


# ---------------------------------------------------------------- per player-game signals
def kickoff_table(schedules):
    """(season, week, team) -> kickoff (UTC) and previous game kickoff."""
    s = schedules[schedules["game_type"].fillna("REG") == "REG"].copy()
    when = pd.to_datetime(s["gameday"].astype(str) + " " + s["gametime"].fillna("13:00").astype(str), errors="coerce")
    s["kickoff"] = when.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    games = pd.concat([s[["season", "week", "home_team", "kickoff"]].rename(columns={"home_team": "team"}),
                       s[["season", "week", "away_team", "kickoff"]].rename(columns={"away_team": "team"})])
    games = games.sort_values(["team", "kickoff"])
    games["prev_kickoff"] = games.groupby("team")["kickoff"].shift(1)
    return games


def window_start(prev_kickoff, kickoff):
    """News counts from 6 hours after the previous game's kickoff (so in-game news from that
    game is left out), and never more than 6 days before this game's kickoff."""
    a = pd.to_datetime(prev_kickoff, utc=True) + pd.Timedelta(hours=6)
    b = pd.to_datetime(kickoff, utc=True) - pd.Timedelta(days=6)
    return a.where(a > b, b).fillna(b)


def parsed_archive(archive, names):
    """Archive rows with one column per signal. names: {espn_id: (first, last)}."""
    a = archive[archive["source"] != "none"].copy()
    a["published"] = pd.to_datetime(a["published"], utc=True, errors="coerce")
    a = a.dropna(subset=["published"])
    flags = []
    for e, h, s in zip(a["espn_id"], a["headline"], a["story"]):
        first, last = names.get(str(e), ("", ""))
        flags.append(parse_blurb(h, s, first, last))
    sig = pd.DataFrame(flags, index=a.index).reindex(columns=SIGNALS).fillna(0.0)
    return pd.concat([a, sig], axis=1)


def player_signals(parsed, keys):
    """
    keys: DataFrame with espn_id, cutoff (UTC), window_start (UTC) plus any id columns.
    Returns keys + one column per signal (seen in the window), last_* (most recent
    availability word), n_news, hours_since_news, news_text (latest relevant headline).
    """
    keys = keys.copy()
    keys["espn_id"] = keys["espn_id"].astype(str)
    by_player = {e: g.sort_values("published") for e, g in parsed.groupby("espn_id")}
    out = []
    for row in keys.itertuples(index=False):
        g = by_player.get(row.espn_id)
        rec = {s: 0.0 for s in SIGNALS}
        rec.update({"last_lean_out": 0.0, "last_gtd": 0.0, "last_lean_in": 0.0, "n_news": 0,
                    "hours_since_news": np.nan, "news_text": "", "news_covered": 0.0})
        if g is not None:
            rec["news_covered"] = float(g["published"].min() < row.window_start)
            w = g[(g["published"] > row.window_start) & (g["published"] <= row.cutoff)]
            if not w.empty:
                rec["n_news"] = len(w)
                rec["hours_since_news"] = (row.cutoff - w["published"].max()).total_seconds() / 3600
                for s in SIGNALS:
                    rec[s] = float(w[s].max())
                # practice: only the most recent practice note counts
                prac = w[w[PRACTICE].sum(axis=1) > 0]
                for s in PRACTICE:
                    rec[s] = float(prac[s].iloc[-1]) if not prac.empty else 0.0
                avail = w[w[AVAIL + ["setback"]].sum(axis=1) > 0]
                if not avail.empty:
                    last = avail.iloc[-1]
                    if last["inactive"] or last["ruled_out"] or last["lean_out"]:
                        rec["last_lean_out"] = 1.0
                    elif last["gtd"]:
                        rec["last_gtd"] = 1.0
                    elif last["lean_in"] or last["no_designation"] or last["active"]:
                        rec["last_lean_in"] = 1.0
                    rec["news_text"] = str(last["headline"])[:200]
                elif not w.empty:
                    rec["news_text"] = str(w.iloc[-1]["headline"])[:200]
        out.append(rec)
    return pd.concat([keys.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------- news layer on the chance of playing
FEATURES = ["inactive", "active", "ruled_out", "lean_out", "gtd", "lean_in", "no_designation", "setback",
            "practice_dnp", "practice_limited", "practice_full", "last_lean_out", "last_gtd", "last_lean_in"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    return np.log(p / (1 - p))


def load_weights():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH) as fh:
            return json.load(fh)["weights"]
    return dict(PRIOR_WEIGHTS)


def adjust_play_probability(p_model, signals, weights=None):
    """Chance of playing after the news. signals: frame (or dict-like rows) with FEATURES columns."""
    w = weights or load_weights()
    z = w.get("a", 1.0) * _logit(p_model) + w.get("b", 0.0)
    for f in FEATURES:
        if f in signals:
            z = z + w.get(f, 0.0) * np.asarray(signals[f], dtype=float)
    return 1 / (1 + np.exp(-z))


def fit_weights(frame, C=1.0, min_count=20):
    """Fit a, b and the signal weights by L2 logistic regression. frame: p_model, played, FEATURES."""
    from sklearn.linear_model import LogisticRegression
    X = np.column_stack([_logit(frame["p_model"])] + [frame[f].astype(float) for f in FEATURES])
    model = LogisticRegression(C=C, max_iter=2000)
    model.fit(X, frame["played"].astype(int))
    coef = model.coef_[0]
    w = {"a": float(coef[0]), "b": float(model.intercept_[0])}
    w.update({f: float(c) for f, c in zip(FEATURES, coef[1:])})
    # a signal seen too rarely to fit (e.g. "inactive" before inactives are announced)
    # keeps its starting weight
    for f in FEATURES:
        if frame[f].sum() < min_count:
            w[f] = PRIOR_WEIGHTS[f]
    return w


def save_weights(weights, info):
    ensure_dirs()
    with open(MODEL_PATH, "w") as fh:
        json.dump({"weights": weights, "info": info}, fh, indent=1)


def describe(row):
    """Short note for the projection table, e.g. 'news: expected to play (lean in)'."""
    tags = [s.replace("_", " ") for s in AVAIL + ["setback"] + ROLE if row.get(s)]
    return ", ".join(tags)


# ---------------------------------------------------------------- live use
def week_signals(season, week, players, schedules, rosters, cutoff=None, say=print):
    """
    Signals for this week's players. players: iterable of gsis_ids. cutoff defaults to now
    (each player's kickoff if that is sooner). Returns a frame keyed by gsis_id.
    """
    ros = rosters[rosters["season"] == season].dropna(subset=["espn_id"])
    ros = ros.sort_values("week").drop_duplicates("gsis_id", keep="last")
    ros = ros[ros["gsis_id"].isin(set(players))]
    if ros.empty:
        return pd.DataFrame()
    espn = ros["espn_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    names = dict(zip(espn, zip(ros["first_name"].fillna(""), ros["last_name"].fillna(""))))
    archive = update_archive(espn.tolist(), say=say)
    games = kickoff_table(schedules)
    games = games[(games["season"] == season) & (games["week"] == week)]
    keys = pd.DataFrame({"gsis_id": ros["gsis_id"].to_numpy(), "espn_id": espn.to_numpy(),
                         "team": ros["team"].to_numpy()}).merge(games[["team", "kickoff", "prev_kickoff"]],
                                                                on="team", how="left")
    now = pd.Timestamp.now(tz="UTC") if cutoff is None else pd.Timestamp(cutoff)
    keys["cutoff"] = keys["kickoff"].where(keys["kickoff"] < now, now).fillna(now)
    keys["window_start"] = window_start(keys["prev_kickoff"], keys["kickoff"].fillna(keys["cutoff"]))
    parsed = parsed_archive(archive[archive["espn_id"].isin(set(espn))], names)
    return player_signals(parsed, keys)


# ---------------------------------------------------------------- hook into the weekly projection
BASE_PLAY_RATE = 0.67          # share of final-report Questionable players who play (2018-2024)
NEWS_SKILL = {"QB", "RB", "WR", "TE", "K"}


def prepare(ctx, season, week, say=print):
    """
    Read this week's news for regulars and injured players, then fill teammates.NEWS:
      - Questionable on the final report: the Questionable model's chance, moved by the news
      - no final designation yet, but the latest news says ruled out / inactive: 0 (out)
      - no final designation yet, latest news leans out ("unlikely to play"): a Questionable-
        style chance from the base rate, moved by the news
    teammates.report_status reads NEWS, so the player's own projection and his teammates'
    extra work both use it. Runs once per ctx and week. Set FF_NO_NEWS=1 to skip.
    """
    from matchup import teammates
    if os.environ.get("FF_NO_NEWS"):
        return {}
    done = ctx.setdefault("_news_done", {})
    if (season, week) in done:
        return done[(season, week)]
    t0 = time.time()
    try:
        raw = ctx["raw_usage"]
        recent = raw[(raw["season"] == season) & (raw["week"] >= week - 4) & (raw["week"] < week)]
        ros = ctx["rosters"]
        ros = ros[ros["season"] == season]
        skill = set(ros[ros["position"].isin(NEWS_SKILL)]["gsis_id"])
        ids = set(recent["player_id"].dropna().unique()) & skill
        inj = ctx["injuries"]
        inj = inj[(inj["season"] == season) & (inj["week"] == week)]
        ids |= set(inj[inj["position"].isin(NEWS_SKILL)]["gsis_id"].dropna())
        sig = week_signals(season, week, ids, ctx["schedules"], ctx["rosters"], say=say)
    except Exception as exc:      # noqa: BLE001  (no network etc.: projections go on without news)
        say(f"    ! player news unavailable ({exc}); using the injury report only")
        done[(season, week)] = {}
        return {}
    if sig.empty:
        done[(season, week)] = {}
        return {}

    status = dict(zip(inj["gsis_id"], inj["report_status"]))
    weights = load_weights()
    news_probs, notes = {}, {}
    changed = []
    for row in sig.to_dict("records"):
        gid = row["gsis_id"]
        if row["n_news"] == 0:
            continue
        tags = describe(row)
        if tags or row["news_text"]:
            notes[gid] = {"signals": tags, "headline": row["news_text"]}
        key = (gid, season, week)
        final = status.get(gid)
        if isinstance(final, str) and final in ("Out", "Doubtful"):
            continue
        if row["last_lean_out"] and (row["ruled_out"] or row["inactive"]):
            # downgraded / ruled out / inactive after the report, or IR: out
            base = teammates.Q_MODEL.get(key, BASE_PLAY_RATE) if final == "Questionable" else 1.0
            p = 0.0
        elif final == "Questionable":
            base = teammates.Q_MODEL.get(key, BASE_PLAY_RATE)
            p = float(adjust_play_probability([base], {f: [row[f]] for f in FEATURES}, weights)[0])
        elif row["last_lean_out"]:
            base = BASE_PLAY_RATE
            p = float(adjust_play_probability([base], {f: [row[f]] for f in FEATURES}, weights)[0])
        else:
            continue
        news_probs[key] = round(p, 3)
        notes.setdefault(gid, {})["p_before_news"] = base
        if abs(p - base) >= 0.05:
            changed.append(gid)
    teammates.NEWS.update(news_probs)
    teammates.NEWS_NOTES.update(notes)
    n_out = sum(1 for p in news_probs.values() if p == 0)
    say(f"    player news: {len(sig)} players read, {int((sig['n_news'] > 0).sum())} with news this week; "
        f"{len(changed)} chances of playing moved by the news, {n_out} ruled out after the report "
        f"({time.time() - t0:.0f}s)")
    done[(season, week)] = news_probs
    return news_probs


def note_for(gid):
    """'expected to play' style text for a player's projection note, or ''."""
    from matchup import teammates
    info = teammates.NEWS_NOTES.get(gid) or {}
    head = info.get("headline") or ""
    if not head:
        return ""
    head = re.sub(r",\s+[A-Z][\w\.' ]+ (?:of|for) [^,]+ reports?\.?$", ".", head)   # drop "..., X of Y reports"
    return f"news: {head[:140]}"
