"""
How each manager in your league over- or undervalues positions
==============================================================

    python -m trade.position_value         # first: what positions are really worth
    python -m trade.manager_tendencies     # then: what each manager pays for them

Reads the league's own history from ESPN (this season plus earlier seasons
ESPN still lets you open) and scores every manager on:

  draft     how much earlier than the consensus list they take each position,
            compared with the rest of the room, judged on every pick they made
            and every player they passed on. +1.0 = treats a pick-20 player
            like a pick-10 one.
  waivers   share of his pickups and of his waiver budget by position
  trades    every completed trade, with our value for both sides

One draft is only ~15 picks per manager, so leans are pulled toward zero and
only clear ones (CONFIDENCE) turn into targets. Treat them as a starting
point, not a fact, until there are several drafts behind them.

Writes manager_draft.csv, manager_waivers.csv, manager_trades.csv and
manager_targets.csv to trade/output/ (git-ignored: they name your leaguemates).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from trade import position_value as pv

OUTPUT_DIR = pv.OUTPUT_DIR
ESPN_POSITIONS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "D/ST"}
PRIOR_SD = 0.5             # how far managers are expected to differ (log2 price); smaller = more shrinkage
ROOM_SD = 2.0              # loose prior on what the whole room does
MAX_HELD = 4               # roster need: 4 or more already drafted counts as one group
BOARD = 60                 # best available players considered at each pick
CONFIDENCE = 1.3           # act on a lean only when it is this many sds from zero (~90% one-sided)
SEASONS_BACK = 6
SKIP_TYPES = {"TRADE_PROPOSAL", "TRADE_DECLINE", "TRADE_VETO"}


# --------------------------------------------------------------------------
# ESPN history
# --------------------------------------------------------------------------
def fetch_history(last_season=None):
    """(picks, moves, notes) across every season ESPN will open for this login."""
    import espn_league_config as elc
    from espn_api.football import League
    from env_config import ESPN_S2, ESPN_SWID, LEAGUE_ID, SEASON_ID
    last = last_season or SEASON_ID
    login = {"espn_s2": ESPN_S2, "swid": ESPN_SWID} if ESPN_S2 and ESPN_SWID else {}
    picks, moves, notes, names = [], [], [], {}
    for season in range(last, last - SEASONS_BACK, -1):
        try:
            league = elc.fetch_league() if season == SEASON_ID else League(LEAGUE_ID, season, **login)
        except Exception as exc:
            notes.append(f"{season}: not available ({type(exc).__name__})")
            continue
        owner = {}
        for team in league.teams:
            key = min(elc._owner_ids(team), default=f"team {team.team_id}")
            owner[team.team_id] = key
            names.setdefault(key, team.team_name.strip())       # newest season's name wins
        try:
            position = {p["id"]: ESPN_POSITIONS.get(p.get("defaultPositionId"))
                        for p in league.espn_request.get_pro_players()}
        except Exception:
            position = {}
        season_picks = draft_rows(league, season, owner, position)
        season_moves, failed = transaction_rows(league, season, owner, position)
        picks += season_picks
        moves += season_moves
        notes.append(f"{season}: {len(season_picks)} draft picks, {len(season_moves)} player moves"
                     + (f", {failed} weeks of moves could not be read" if failed else ""))
    picks, moves = pd.DataFrame(picks), pd.DataFrame(moves)
    for frame in (picks, moves):
        for col in ("manager", "from_manager", "to_manager"):
            if col in frame:
                frame[col] = frame[col].map(lambda k: names.get(k, k))
    return picks, moves, notes


def draft_rows(league, season, owner, position):
    teams = max(len(league.teams), 1)
    return [{"season": season, "manager": owner.get(getattr(p.team, "team_id", None)),
             "espn_id": p.playerId, "player": p.playerName, "position": position.get(p.playerId),
             "pick": (p.round_num - 1) * teams + p.round_pick, "bid": p.bid_amount or 0,
             "keeper": bool(p.keeper_status)}
            for p in league.draft if p.round_num]


def transaction_rows(league, season, owner, position):
    """One row per player who changed teams (waiver, free agent or trade)."""
    raw, failed = {}, 0
    last_week = int(getattr(league, "current_week", 0) or 17)
    for week in range(1, last_week + 1):
        try:
            data = league.espn_request.league_get(params={"view": "mTransactions2", "scoringPeriodId": week})
        except Exception:
            failed += 1
            continue
        for t in data.get("transactions") or []:
            raw.setdefault(t.get("id"), {"scoringPeriodId": week, **t})

    rows, traded = [], set()
    for t in raw.values():
        kind = str(t.get("type"))
        if t.get("status") != "EXECUTED" or kind in SKIP_TYPES:
            continue
        # An accepted trade can point back at the proposal that lists the players
        items = t.get("items") or (raw.get(t.get("relatedTransactionId")) or {}).get("items") or []
        for item in items:
            if item.get("type") not in ("ADD", "TRADE"):
                continue
            pid = item.get("playerId")
            move = (pid, item.get("fromTeamId"), item.get("toTeamId"))
            if item["type"] == "TRADE":
                if move in traded:           # accept and league approval both list the same players
                    continue
                traded.add(move)
            rows.append({"season": season, "week": t["scoringPeriodId"], "id": t.get("id"),
                         "kind": "trade" if item["type"] == "TRADE" else "add",
                         "espn_id": pid, "player": league.player_map.get(pid, str(pid)),
                         "position": position.get(pid), "bid": t.get("bidAmount") or 0,
                         "from_manager": owner.get(item.get("fromTeamId")),
                         "to_manager": owner.get(item.get("toTeamId"))})
    return rows, failed


# --------------------------------------------------------------------------
# Scoring the managers
# --------------------------------------------------------------------------
def attach_ranks(frame, ranks, list_name):
    """Add each player's consensus pick / positional rank (D/ST have no ESPN id in the lists)."""
    r = ranks[(ranks["list"] == list_name) & ranks["espn_id"].notna()]
    r = r.drop_duplicates(["season", "espn_id"])[["season", "espn_id", "pos", "pick", "pos_rank"]]
    out = frame.merge(r.rename(columns={"pick": "list_pick"}), on=["season", "espn_id"], how="left")
    # ESPN's active-player list misses retired players in old seasons
    out["position"] = out["position"].where(out["position"].notna(), out.pop("pos"))
    return out


def list_the_room_followed(picks, ranks):
    """Which consensus list explains the league's real draft order better."""
    fit = {}
    for name in pv.LISTS:
        p = attach_ranks(picks, ranks, name).dropna(subset=["list_pick"])
        if len(p) >= 20:
            fit[name] = float(np.abs(np.log2(p["list_pick"]) - np.log2(p["pick"])).mean())
    return (min(fit, key=fit.get) if fit else "1QB"), fit


def draft_leans(picks, ranks, list_name):
    """How much each manager pays up for each position, from every choice they made on draft day.

    A pick is a choice among everyone still on the board, so passing on a
    position counts as evidence too. Each available player's appeal is
        -log2(list pick) + room[pos] + manager[pos] - need[pos, already drafted there]
    and the pick follows a softmax over the board. manager[pos] is `lean`:
    +1 means they treat a pick-20 player at that position like a pick-10 one.
    Leans are pulled toward 0 (PRIOR_SD), and `sd` is how uncertain each one is.
    """
    p = attach_ranks(picks, ranks, list_name).sort_values(["season", "pick"])
    if (p["bid"] > 0).mean() > 0.5:
        raise SystemExit("This looks like an auction draft; the draft model only reads snake drafts")
    managers = sorted(p["manager"].dropna().unique())
    m_index = {m: i for i, m in enumerate(managers)}
    n_pos, board_rows, held_rows, logs, who, chosen = len(pv.SKILL), [], [], [], [], []
    for season, draft in p.groupby("season"):
        board = ranks[(ranks["list"] == list_name) & (ranks["season"] == season) & ranks["pos"].isin(pv.SKILL)
                      & ranks["espn_id"].notna()].drop_duplicates("espn_id").sort_values("pick")
        ids, log_pick = board["espn_id"].to_numpy(), np.log2(board["pick"].to_numpy(float))
        pos = board["pos"].map(pv.SKILL.index).to_numpy()
        free, held = np.ones(len(board), bool), np.zeros((len(managers), n_pos))
        for r in draft.itertuples():
            spot = np.flatnonzero(ids == r.espn_id)
            i = m_index.get(r.manager)
            if len(spot) and i is not None and not r.keeper:
                options = np.flatnonzero(free)[:BOARD]
                if spot[0] in options:
                    pad = BOARD - len(options)
                    board_rows.append(np.pad(pos[options], (0, pad)))
                    logs.append(np.pad(log_pick[options], (0, pad), constant_values=99.0))
                    held_rows.append(held[i].copy())
                    who.append(i)
                    chosen.append(int(np.flatnonzero(options == spot[0])[0]))
            if len(spot):
                free[spot[0]] = False
                if i is not None:
                    held[i, pos[spot[0]]] += 1
    pos, logs, who, chosen = np.array(board_rows), np.array(logs), np.array(who), np.array(chosen)
    # One cell per position and how many of it the manager already has (0, 1, ... MAX_HELD or more)
    held = np.take_along_axis(np.array(held_rows), pos, axis=1).astype(int).clip(max=MAX_HELD)
    cell, n_cell = pos * (MAX_HELD + 1) + held, n_pos * (MAX_HELD + 1)
    rows, n_man = np.arange(len(who)), len(managers)

    def unpack(theta):
        return (np.exp(theta[0]), theta[1:1 + n_pos], theta[1 + n_pos:1 + n_pos + n_cell],
                theta[1 + n_pos + n_cell:].reshape(n_man, n_pos))

    def by_position(weights):
        return np.stack([(weights * (pos == k)).sum(axis=1) for k in range(n_pos)], axis=1)

    def loss(theta):
        scale, room, need, lean = unpack(theta)
        appeal = -logs + room[pos] + lean[who[:, None], pos] - need[cell]
        u = scale * appeal
        u -= u.max(axis=1, keepdims=True)
        prob = np.exp(u)
        prob /= prob.sum(axis=1, keepdims=True)
        miss = -prob
        miss[rows, chosen] += 1.0                      # chosen minus expected
        g_pos = scale * by_position(miss)
        g_lean = np.zeros((n_man, n_pos))
        np.add.at(g_lean, who, g_pos)
        grad = np.concatenate([[scale * (miss * appeal).sum()], g_pos.sum(axis=0),
                               -scale * np.bincount(cell.ravel(), miss.ravel(), n_cell), g_lean.ravel()])
        prior = np.concatenate([[0.0], room / ROOM_SD ** 2, need / ROOM_SD ** 2, lean.ravel() / PRIOR_SD ** 2])
        value = -np.log(prob[rows, chosen] + 1e-300).sum()
        value += 0.5 * ((room ** 2).sum() + (need ** 2).sum()) / ROOM_SD ** 2 + 0.5 * (lean ** 2).sum() / PRIOR_SD ** 2
        return value, prior - grad

    start = np.concatenate([[np.log(3.0)], np.zeros(n_pos + n_cell + n_man * n_pos)])
    theta = minimize(loss, start, jac=True, method="L-BFGS-B").x
    scale, room, need, lean = unpack(theta)
    u = scale * (-logs + room[pos] + lean[who[:, None], pos] - need[cell])
    prob = np.exp(u - u.max(axis=1, keepdims=True))
    share = by_position(prob / prob.sum(axis=1, keepdims=True))
    out = []
    for i, manager in enumerate(managers):
        s, taken = share[who == i], pos[rows, chosen][who == i]
        info = scale ** 2 * (np.diag(s.sum(axis=0)) - s.T @ s) + np.eye(n_pos) / PRIOR_SD ** 2
        sd = np.sqrt(np.diag(np.linalg.inv(info)))
        out += [{"manager": manager, "position": name, "picks": int((taken == k).sum()), "lean": lean[i, k],
                 "sd": sd[k], "room": room[k] - room.mean()} for k, name in enumerate(pv.SKILL)]
    return pd.DataFrame(out).round(2)


def waiver_shares(moves):
    adds = moves[(moves["kind"] == "add") & moves["position"].notna()] if len(moves) else moves
    if adds.empty:
        return pd.DataFrame()
    out = adds.groupby(["to_manager", "position"]).agg(adds=("espn_id", "size"), spent=("bid", "sum")).reset_index()
    total = out.groupby("to_manager")[["adds", "spent"]].transform("sum")
    out["add_share"] = out["adds"] / total["adds"]
    out["spend_share"] = np.where(total["spent"] > 0, out["spent"] / total["spent"].replace(0, np.nan), np.nan)
    league = out.groupby("position")["adds"].sum() / out["adds"].sum()
    out["league_add_share"] = out["position"].map(league)
    return out.rename(columns={"to_manager": "manager"}).round(2)


def trade_log(moves, ranks, curves):
    """Each completed trade, with preseason-rank value on both sides."""
    trades = moves[moves["kind"] == "trade"] if len(moves) else moves
    if trades.empty:
        return pd.DataFrame()
    t = attach_ranks(trades, ranks, "1QB")

    def worth(row):
        if row["position"] not in curves or pd.isna(row["pos_rank"]):
            return 0.0
        return float(curves[row["position"]].iloc[int(min(row["pos_rank"], len(curves))) - 1])

    t["value"] = t.apply(worth, axis=1)
    t["label"] = t["player"] + " (" + t["position"].fillna("?") + ")"
    rows = []
    for (season, week, trade_id), g in t.groupby(["season", "week", "id"]):
        for manager in sorted(set(g["to_manager"].dropna()) | set(g["from_manager"].dropna())):
            got, sent = g[g["to_manager"] == manager], g[g["from_manager"] == manager]
            rows.append({"season": season, "week": week, "manager": manager,
                         "got": ", ".join(got["label"]), "sent": ", ".join(sent["label"]),
                         "preseason_value_got": round(got["value"].sum(), 1),
                         "preseason_value_sent": round(sent["value"].sum(), 1)})
    return pd.DataFrame(rows)


def targets(leans, me=None):
    """Who to sell each position to, and who to buy it from."""
    others = leans[leans["manager"] != me]
    rows = []
    for pos, g in others.groupby("position"):
        for action, side in (("sell to", g[g["lean"] >= CONFIDENCE * g["sd"]].nlargest(3, "lean")),
                             ("buy from", g[g["lean"] <= -CONFIDENCE * g["sd"]].nsmallest(3, "lean"))):
            rows += [{"position": pos, "action": action, "manager": r.manager, "lean": r.lean, "picks": r.picks}
                     for r in side.itertuples()]
    return pd.DataFrame(rows, columns=["position", "action", "manager", "lean", "picks"])


def my_team_name():
    try:
        import espn_league_config as elc
        return elc.find_my_team(elc.fetch_league()).team_name.strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Position habits of every manager in your league")
    parser.add_argument("--list", choices=sorted(pv.LISTS), help="price list to compare with (default: best fit)")
    args = parser.parse_args()
    curves_path = os.path.join(OUTPUT_DIR, "position_curves.csv")
    if not os.path.exists(curves_path):
        raise SystemExit("Run `python -m trade.position_value` first")
    curves = pd.read_csv(curves_path, index_col="pos_rank")

    print("Reading league history from ESPN...")
    picks, moves, notes = fetch_history()
    print("  " + "\n  ".join(notes))
    if picks.empty:
        raise SystemExit("ESPN returned no draft for this league")
    ranks = pv.load_preseason_ranks(pv.kickoff_dates(sorted(picks["season"].unique())))
    best, fit = list_the_room_followed(picks, ranks)
    chosen = args.list or best
    print("\nAverage distance from each price list (lower = the room drafted more like it): "
          + ", ".join(f"{k} {v:.2f}" for k, v in fit.items()))
    print(f"Comparing with the {chosen} list")

    leans, waivers = draft_leans(picks, ranks, chosen), waiver_shares(moves)
    trades, plan = trade_log(moves, ranks, curves), targets(leans, my_team_name())
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, table in (("draft", leans), ("waivers", waivers), ("trades", trades), ("targets", plan)):
        table.to_csv(os.path.join(OUTPUT_DIR, f"manager_{name}.csv"), index=False)
    print("\nWhole room vs. the list (+ = position goes early here)")
    print(leans.drop_duplicates("position").set_index("position")["room"].to_string())
    print("\nEach manager's lean vs. the rest of the room (+ = pays up)")
    print(leans.pivot(index="manager", columns="position", values="lean").fillna(0).to_string())
    if picks["season"].nunique() == 1:
        print("\nOnly one draft to go on: in simulated drafts about 1 in 7 leans this size was pure chance,")
        print("and only half of the managers who really paid double for QBs were caught.")
    print("\nWho to approach")
    print(plan.to_string(index=False) if len(plan) else "Nobody leans far enough to act on yet")
    print(f"\n{len(trades) // 2} completed trades found")
    if len(trades):
        print(trades.to_string(index=False))


if __name__ == "__main__":
    main()
