# GENERATED COPY of trade/engine.py: edit the original, then run export_web_data.py
"""
Trade evaluation engine
=======================

Everything here works on two plain tables, so it can be reused as-is by the
Streamlit app today and by a web API later:

  ros_weekly.csv       one row per player-week of rest-of-season projections
  league_snapshot.json lineup slots, roster size, playoff weeks, teams

How a trade is scored, for BOTH teams:

  1. Lineup impact (the main number). For every remaining week we build each
     team's best possible starting lineup before and after the trade, and
     sum the starters' projected points. A WR you'd never start adds ~0,
     even if his raw ROS total is big; filling a bye-week hole adds a lot.
  2. Roster spots. If a team receives more players than it sends, it drops
     whoever hurts its lineup least; if it receives fewer, it picks up the
     best available free agent. Both are included in the lineup numbers.
  3. Positional scarcity. Each position's replacement level is the best
     free agent there. Value over replacement (VOR) = a player's ROS points
     minus that. Positions where starters are far above replacement (usually
     RB/TE) make those players worth more in a trade.
  4. Free agents. Before and after the trade, each team is allowed its best
     waiver swaps, so a trade isn't credited with a pickup the team could
     make anyway.
  5. Fairness. Total VOR sent vs received tells you whether the other
     manager is likely to see it as fair, separate from whether it helps you.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from trade.lineup import best_lineup, eligibility_matrix, starting_slots
from trade.market import market_balance

MIN_MEANINGFUL_GAIN = 1.0     # ROS lineup points; smaller changes count as "about even"


class LeagueModel:
    def __init__(self, weekly, snapshot=None, playoff_weight=1.0, weeks=None, assume_waivers=True):
        self.assume_waivers = assume_waivers
        snapshot = snapshot or {}
        self.snapshot = snapshot
        weekly = weekly.copy()
        if weeks is not None:
            weekly = weekly[weekly["week"].isin(list(weeks))]
        weekly["pid"] = np.where(pd.to_numeric(weekly["espn_id"], errors="coerce").notna()
                                 & (pd.to_numeric(weekly["espn_id"], errors="coerce") != -1),
                                 pd.to_numeric(weekly["espn_id"], errors="coerce").fillna(0).astype("int64").astype(str),
                                 weekly["name"].astype(str) + "|" + weekly["position"].astype(str))
        self.weeks = sorted(int(w) for w in weekly["week"].unique())
        playoff_weeks = {int(w) for w in snapshot.get("playoff_weeks", [])}
        if "is_playoff" in weekly:
            playoff_weeks |= {int(w) for w in weekly.loc[weekly["is_playoff"].astype(bool), "week"].unique()}
        self.playoff_weeks = sorted(w for w in playoff_weeks if w in self.weeks)
        self.weights = np.array([playoff_weight if w in playoff_weeks else 1.0 for w in self.weeks])

        info_cols = ["pid", "espn_id", "name", "position", "fantasy_team_id", "fantasy_team",
                     "nfl_team", "eligible_slots", "injury_status"]
        info = weekly.sort_values("week").groupby("pid", sort=False)[
            [c for c in info_cols if c != "pid" and c in weekly]].first()
        pts = weekly.pivot_table(index="pid", columns="week", values="points", aggfunc="first")
        pts = pts.reindex(columns=self.weeks).fillna(0.0)
        self.info = info.loc[pts.index].copy()
        self.info["fantasy_team_id"] = self.info["fantasy_team_id"].fillna(0).astype(int)
        self.points = {pid: row.to_numpy(dtype=float) for pid, row in pts.iterrows()}
        opp = weekly.pivot_table(index="pid", columns="week", values="opponent_team", aggfunc="first")
        self.opponents = opp.reindex(index=pts.index, columns=self.weeks).fillna("").astype(str)
        self.info["ros_points"] = [float(self.points[p] @ self.weights) for p in self.info.index]
        self.ros = self.info["ros_points"].to_dict()
        self.pos = self.info["position"].to_dict()

        self.slots = starting_slots(snapshot.get("slot_counts"))
        elig = eligibility_matrix(self.info["position"].tolist(),
                                  self.info["eligible_slots"].fillna("").tolist(), self.slots)
        self.elig = {pid: elig[i] for i, pid in enumerate(self.info.index)}

        self.team_names = {int(t["team_id"]): t["name"] for t in snapshot.get("teams", [])}
        for tid, name in self.info.groupby("fantasy_team_id")["fantasy_team"].first().items():
            self.team_names.setdefault(int(tid), name)
        self.team_names.pop(0, None)
        self.rosters = {tid: list(self.info.index[self.info["fantasy_team_id"] == tid])
                        for tid in self.team_names}
        self.free_agents = list(self.info.index[self.info["fantasy_team_id"] == 0])
        self.my_team_id = snapshot.get("my_team_id")

        # Roster limit: league roster size (IR slots don't count), never below current size
        self.ir_players = set(self.info.index[self.info["injury_status"].astype(str).str.upper()
                                              .isin(["IR", "INJURY_RESERVE"])])
        league_size = int(snapshot.get("roster_size") or 0)
        self.roster_limit = {}
        for tid, ids in self.rosters.items():
            active = len([p for p in ids if p not in self.ir_players])
            self.roster_limit[tid] = max(league_size, active) if league_size else active
        self._cache = {}
        self._compute_scarcity()
        self.market = None          # optional {pid: market value}, see trade/market.py

    # ------------------------------------------------------------------ core
    def lineup_value(self, ids):
        """(weighted ROS starter points, weekly starter points) for a set of players."""
        key = frozenset(ids)
        if key in self._cache:
            return self._cache[key]
        ids = list(ids)
        if not ids:
            result = (0.0, np.zeros(len(self.weeks)))
        else:
            pts = np.vstack([self.points[p] for p in ids])
            elig = np.vstack([self.elig[p] for p in ids])
            weekly = np.array([best_lineup(pts[:, w], elig)[0] for w in range(len(self.weeks))])
            result = (float(weekly @ self.weights), weekly)
        self._cache[key] = result
        return result

    def lineups_by_week(self, ids):
        """DataFrame of who starts in which slot each week."""
        ids = list(ids)
        rows = []
        if not ids:
            return pd.DataFrame()
        pts = np.vstack([self.points[p] for p in ids])
        elig = np.vstack([self.elig[p] for p in ids])
        for w, week in enumerate(self.weeks):
            _, assignment = best_lineup(pts[:, w], elig)
            for r, s in assignment.items():
                rows.append({"week": week, "slot": self.slots[s], "slot_index": s, "pid": ids[r],
                             "name": self.info.at[ids[r], "name"], "points": pts[r, w]})
        return pd.DataFrame(rows)

    def player_weeks(self, pids):
        """Week-by-week points (and opponents) for some players."""
        pids = [p for p in pids if p in self.points]
        table = pd.DataFrame([self.points[p] for p in pids], index=pids,
                             columns=[f"wk {w}" for w in self.weeks]).round(1)
        table.insert(0, "team", self.info.loc[pids, "fantasy_team"].values)
        table.insert(0, "position", self.info.loc[pids, "position"].values)
        table.insert(0, "name", self.info.loc[pids, "name"].values)
        table["ROS"] = [round(self.ros[p], 1) for p in pids]
        return table.reset_index(drop=True), self.opponents.loc[pids]

    def team_value(self, team_id):
        return self.lineup_value(self.rosters[team_id])

    # -------------------------------------------------------- roster balance
    def _active_count(self, ids):
        return len([p for p in ids if p not in self.ir_players])

    def balance_roster(self, ids, limit, protected=(), taken=(), max_drop_candidates=5, fa_per_position=2):
        """Drop the least useful players / add the best free agents to hit the roster limit."""
        ids = list(ids)
        dropped, added = [], []
        protected = set(protected)
        while self._active_count(ids) > limit:
            candidates = [p for p in ids if p not in protected and p not in self.ir_players]
            candidates = sorted(candidates, key=lambda p: self.ros[p])[:max_drop_candidates]
            if not candidates:
                break
            best = max(candidates, key=lambda p: self.lineup_value([q for q in ids if q != p])[0])
            ids.remove(best)
            dropped.append(best)
        taken = set(taken) | set(ids)
        while self._active_count(ids) < limit:
            pool = [p for p in self.free_agents if p not in taken]
            if not pool:
                break
            # best two free agents at each position by ROS points
            fa = self._top_free_agents(pool, fa_per_position)
            best = max(fa, key=lambda p: (round(self.lineup_value(ids + [p])[0], 1), self.vor.get(p, 0)))
            ids.append(best)
            added.append(best)
            taken.add(best)
        return ids, dropped, added

    def improve_with_waivers(self, ids, protected=(), taken=(), max_moves=2, fa_per_position=1, drop_candidates=3):
        """Best free-agent swaps (drop a low-value player for a better free agent).

        Applied before AND after a trade, so a trade only gets credit for what
        the other side couldn't already get off waivers.
        """
        ids = list(ids)
        protected, taken = set(protected), set(taken) | set(ids)
        swaps = []
        for _ in range(max_moves):
            current = self.lineup_value(ids)[0]
            pool = [p for p in self.free_agents if p not in taken]
            drops = sorted([p for p in ids if p not in protected and p not in self.ir_players],
                           key=lambda p: self.ros[p])[:drop_candidates]
            best, best_gain = None, 0.5
            for fa in self._top_free_agents(pool, fa_per_position):
                for drop in drops:
                    gain = self.lineup_value([q for q in ids if q != drop] + [fa])[0] - current
                    if gain > best_gain:
                        best, best_gain = (fa, drop), gain
            if best is None:
                break
            ids = [q for q in ids if q != best[1]] + [best[0]]
            taken.add(best[0])
            swaps.append(best)
        return ids, swaps

    def baseline(self, team_id):
        """Team's roster after its own best waiver moves (cached)."""
        key = ("baseline", team_id)
        if key not in self._cache:
            self._cache[key] = self.improve_with_waivers(self.rosters[team_id]) if self.assume_waivers \
                else (list(self.rosters[team_id]), [])
        return self._cache[key]

    def _top_free_agents(self, pool, per_position):
        by_pos = {}
        for p in sorted(pool, key=lambda q: self.ros[q], reverse=True):
            if len(by_pos.setdefault(self.pos[p], [])) < per_position:
                by_pos[self.pos[p]].append(p)
        return [p for group in by_pos.values() for p in group]

    # ----------------------------------------------------------- scarcity
    def _compute_scarcity(self):
        """Replacement level, starter line and value over replacement per position."""
        info = self.info
        # How many players at each position start league-wide in an average week
        starts = {}
        for tid, ids in self.rosters.items():
            lineups = self.lineups_by_week(ids)
            if lineups.empty:
                continue
            per_pos = lineups.merge(info[["position"]], left_on="pid", right_index=True)
            for position, n in per_pos.groupby("position").size().items():
                starts[position] = starts.get(position, 0) + n / max(len(self.weeks), 1)
        rows = []
        rostered = info[info["fantasy_team_id"] != 0]
        for position in sorted(info["position"].unique()):
            pos_all = info[info["position"] == position].sort_values("ros_points", ascending=False)
            pos_fa = pos_all[pos_all["fantasy_team_id"] == 0]
            n_start = int(round(starts.get(position, 0)))
            pos_rostered = rostered[rostered["position"] == position].sort_values("ros_points", ascending=False)
            if not pos_fa.empty:
                replacement = float(pos_fa["ros_points"].iloc[0])
            elif len(pos_all) > n_start:
                replacement = float(pos_all["ros_points"].iloc[n_start])
            else:
                replacement = 0.0
            starters = pos_rostered.head(max(n_start, 1))
            starter_line = float(starters["ros_points"].iloc[-1]) if not starters.empty else 0.0
            top_avg = float(starters["ros_points"].mean()) if not starters.empty else 0.0
            rows.append({
                "position": position,
                "league_starters": round(starts.get(position, 0), 1),
                "starter_line": round(starter_line, 1),
                "avg_starter": round(top_avg, 1),
                "replacement": round(replacement, 1),
                "starter_edge": round(top_avg - replacement, 1),
            })
        scarcity = pd.DataFrame(rows)
        if not scarcity.empty:
            spread = scarcity["starter_edge"].clip(lower=0)
            scarcity["scarcity_index"] = (spread / spread[spread > 0].mean()).round(2) if (spread > 0).any() else 1.0
        self.scarcity = scarcity
        repl = dict(zip(scarcity["position"], scarcity["replacement"])) if not scarcity.empty else {}
        self.info["vor"] = (self.info["ros_points"] - self.info["position"].map(repl).fillna(0)).round(1)
        self.vor = self.info["vor"].to_dict()

    # -------------------------------------------------------------- trades
    def player_table(self, ids):
        cols = ["name", "position", "nfl_team", "fantasy_team", "ros_points", "vor", "injury_status"]
        table = self.info.loc[list(ids), cols].copy()
        table["ros_points"] = table["ros_points"].round(1)
        return table.reset_index()

    def quick_deltas(self, team_a, team_b, a_sends, b_sends):
        """Just the two lineup changes (used by the trade finder; same math as evaluate)."""
        new_a = [p for p in self.rosters[team_a] if p not in a_sends] + list(b_sends)
        new_b = [p for p in self.rosters[team_b] if p not in b_sends] + list(a_sends)
        added_a = []
        if len(a_sends) != len(b_sends):
            new_a, _, added_a = self.balance_roster(new_a, self.roster_limit[team_a], protected=b_sends,
                                                    max_drop_candidates=3, fa_per_position=1)
            new_b, _, _ = self.balance_roster(new_b, self.roster_limit[team_b], protected=a_sends, taken=added_a,
                                              max_drop_candidates=3, fa_per_position=1)
        da = self.lineup_value(new_a)[0] - self.lineup_value(self.baseline(team_a)[0])[0]
        db = self.lineup_value(new_b)[0] - self.lineup_value(self.baseline(team_b)[0])[0]
        return da, db

    def evaluate(self, team_a, team_b, a_sends, b_sends, balance=True):
        """Score a trade for both teams. a_sends / b_sends are lists of pids."""
        team_a, team_b = int(team_a), int(team_b)
        a_sends, b_sends = list(a_sends), list(b_sends)
        base_a, waivers_before_a = self.baseline(team_a)
        base_b, waivers_before_b = self.baseline(team_b)
        before_a, weekly_before_a = self.lineup_value(base_a)
        before_b, weekly_before_b = self.lineup_value(base_b)
        new_a = [p for p in self.rosters[team_a] if p not in a_sends] + b_sends
        new_b = [p for p in self.rosters[team_b] if p not in b_sends] + a_sends
        dropped_a = added_a = dropped_b = added_b = []
        if balance:
            new_a, dropped_a, added_a = self.balance_roster(new_a, self.roster_limit[team_a], protected=b_sends)
            new_b, dropped_b, added_b = self.balance_roster(new_b, self.roster_limit[team_b], protected=a_sends,
                                                            taken=added_a)
        swaps_a = swaps_b = []
        if balance and self.assume_waivers:
            new_a, swaps_a = self.improve_with_waivers(new_a, protected=b_sends, taken=added_b)
            new_b, swaps_b = self.improve_with_waivers(new_b, protected=a_sends,
                                                       taken=set(added_a) | {s[0] for s in swaps_a})
        after_a, weekly_after_a = self.lineup_value(new_a)
        after_b, weekly_after_b = self.lineup_value(new_b)
        vor_a_sends = float(self.info.loc[a_sends, "vor"].sum()) if a_sends else 0.0
        vor_b_sends = float(self.info.loc[b_sends, "vor"].sum()) if b_sends else 0.0

        def side(tid, before, after, wb, wa, sends, gets, dropped, added, new_ids, swaps_before, swaps_after):
            return {
                "team_id": tid, "team": self.team_names.get(tid, str(tid)),
                "before": round(before, 1), "after": round(after, 1), "delta": round(after - before, 1),
                "weekly_before": np.round(wb, 1).tolist(), "weekly_after": np.round(wa, 1).tolist(),
                "sends": sends, "gets": gets, "dropped": dropped, "added": added,
                "roster_after": new_ids,
                "waivers_without_trade": swaps_before, "waivers_with_trade": swaps_after,
                "vor_sent": round(float(self.info.loc[sends, "vor"].sum()) if sends else 0.0, 1),
                "vor_received": round(float(self.info.loc[gets, "vor"].sum()) if gets else 0.0, 1),
                "depth_change": self.depth_change(self.baseline(tid)[0], new_ids),
            }

        result = {
            "weeks": self.weeks,
            "playoff_weeks": self.playoff_weeks,
            "a": side(team_a, before_a, after_a, weekly_before_a, weekly_after_a, a_sends, b_sends,
                      dropped_a, added_a, new_a, waivers_before_a, swaps_a),
            "b": side(team_b, before_b, after_b, weekly_before_b, weekly_after_b, b_sends, a_sends,
                      dropped_b, added_b, new_b, waivers_before_b, swaps_b),
            "vor_balance": round(vor_b_sends - vor_a_sends, 1),
        }
        result["verdict"] = self.verdict(result)
        return result

    def depth_change(self, before_ids, after_ids):
        """Startable players per position (ROS points at or above that position's starter line)."""
        line = dict(zip(self.scarcity["position"], self.scarcity["starter_line"]))
        out = {}
        for position in ("QB", "RB", "WR", "TE"):
            def count(ids):
                return int(sum(1 for p in ids if self.pos[p] == position
                               and self.ros[p] >= line.get(position, np.inf)))
            b, a = count(before_ids), count(after_ids)
            if a != b:
                out[position] = (b, a)
        return out

    @staticmethod
    def verdict(result):
        a, b = result["a"], result["b"]
        da, db = a["delta"], b["delta"]
        good_a, good_b = da >= MIN_MEANINGFUL_GAIN, db >= MIN_MEANINGFUL_GAIN
        bad_a, bad_b = da <= -MIN_MEANINGFUL_GAIN, db <= -MIN_MEANINGFUL_GAIN
        if good_a and good_b:
            headline = "Win-win: both starting lineups get better"
        elif good_a and not bad_b:
            headline = f"Helps {a['team']}, about even for {b['team']}"
        elif good_a and bad_b:
            headline = f"Helps {a['team']}, hurts {b['team']}: a tough sell"
        elif bad_a and good_b:
            headline = f"Hurts {a['team']}, helps {b['team']}: don't do it"
        elif bad_a:
            headline = "Hurts both lineups"
        else:
            headline = "About even for both lineups"
        balance = result["vor_balance"]
        if abs(balance) < 10:
            fair = "Value is about even on paper."
        elif balance > 0:
            fair = f"{a['team']} receives {balance:.0f} more points over replacement than it sends."
        else:
            fair = f"{a['team']} sends {-balance:.0f} more points over replacement than it receives."
        return {"headline": headline, "fairness": fair}

    def find_trades(self, my_team, partner=None, top_n=6, max_size=2, min_my_gain=MIN_MEANINGFUL_GAIN,
                    their_tolerance=0.0, include_k_dst=False, progress=None,
                    max_overpay=0.15, max_giveaway=0.4, per_partner=None, per_player=None):
        """Search 1-for-1, 2-for-1, 1-for-2 (and 2-for-2) trades that raise my lineup.

        Keeps trades where my ROS lineup gain >= min_my_gain and the partner's
        change >= -their_tolerance. Sorted by the smaller of the two gains first
        (the trades most likely to be accepted), then by my gain.

        With self.market set (trade/market.py), also drops trades where the
        partner gives up more than `max_overpay` (share) of market value: trades
        the lineup math likes but the other manager would see as a ripoff. It
        also drops trades where you give up more than `max_giveaway` of yours,
        since you could ask for more in return.
        per_partner / per_player cap how often one partner or one player you
        would get shows up, so the list covers more of the league.
        """
        my_team = int(my_team)
        partners = [int(partner)] if partner is not None else [t for t in self.rosters if t != my_team]

        def candidates(tid):
            ids = [p for p in self.rosters[tid] if self.ros[p] > 0]
            if not include_k_dst:
                ids = [p for p in ids if self.pos[p] not in ("K", "D/ST")]
            return sorted(ids, key=lambda p: self.vor[p], reverse=True)[:top_n]

        mine = candidates(my_team)
        rows = []
        for i, tid in enumerate(partners):
            if progress:
                progress(i, len(partners), self.team_names.get(tid, str(tid)))
            theirs = candidates(tid)
            shapes = [(1, 1)]
            if max_size >= 2:
                shapes += [(2, 1), (1, 2), (2, 2)]
            for n_send, n_get in shapes:
                for send in combinations(mine, n_send):
                    for get in combinations(theirs, n_get):
                        da, db = self.quick_deltas(my_team, tid, send, get)
                        if da < min_my_gain - 8 or db < -their_tolerance - 8:   # loose pre-filter
                            continue
                        res = self.evaluate(my_team, tid, list(send), list(get))
                        da, db = res["a"]["delta"], res["b"]["delta"]
                        if da < min_my_gain or db < -their_tolerance:
                            continue
                        market = {}
                        if self.market:
                            their_view = market_balance(self.market, gets=send, sends=get)
                            your_view = market_balance(self.market, gets=get, sends=send)
                            if their_view < -max_overpay or your_view < -max_giveaway:
                                continue
                            market = {"their_market_view": round(their_view, 3),
                                      "your_market_view": round(your_view, 3)}
                        rows.append({
                            "partner": self.team_names.get(tid, str(tid)),
                            "partner_id": tid,
                            "you_send": ", ".join(self.info.loc[list(send), "name"]),
                            "you_get": ", ".join(self.info.loc[list(get), "name"]),
                            "your_gain": da,
                            "their_gain": db,
                            "vor_balance": res["vor_balance"],
                            "you_drop": ", ".join(self.info.loc[res["a"]["dropped"], "name"]) if res["a"]["dropped"] else "",
                            "you_add": ", ".join(self.info.loc[res["a"]["added"], "name"]) if res["a"]["added"] else "",
                            "send_ids": list(send), "get_ids": list(get),
                            **market,
                        })
        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out["mutual"] = out[["your_gain", "their_gain"]].min(axis=1)
        out = out.sort_values(["mutual", "your_gain"], ascending=False).reset_index(drop=True)
        if per_partner or per_player:
            keep, partners, players = [], {}, {}
            for i, row in out.iterrows():
                if per_partner and partners.get(row["partner_id"], 0) >= per_partner:
                    continue
                if per_player and any(players.get(p, 0) >= per_player for p in row["get_ids"] + row["send_ids"]):
                    continue
                keep.append(i)
                partners[row["partner_id"]] = partners.get(row["partner_id"], 0) + 1
                for p in row["get_ids"] + row["send_ids"]:
                    players[p] = players.get(p, 0) + 1
            out = out.loc[keep].reset_index(drop=True)
        return out

    def power_rankings(self):
        rows = []
        for tid in self.rosters:
            ids = self.rosters[tid]
            total, weekly = self.lineup_value(ids)
            rows.append({"team_id": tid, "team": self.team_names[tid], "ros_lineup_points": round(total, 1),
                         "per_week": round(total / max(self.weights.sum(), 1), 1),
                         "playoff_points": round(float(sum(weekly[i] for i, w in enumerate(self.weeks)
                                                            if w in self.playoff_weeks)), 1)})
        table = pd.DataFrame(rows).sort_values("ros_lineup_points", ascending=False).reset_index(drop=True)
        table.insert(0, "rank", range(1, len(table) + 1))
        return table

    def find_pid(self, name, team_id=None):
        hits = self.info[self.info["name"].str.casefold() == str(name).casefold()]
        if team_id is not None:
            hits = hits[hits["fantasy_team_id"] == int(team_id)]
        if hits.empty:
            raise KeyError(f"No player named {name!r}")
        return hits.index[0]
