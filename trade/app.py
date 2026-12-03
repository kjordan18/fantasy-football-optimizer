"""
Trade simulator (local web page)
================================

    streamlit run trade/app.py

Opens in your browser at http://localhost:8501. Reads the files written by
step 12 of run_all.py (or `python -m trade.ros`): trade/output/ros_weekly.csv
and trade/output/league_snapshot.json. Nothing is sent anywhere.
"""

import os
import subprocess
import sys
from datetime import datetime

import pandas as pd
import streamlit as st

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from trade import league_data, ros  # noqa: E402
from trade.engine import LeagueModel  # noqa: E402
from trade.lineup import SLOT_LABELS  # noqa: E402

st.set_page_config(page_title="Trade simulator", page_icon="🏈", layout="wide")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0


@st.cache_resource(show_spinner="Building lineups for every team ...")
def load_model(weekly_mtime, snapshot_mtime, playoff_weight, weeks_key):
    weekly = ros.load_ros()
    snapshot, _ = league_data.load_snapshot()
    weeks = None if weeks_key == "all" else [int(w) for w in weeks_key.split(",")]
    return LeagueModel(weekly, snapshot, playoff_weight=playoff_weight, weeks=weeks)


def run_module(args, label):
    with st.spinner(label):
        proc = subprocess.run([sys.executable, "-m", *args], cwd=PROJECT_DIR,
                              capture_output=True, text=True)
    if proc.returncode == 0:
        st.success("Done. Reloading ...")
        st.cache_resource.clear()
        st.rerun()
    else:
        st.error(f"{label} failed")
        st.code((proc.stdout or "")[-3000:] + "\n" + (proc.stderr or "")[-3000:])


if not os.path.exists(ros.WEEKLY_PATH) or not os.path.exists(league_data.SNAPSHOT_PATH):
    st.title("Trade simulator")
    st.warning("No rest-of-season projections yet. Run step 12 of run_all.py "
               "(`python run_all.py`), or click below.")
    if st.button("Pull league + build ROS projections now (about a minute)"):
        run_module(["trade.ros", "--refresh-league"], "Building ROS projections")
    st.stop()

weekly_all = ros.load_ros()
all_weeks = sorted(int(w) for w in weekly_all["week"].unique())
snapshot, _ = league_data.load_snapshot()
playoff_weeks = [w for w in snapshot.get("playoff_weeks", []) if w in all_weeks]

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    playoff_weight = st.slider(
        "Playoff week weight", 1.0, 3.0, 1.0, 0.25,
        help="How much more a point in a fantasy playoff week counts than a regular-season point. "
             "Raise it if you're safely in the playoffs.")
    week_range = st.select_slider("Weeks to count", options=all_weeks,
                                  value=(all_weeks[0], all_weeks[-1]))
    weeks = [w for w in all_weeks if week_range[0] <= w <= week_range[1]]
    weeks_key = "all" if weeks == all_weeks else ",".join(map(str, weeks))
    model = load_model(_mtime(ros.WEEKLY_PATH), _mtime(league_data.SNAPSHOT_PATH), playoff_weight, weeks_key)

    team_ids = sorted(model.rosters, key=lambda t: model.team_names[t])
    default_team = model.my_team_id if model.my_team_id in team_ids else team_ids[0]
    my_team = st.selectbox("Your team", team_ids, index=team_ids.index(default_team),
                           format_func=lambda t: model.team_names[t])

    st.divider()
    built = datetime.fromtimestamp(_mtime(ros.WEEKLY_PATH))
    st.caption(f"Projections built {built:%a %b %d, %I:%M %p}  \n"
               f"Rosters pulled {snapshot.get('fetched_at', '?').replace('T', ' ')}  \n"
               f"Weeks {all_weeks[0]}-{all_weeks[-1]}"
               + (f", playoffs {playoff_weeks[0]}-{playoff_weeks[-1]}" if playoff_weeks else ""))
    if st.button("Re-pull rosters from ESPN", help="Picks up trades, adds and drops. Projections are reused."):
        run_module(["trade.ros", "--refresh-league"], "Pulling rosters and re-projecting")


def label(pid):
    i = model.info.loc[pid]
    note = f", {str(i['injury_status']).lower()}" if str(i["injury_status"]).upper() not in ("ACTIVE", "", "NAN", "NONE") else ""
    return f"{i['name']} ({i['position']}, {i['ros_points']:.0f} ROS, VOR {i['vor']:+.0f}{note})"


def weekly_frame(res):
    a, b = res["a"], res["b"]
    frame = pd.DataFrame({
        "week": [f"wk {w}" + (" (playoffs)" if w in res["playoff_weeks"] else "") for w in res["weeks"]],
        f"{a['team']} before": a["weekly_before"], f"{a['team']} after": a["weekly_after"],
        f"{b['team']} before": b["weekly_before"], f"{b['team']} after": b["weekly_after"],
    })
    frame[f"{a['team']} change"] = frame[f"{a['team']} after"] - frame[f"{a['team']} before"]
    frame[f"{b['team']} change"] = frame[f"{b['team']} after"] - frame[f"{b['team']} before"]
    return frame


def names(pids):
    return ", ".join(model.info.loc[list(pids), "name"]) if pids else "nobody"


tab_sim, tab_find, tab_ros, tab_league = st.tabs(
    ["Trade simulator", "Trade finder", "Rest-of-season rankings", "League + scarcity"])

# --------------------------------------------------------------------------
# Trade simulator
# --------------------------------------------------------------------------
with tab_sim:
    partners = [t for t in team_ids if t != my_team]
    preset = st.session_state.pop("preset", None)
    if preset:
        st.session_state["partner"] = preset["partner"]
        st.session_state["send"] = preset["send"]
        st.session_state["get"] = preset["get"]
    if st.session_state.get("partner") not in partners:
        st.session_state["partner"] = partners[0]
    partner = st.selectbox("Trade partner", partners, key="partner", format_func=lambda t: model.team_names[t])

    by_vor = lambda ids: sorted(ids, key=lambda p: model.vor[p], reverse=True)  # noqa: E731
    col1, col2 = st.columns(2)
    with col1:
        send_options = by_vor(model.rosters[my_team])
        st.session_state["send"] = [p for p in st.session_state.get("send", []) if p in send_options]
        send = st.multiselect(f"{model.team_names[my_team]} sends", send_options, key="send", format_func=label)
    with col2:
        get_options = by_vor(model.rosters[partner])
        st.session_state["get"] = [p for p in st.session_state.get("get", []) if p in get_options]
        get = st.multiselect(f"{model.team_names[partner]} sends", get_options, key="get", format_func=label)

    if not send and not get:
        st.info("Pick players on each side. Numbers are rest-of-season projected points "
                "and value over a free-agent replacement (VOR).")
    else:
        res = model.evaluate(my_team, partner, send, get)
        a, b = res["a"], res["b"]
        st.subheader(res["verdict"]["headline"])
        st.caption(res["verdict"]["fairness"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{a['team']} ROS starters", f"{a['after']:.1f}", f"{a['delta']:+.1f} pts")
        m2.metric(f"{b['team']} ROS starters", f"{b['after']:.1f}", f"{b['delta']:+.1f} pts")
        per_week = max(len(res["weeks"]), 1)
        m3.metric(f"{a['team']} per week", f"{a['after'] / per_week:.1f}", f"{a['delta'] / per_week:+.1f}")
        m4.metric("Value over replacement", f"{a['vor_received']:.0f} in / {a['vor_sent']:.0f} out",
                  f"{res['vor_balance']:+.0f}")

        moves = []
        for side in (a, b):
            if side["dropped"]:
                moves.append(f"**{side['team']}** has to drop {names(side['dropped'])} to make room.")
            if side["added"]:
                moves.append(f"**{side['team']}** picks up {names(side['added'])} with the open roster spot.")
            if side["waivers_with_trade"] != side["waivers_without_trade"] and side["waivers_with_trade"]:
                moves.append(f"**{side['team']}** would then pick up " + "; ".join(
                    f"{names([fa])} for {names([drop])}" for fa, drop in side["waivers_with_trade"]) + ".")
            for position, (before, after) in side["depth_change"].items():
                moves.append(f"**{side['team']}** goes from {before} to {after} startable {position}s.")
        if moves:
            st.markdown("\n".join(f"- {m}" for m in moves))
        st.caption("Before and after numbers assume each team also makes its best free-agent pickups, "
                   "so the trade only gets credit for what waivers can't give.")
        if playoff_weight != 1.0:
            st.caption(f"Playoff weeks count {playoff_weight:g}x in the totals above.")

        frame = weekly_frame(res)
        st.markdown("**Starting lineup points by week**")
        st.bar_chart(frame.set_index("week")[[f"{a['team']} change", f"{b['team']} change"]],
                     stack=False, height=240)
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in frame.columns if c != "week"})

        st.markdown("**Players in the deal, by week**")
        table, opponents = model.player_weeks(send + get)
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Opponents: " + "; ".join(
            f"{model.info.at[pid, 'name']}: " + ", ".join(f"wk {w} {o or '-'}" for w, o in row.items())
            for pid, row in opponents.iterrows()))

        with st.expander("Starting lineups before and after, one week"):
            week = st.selectbox("Week", model.weeks)
            w_idx = model.weeks.index(week)
            cols = st.columns(4)
            for col, (title, ids) in zip(cols, [
                (f"{a['team']} before", model.rosters[a["team_id"]]), (f"{a['team']} after", a["roster_after"]),
                (f"{b['team']} before", model.rosters[b["team_id"]]), (f"{b['team']} after", b["roster_after"])]):
                lu = model.lineups_by_week(ids)
                lu = lu[lu["week"] == week].sort_values("slot_index")
                lu["slot"] = lu["slot"].map(lambda s: SLOT_LABELS.get(s, s))
                col.markdown(f"**{title}**: {lu['points'].sum():.1f}")
                col.dataframe(lu[["slot", "name", "points"]].round(1), hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Trade finder
# --------------------------------------------------------------------------
with tab_find:
    st.markdown("Searches 1-for-1, 2-for-1, 1-for-2 and 2-for-2 trades between your top players "
                "and each team's top players (by value over replacement), and keeps the ones that "
                "raise your starting lineup without hurting theirs more than you allow.")
    c1, c2, c3, c4 = st.columns(4)
    f_partner = c1.selectbox("Partner", [None] + [t for t in team_ids if t != my_team],
                             format_func=lambda t: "Every team" if t is None else model.team_names[t])
    top_n = c2.slider("Players per side to consider", 3, 10, 6)
    min_gain = c3.number_input("Your minimum gain (ROS pts)", 0.0, 100.0, 3.0, 1.0)
    tolerance = c4.number_input("They can lose up to (pts)", 0.0, 100.0, 0.0, 1.0,
                                help="0 = only trades that don't lower their lineup (most likely to be accepted)")
    two = st.checkbox("Include 2-player sides", value=True)
    kdst = st.checkbox("Include kickers and D/ST", value=False)
    if st.button("Find trades", type="primary"):
        bar = st.progress(0.0, text="Searching ...")
        found = model.find_trades(my_team, partner=f_partner, top_n=top_n, max_size=2 if two else 1,
                                  min_my_gain=min_gain, their_tolerance=tolerance, include_k_dst=kdst,
                                  progress=lambda i, n, name: bar.progress(i / n, text=f"Checking {name} ..."))
        bar.empty()
        st.session_state["found"] = found
    found = st.session_state.get("found")
    if found is not None:
        if found.empty:
            st.info("No trades met those limits. Try a lower minimum gain or let them lose a few points.")
        else:
            show = found.drop(columns=["send_ids", "get_ids", "partner_id", "mutual"]).head(100)
            st.caption(f"{len(found)} trades found, sorted by the smaller of the two gains "
                       "(the ones most likely to be accepted come first).")
            event = st.dataframe(show, hide_index=True, width="stretch",
                                 on_select="rerun", selection_mode="single-row",
                                 column_config={"your_gain": st.column_config.NumberColumn(format="%+.1f"),
                                                "their_gain": st.column_config.NumberColumn(format="%+.1f"),
                                                "vor_balance": st.column_config.NumberColumn(format="%+.0f")})
            rows = event.selection.rows if event and hasattr(event, "selection") else []
            if rows:
                pick = found.iloc[rows[0]]
                if st.button(f"Open in the simulator: send {pick['you_send']}, get {pick['you_get']}"):
                    st.session_state["preset"] = {"partner": int(pick["partner_id"]),
                                                  "send": list(pick["send_ids"]), "get": list(pick["get_ids"])}
                    st.rerun()

# --------------------------------------------------------------------------
# ROS rankings
# --------------------------------------------------------------------------
with tab_ros:
    c1, c2 = st.columns(2)
    positions = c1.multiselect("Positions", ["QB", "RB", "WR", "TE", "K", "D/ST"], default=["QB", "RB", "WR", "TE"])
    owner = c2.selectbox("Players", ["Everyone", "My team", "Free agents", "Other teams"])
    table = model.info.copy()
    table = table[table["position"].isin(positions)]
    if owner == "My team":
        table = table[table["fantasy_team_id"] == my_team]
    elif owner == "Free agents":
        table = table[table["fantasy_team_id"] == 0]
    elif owner == "Other teams":
        table = table[~table["fantasy_team_id"].isin([0, my_team])]
    pts = pd.DataFrame({pid: model.points[pid] for pid in table.index}, index=[f"wk {w}" for w in model.weeks]).T
    table = table.join(pts)
    table["pos_rank"] = table.groupby("position")["ros_points"].rank(ascending=False, method="min")
    cols = ["name", "position", "nfl_team", "fantasy_team", "injury_status", "ros_points", "vor", "pos_rank"] + list(pts.columns)
    st.dataframe(table.sort_values("ros_points", ascending=False)[cols].round(1), hide_index=True,
                 width="stretch", height=600)

# --------------------------------------------------------------------------
# League
# --------------------------------------------------------------------------
with tab_league:
    st.markdown("**Rest-of-season power rankings** (best possible starting lineup every remaining week)")
    rank = model.power_rankings()
    rank["team"] = rank.apply(lambda r: r["team"] + ("  ← you" if r["team_id"] == my_team else ""), axis=1)
    st.dataframe(rank.drop(columns=["team_id"]), hide_index=True, width="stretch")
    st.markdown("**Positional scarcity**")
    st.caption("replacement = best free agent's ROS points. starter_edge = how far the average league starter "
               "is above that. A higher scarcity_index means a good player at that position is harder to replace, "
               "so he's worth more in a trade.")
    st.dataframe(model.scarcity, hide_index=True, width="stretch")
