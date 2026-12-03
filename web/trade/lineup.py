# GENERATED COPY of trade/lineup.py: edit the original, then run export_web_data.py
"""
Fast lineup math for rest-of-season (ROS) and trade evaluation.

Every team's value is the sum, over the remaining weeks, of the points its
best possible starting lineup would score that week. Byes, injuries and
depth are handled automatically because each week is optimized separately.

Slots come from your ESPN league (league.settings.position_slot_counts),
so a league with 3 WR, a superflex/OP or no kicker is scored correctly.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

# Used when the league snapshot isn't available (same slots weekly_projection_model uses)
DEFAULT_SLOT_COUNTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "OP": 1, "D/ST": 1, "K": 1}

# Non-starting slots and IDP slots we don't project
NON_STARTING = {"BE", "IR", "", "Rookie", "ER", "HC", "P", "TQB", "DT", "DE", "LB", "DL", "CB", "S", "DB", "DP"}

# What each position can fill when ESPN's eligible slots are missing
POSITION_SLOTS = {
    "QB": {"QB", "OP"},
    "RB": {"RB", "RB/WR", "RB/WR/TE", "OP"},
    "WR": {"WR", "RB/WR", "WR/TE", "RB/WR/TE", "OP"},
    "TE": {"TE", "WR/TE", "RB/WR/TE", "OP"},
    "K": {"K"},
    "D/ST": {"D/ST"},
}

# Display order for lineups
SLOT_ORDER = ["QB", "RB", "WR", "TE", "RB/WR", "WR/TE", "RB/WR/TE", "OP", "D/ST", "K"]
SLOT_LABELS = {"RB/WR/TE": "FLEX", "RB/WR": "RB/WR", "WR/TE": "WR/TE"}


def starting_slots(slot_counts=None):
    """['QB', 'RB', 'RB', 'WR', ...] from ESPN's slot counts."""
    counts = slot_counts or DEFAULT_SLOT_COUNTS
    slots = []
    for slot in sorted(counts, key=lambda s: SLOT_ORDER.index(s) if s in SLOT_ORDER else 99):
        if slot in NON_STARTING or int(counts[slot] or 0) <= 0:
            continue
        slots.extend([slot] * int(counts[slot]))
    return slots


def player_slot_set(position, eligible_slots=""):
    position = str(position).upper()
    eligible = {s for s in str(eligible_slots or "").split("|") if s and s != "nan"}
    eligible &= set(POSITION_SLOTS.get(position, {position}) | {"RB/WR", "WR/TE"})
    return eligible or set(POSITION_SLOTS.get(position, {position}))


def eligibility_matrix(positions, eligible_slots, slots):
    """Boolean [players x slots]: can this player start in this slot?"""
    matrix = np.zeros((len(positions), len(slots)), dtype=bool)
    for i, (position, eligible) in enumerate(zip(positions, eligible_slots)):
        can = player_slot_set(position, eligible)
        for j, slot in enumerate(slots):
            matrix[i, j] = slot in can
    return matrix


def best_lineup(points, eligible):
    """Best total for one week.

    points: [players] projected points, eligible: [players x slots] bool.
    Returns (total, {player_index: slot_index}).
    """
    if len(points) == 0 or eligible.shape[1] == 0:
        return 0.0, {}
    pts = np.nan_to_num(np.asarray(points, dtype=float), nan=0.0).clip(min=0.0)
    # Only rows that can fill something matter; tiny bonus keeps assignment stable
    benefit = np.where(eligible, pts[:, None], 0.0)
    rows, cols = linear_sum_assignment(benefit, maximize=True)
    assignment = {int(r): int(c) for r, c in zip(rows, cols) if eligible[r, c] and pts[r] > 0}
    total = float(sum(pts[r] for r in assignment))
    return total, assignment


def season_lineup_points(points_matrix, eligible, week_weights=None):
    """Sum of best weekly lineups. points_matrix: [players x weeks]."""
    points_matrix = np.asarray(points_matrix, dtype=float)
    n_weeks = points_matrix.shape[1] if points_matrix.ndim == 2 else 0
    weights = np.ones(n_weeks) if week_weights is None else np.asarray(week_weights, dtype=float)
    weekly = np.zeros(n_weeks)
    for w in range(n_weeks):
        weekly[w], _ = best_lineup(points_matrix[:, w], eligible)
    return float((weekly * weights).sum()), weekly


def starter_counts(points_matrix, eligible):
    """How many weeks each player starts in his team's best lineup."""
    points_matrix = np.asarray(points_matrix, dtype=float)
    starts = np.zeros(points_matrix.shape[0], dtype=int)
    for w in range(points_matrix.shape[1]):
        _, assignment = best_lineup(points_matrix[:, w], eligible)
        for r in assignment:
            starts[r] += 1
    return starts
