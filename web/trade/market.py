# GENERATED COPY of trade/market.py: edit the original, then run export_web_data.py
"""
Market value: what the OTHER manager thinks a player is worth
=============================================================

The trade engine's lineup math says whether a trade helps each team. Whether
a manager will actually accept it depends on how they value the players, and
people anchor on three things:

  draft capital   where the player went in this league's draft (or ESPN's
                  average draft position when he wasn't drafted here)
  production      fantasy points per game so far this season, relative to
                  a replaceable player at his position
  outlook         our rest-of-season value over replacement (VOR)

Each signal is turned into a z-score across every player in the league, the
z-scores are blended (missing signals are skipped and the weights
renormalized), and the blend becomes a market value with exp(), so one star
is worth more than two average players, just like in real trade talks.
"""

import numpy as np
import pandas as pd

WEIGHTS = {"draft": 0.35, "production": 0.35, "outlook": 0.30}
STAR_CURVE = 0.9            # higher = stars dominate more
UNDRAFTED_PICK = 250        # pick number assumed for players nobody drafted
PICK_OFFSET = 12            # ~one round: pick 1 vs 2 shouldn't differ as much as pick 1 vs 13
Z_CAP = 3.0                 # no single signal can make one player an outlier by itself
REPLACEMENT_RANK = {"QB": 14, "RB": 30, "WR": 36, "TE": 14, "K": 12, "D/ST": 12}


def _z(values):
    values = pd.Series(values, dtype=float)
    std = values.std()
    if not np.isfinite(std) or std == 0:
        return values * 0.0
    return (values - values.mean()) / std


def market_values(info, draft_pick=None, adp=None, ppg=None, weights=WEIGHTS):
    """{pid: market value} for every player in `info` (LeagueModel.info).

    draft_pick: {pid: overall pick in this league}   adp: {pid: ESPN ADP}
    ppg:        {pid: fantasy points per game this season (league scoring)}
    """
    pids = list(info.index)
    position = info["position"].astype(str)
    signals = {}

    def pick(p):
        for source in (draft_pick or {}, adp or {}):
            value = source.get(p)
            if value is not None and np.isfinite(value) and value > 0:
                return float(value)
        return np.nan

    picks = pd.Series({p: pick(p) for p in pids}, dtype=float)
    if picks.notna().sum() >= 10:
        signals["draft"] = -np.log(picks.fillna(UNDRAFTED_PICK).clip(lower=1.0) + PICK_OFFSET)

    if ppg:
        points = pd.Series({p: ppg.get(p) for p in pids}, dtype=float)
        if points.notna().sum() >= 10:
            over = pd.Series(0.0, index=pids)
            for pos, idx in position.groupby(position).groups.items():
                pos_points = points.loc[idx].dropna().sort_values(ascending=False)
                rank = REPLACEMENT_RANK.get(pos, 12)
                repl = pos_points.iloc[min(rank, len(pos_points) - 1)] if len(pos_points) else 0.0
                over.loc[idx] = points.loc[idx].fillna(repl) - repl
            signals["production"] = over

    signals["outlook"] = info["vor"].astype(float)

    total = sum(weights[k] for k in signals)
    score = sum(weights[k] / total * _z(v.reindex(pids)).clip(-Z_CAP, Z_CAP) for k, v in signals.items())
    value = np.exp(STAR_CURVE * score.fillna(score.min()))
    return {p: round(float(v), 3) for p, v in value.items()}, sorted(signals)


def market_balance(market, gets, sends):
    """How a manager sees a trade: (value received - value sent) / value sent."""
    got = sum(market.get(p, 0.0) for p in gets)
    sent = sum(market.get(p, 0.0) for p in sends)
    return (got - sent) / sent if sent else (1.0 if got else 0.0)
