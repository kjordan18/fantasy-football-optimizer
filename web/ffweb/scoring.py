"""
Re-score the model's projections with any ESPN league's scoring rules.

The export (export_web_data.py) stores each player-week as points per
scoring channel under the rules the model ran with ("base rules"). Most
channels are one stat times one rule (passing yards x points per yard,
receptions x PPR, ...), so converting is a ratio of the two rules. D/ST
points-allowed and yards-allowed tiers are not linear, so those two channels
move by the difference in each league's expected tier value instead.
"""

# ESPN stat abbreviations behind each channel
PER_YARD = {"passing_yards_points": "PY", "rushing_yards_points": "RY", "receiving_yards_points": "REY"}
SIMPLE = {
    "passing_td_points": ("PTD",),
    "interception_points": ("INTT",),
    "rushing_td_points": ("RTD",),
    "reception_points": ("REC",),
    "receiving_td_points": ("RETD",),
    "fumble_points": ("FUML", "FUM"),
    "missed_field_goal_points": ("FGM",),
    "extra_point_points": ("PAT",),
    "dst_sack_points": ("SK",),
    "dst_interception_points": ("INT",),
    "dst_fumble_recovery_points": ("FR",),
    "dst_safety_points": ("SF",),
    "dst_blocked_kick_points": ("BLKK",),
}
TWO_POINT = ("2PC", "2PR", "2PRE")
DST_TD = ("INTTD", "FRTD", "BLKKRTD", "KRTD", "PRTD", "DEFRETTD")
FG_TIERS = (("FG0", 0.55), ("FG40", 0.27), ("FG50", 0.17), ("FG60", 0.01))

# Rough share of NFL games in each ESPN tier, used to compare tier tables
PA_TIERS = (("PA0", 0.02), ("PA1", 0.06), ("PA7", 0.17), ("PA14", 0.13), ("PA18", 0.14),
            ("PA22", 0.20), ("PA28", 0.15), ("PA35", 0.11), ("PA46", 0.02))
YA_TIERS = (("YA100", 0.01), ("YA199", 0.06), ("YA299", 0.22), ("YA349", 0.20), ("YA399", 0.20),
            ("YA449", 0.15), ("YA499", 0.09), ("YA549", 0.05), ("YA550", 0.02))


def per_yard(rules, stat):
    if rules.get(stat):
        return float(rules[stat])
    for every in (5, 10, 20, 25, 50):
        if rules.get(f"{stat}{every}"):
            return float(rules[f"{stat}{every}"]) / every
    return 0.0


def _first(rules, keys):
    for key in keys:
        if key in rules:
            return float(rules[key])
    return 0.0


def _mean(rules, keys):
    values = [float(rules[k]) for k in keys if k in rules]
    return sum(values) / len(values) if values else 0.0


def coefficients(rules):
    """Points per unit of each channel's stat under these rules."""
    coef = {channel: per_yard(rules, stat) for channel, stat in PER_YARD.items()}
    coef.update({channel: _first(rules, keys) for channel, keys in SIMPLE.items()})
    coef["two_point_points"] = _mean(rules, TWO_POINT)
    coef["dst_touchdown_points"] = _mean(rules, DST_TD)
    coef["yardage_bonus_points"] = float(rules.get("RY200", 0)) + float(rules.get("REY200", 0))
    fg, last = 0.0, float(rules.get("FG0", 0))
    for key, share in FG_TIERS:
        last = float(rules.get(key, last))
        fg += share * last
    coef["field_goal_points"] = fg
    return coef


def tier_expectations(rules):
    return {
        "dst_points_allowed_points": sum(share * float(rules.get(k, 0)) for k, share in PA_TIERS),
        "dst_yards_allowed_points": sum(share * float(rules.get(k, 0)) for k, share in YA_TIERS),
    }


class Rescorer:
    """Turns base-rule channel points into a league's points."""

    def __init__(self, base_rules, league_rules):
        self.base, self.league = coefficients(base_rules), coefficients(league_rules)
        base_tiers, league_tiers = tier_expectations(base_rules), tier_expectations(league_rules)
        self.shift = {k: league_tiers[k] - base_tiers[k] for k in base_tiers}
        self.ratio = {k: (self.league[k] / self.base[k]) if self.base[k] else 0.0 for k in self.base}
        self.identical = all(abs(self.ratio[k] - 1) < 1e-9 for k in self.base if self.base[k]) and \
            all(abs(v) < 1e-9 for v in self.shift.values())

    def channel_total(self, channels):
        base_total = league_total = 0.0
        for channel, points in channels.items():
            base_total += points
            if channel in self.shift:
                league_total += points + self.shift[channel]
            else:
                league_total += points * self.ratio.get(channel, 1.0)
        return base_total, league_total

    def convert(self, points, channels, *others):
        """Scale a projection (and optional floor / ceiling) to this league's scoring."""
        values = (points,) + others
        if self.identical or not channels:
            return values
        base_total, league_total = self.channel_total(channels)
        if base_total > 1.0:
            factor = max(league_total, 0.0) / base_total
            return tuple(None if v is None else v * factor for v in values)
        diff = league_total - base_total
        return tuple(None if v is None else (v + diff if points else v) for v in values)
