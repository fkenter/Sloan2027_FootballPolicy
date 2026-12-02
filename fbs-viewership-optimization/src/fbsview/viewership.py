"""Log-linear viewership model.

log(viewers) = window constant (season, week, day, kickoff window) + channel tier + rivalry
             + b_G * G + b_P * P + b_F * F + b_D * D + b_FG * F * G + b_FP * F * P

with P the game power (sum of the two teams' preseason ratings), D the power gap, G the number of national games in
the window and F = 100 * P / (total power of the window) the game's share of the window's power. Simulated and 2024
seasons use the 2023 season effect; Duan's smearing factor is folded into the intercept so that exp(prediction) is an
unbiased estimate of viewers in millions.
"""
import numpy as np

from .inputs import COEF


class ViewershipModel:

    def __init__(self, coef, year_term="Year2023", last_week=14):
        c = self.coef = coef
        self.intercept = c["(Intercept)"] + (c.get(year_term, 0.0) if year_term else 0.0) + np.log(c.get("smearing_factor", 1.0))
        self.day = {d: c.get(f"NumDay{d}", 0.0) for d in range(1, 8)}
        self.time = {"morning": 0.0, "afternoon": c["timeslotafternoon"], "evening": c["timeslotevening"], "late": c["timeslotlate"]}
        self.medium = {"broadcast": c["broadcast"], "espn": 0.0, "cable_other": c["cable_other"]}
        self.last_week = last_week
        self.b_games, self.b_power = c["NumGames"], c["currpwr"]
        self.b_frac, self.b_diff = c["FractionPwr"], c["pwrdiff"]
        self.b_frac_games, self.b_frac_power = c["FracPwr_int_NumGames"], c["FracPwr_int_currpwr"]
        self.b_rivalry = c["rivalry"]

    def week(self, w):
        """Week effect: week 1 is the baseline; the last five weeks lead up to rivalry week."""
        L = self.last_week
        if w == 1:
            return 0.0
        if w == 0 or 2 <= w <= 5:
            return self.coef.get(f"WEEK{w}", 0.0)
        if w == L:
            return self.coef["WEEKrivals"]
        if L - 4 <= w <= L - 1:
            return self.coef[f"WEEKrivals-{L - w}"]
        return self.coef["WEEKmid_season"]

    def window_const(self, w, d, t):
        return self.intercept + self.week(w) + self.day[d] + self.time[t]

    def log_view(self, P, D, riv, G, Ptot, wconst, mconst):
        F = np.minimum(100.0 * P / (Ptot + 0.01), 100.0)
        return (wconst + mconst + self.b_rivalry * riv + self.b_games * G + self.b_power * P
                + self.b_frac * F + self.b_diff * D + self.b_frac_games * F * G + self.b_frac_power * F * P)


def implied_effects(c):
    """Implied percentage effects of the fitted model on a typical game (game power 110, share 20%, five games)."""
    def lv(P, D, G, Ptot):
        F = 100 * P / Ptot
        return (c["currpwr"] * P + c["FractionPwr"] * F + c["NumGames"] * G + c["pwrdiff"] * D
                + c["FracPwr_int_NumGames"] * F * G + c["FracPwr_int_currpwr"] * F * P)

    def pct(a, b):
        return 100 * (np.exp(a - b) - 1)

    v = {g: lv(110, 0, g, 110 * g) for g in range(1, 7)}

    def high_profile(k):
        return lv(140, 0, k + 1, 140 + 110 * k)

    def typical(k):
        return lv(110, 0, k + 1, 110 * (k + 1))

    return {"Game power +10 points, share held (%)": pct(lv(120, 0, 5, 600), lv(110, 0, 5, 550)),
            "Broadcast network vs ESPN (%)": pct(c["broadcast"], 0), "Other cable vs ESPN (%)": pct(c["cable_other"], 0),
            "Broadcast vs other cable (ratio)": float(np.exp(c["broadcast"] - c["cable_other"])),
            "Rivalry (%)": pct(c["rivalry"], 0), "Evening vs morning (%)": pct(c["timeslotevening"], 0),
            "Late vs morning (%)": pct(c["timeslotlate"], 0), "Thursday vs Saturday (%)": pct(c["NumDay5"], 0),
            "Mid-season weeks vs opening week (%)": pct(c["WEEKmid_season"], 0), "Power gap +14 (%)": pct(14 * c["pwrdiff"], 0),
            "Third typical game in a window, per game (%)": pct(v[3], v[2]), "Fifth typical game, per game (%)": pct(v[5], v[4]),
            "High-profile game (P=140), 1 -> 5 competitors (%)": pct(high_profile(5), high_profile(1)),
            "Typical game (P=110), 1 -> 5 competitors (%)": pct(typical(5), typical(1))}


VM = ViewershipModel(COEF, year_term="Year2023")
