"""Derived inputs: the viewership-model fit and the 2024 schedule and broadcast inventory.

fit_viewership_model() estimates the log-linear viewership model on national FBS-vs-FBS broadcasts of 2012-2023
(2020 excluded), through rivalry week, on broadcast networks (ABC, CBS, NBC, FOX), ESPN and other cable (ESPN2, FS1, BTN,
CW, truTV, ESPNU, ESPNEWS, FS2); games on beIN Sports and NFL Network are excluded. Window covariates (games in the
window G, fraction power F) are computed over the sample's games in the same season, week, day and kickoff window.
Observations with Cook's distance above 4/N are removed and the model is refit; Duan's smearing factor is reported.
The 2024 season is held out for validation.

build_2024_inputs() builds the 2024 regular-season FBS-vs-FBS schedule through rivalry week (weeks 0-14; conference
championships and Army-Navy excluded) from the CollegeFootballData.com schedule, and the national broadcast inventory
(seats by week, day, kickoff window and channel tier) from the 2024 games in the viewership data with the same channel
classes as the fit. Weeks run Tuesday to Monday around each Saturday, with 24 August 2024 as week 0; days are in US
Eastern time.

Neither function imports the rest of the package, so they can rebuild the inputs before the pipeline loads them.
"""
import json
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats

from .settings import DATA_DIR, EXCLUDED_NETWORKS, FILES

WEEK_TERMS = ("WEEK0", "WEEK2", "WEEK3", "WEEK4", "WEEK5", "WEEKmid_season", "WEEKrivals-4", "WEEKrivals-3",
              "WEEKrivals-2", "WEEKrivals-1", "WEEKrivals")


def _load_viewership():
    d = pd.read_csv(DATA_DIR / FILES["viewership"])
    d = d[d.fbs1 & d.fbs2 & ~d.regional].copy()
    d["V"] = pd.to_numeric(d.V, errors="coerce")
    d = d[~d.Network.isin(EXCLUDED_NETWORKS)]
    d = d[d.Week <= d.RW]
    return d[d.V.notna() & (d.V > 0) & d.p1.notna() & d.p2.notna()]


def _window_covariates(d):
    key = ["Year", "Week", "NumDay", "slot"]
    d = d.copy()
    d["P"] = d.p1 + d.p2
    d["D"] = (d.p1 - d.p2).abs()
    g = d.groupby(key)
    d["G"] = g.P.transform("size").astype(float)
    d["F"] = 100 * d.P / g.P.transform("sum")
    return d


def _design(d, years):
    X = pd.DataFrame(index=d.index)
    X["(Intercept)"] = 1.0
    for y in years[1:]:
        X[f"Year{y}"] = (d.Year == y).astype(float)
    for k in range(1, 7):
        X[f"NumDay{k}"] = (d.NumDay == k).astype(float)
    for t in ("afternoon", "evening", "late"):
        X[f"timeslot{t}"] = (d.slot == t).astype(float)
    X["broadcast"] = (d.medium == "broadcast").astype(float)
    X["cable_other"] = (d.medium == "cable_other").astype(float)
    for w in WEEK_TERMS:
        X[w] = (d.wkcat == w).astype(float)
    X["rivalry"] = d.rivalry.astype(float)
    X["NumGames"] = d.G
    X["currpwr"] = d.P
    X["FractionPwr"] = d.F
    X["pwrdiff"] = d.D
    X["FracPwr_int_NumGames"] = d.F * d.G
    X["FracPwr_int_currpwr"] = d.F * d.P
    return X.loc[:, (X != 0).any()]


def _ols(X, y):
    A = X.to_numpy()
    n, k = A.shape
    XtX_inv = np.linalg.pinv(A.T @ A)
    b = XtX_inv @ A.T @ y
    r = y - A @ b
    s2 = r @ r / (n - k)
    se = np.sqrt(np.diag(XtX_inv) * s2)
    h = np.einsum("ij,jk,ik->i", A, XtX_inv, A)
    cook = r ** 2 / (k * s2) * h / (1 - h) ** 2
    r2 = 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    return b, se, r, cook, adj


def fit_viewership_model():
    """Returns (coefficient table with fit statistics, out-of-sample summary, held-out 2024 predictions, fit sample)."""
    d = _window_covariates(_load_viewership())
    fitd = d[(d.Year <= 2023) & (d.Year != 2020)]
    years = sorted(fitd.Year.unique())
    X, y = _design(fitd, years), np.log(fitd.V.to_numpy())
    _, _, _, cook, adj0 = _ols(X, y)
    keep = cook <= 4 / len(y)
    Xk, yk = X[keep], y[keep]
    b, se, r, _, adj = _ols(Xk, yk)
    p = 2 * stats.t.sf(np.abs(b / se), len(yk) - Xk.shape[1])
    smear = float(np.mean(np.exp(r)))
    coef = pd.DataFrame({"Estimate": b, "pval": p}, index=Xk.columns)
    meta = pd.DataFrame({"Estimate": [smear, len(yk), int((~keep).sum()), adj0, adj]},
                        index=["smearing_factor", "n_games", "outliers_removed", "adjR2_before", "adjR2_after"])
    table = pd.concat([coef, meta])
    h = d[d.Year == 2024]
    Xh = _design(h, years).reindex(columns=Xk.columns, fill_value=0.0)
    Xh["Year2023"] = 1.0
    pred = np.exp(Xh.to_numpy() @ b) * smear
    lp, ly = np.log(pred), np.log(h.V.to_numpy())
    oos = dict(games=len(h), predicted_total=float(pred.sum()), observed_total=float(h.V.sum()),
               corr_log=float(np.corrcoef(lp, ly)[0, 1]), r2_log=float(1 - ((ly - lp) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()),
               rmse_log=float(np.sqrt(((ly - lp) ** 2).mean())), mae_log=float(np.abs(ly - lp).mean()))
    predictions = h.assign(pred=pred)[["Year", "Week", "NumDay", "slot", "Network", "medium", "Team1", "Team2", "V", "pred"]]
    return table, oos, predictions, fitd[keep]


def write_viewership_inputs():
    table, oos, _, _ = fit_viewership_model()
    table.to_csv(DATA_DIR / FILES["coefficients"], index_label="term")
    (DATA_DIR / FILES["out_of_sample"]).write_text(json.dumps(oos, indent=1))
    return table, oos


CFBD_TO_RATINGS = {"App State": "Appalachian St", "Central Michigan": "C Michigan", "Coastal Carolina": "Coastal Car",
                   "Eastern Michigan": "E Michigan", "Florida Atlantic": "FL Atlantic", "Florida International": "Florida Intl",
                   "Georgia Southern": "Ga Southern", "Kennesaw State": "Kennesaw", "Kent State": "Kent", "Miami": "Miami FL",
                   "Miami (OH)": "Miami OH", "Middle Tennessee": "MTSU", "Northern Illinois": "N Illinois", "Ole Miss": "Mississippi",
                   "Sam Houston": "Sam Houston St", "UConn": "Connecticut", "UL Monroe": "ULM", "UTSA": "UT San Antonio",
                   "Western Kentucky": "WKU", "Western Michigan": "W Michigan"}


def _norm(x):
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().replace(" State", " St").replace(".", "").replace("'", "")


def build_2024_inputs():
    """Writes the 2024 schedule and broadcast inventory to data/. Returns (schedule, inventory)."""
    ratings = pd.read_csv(DATA_DIR / FILES["ratings"])
    by_norm = {_norm(t): t for t in set(ratings[ratings.Year == 2024].Team)}

    def to_ratings(t):
        return CFBD_TO_RATINGS.get(t) or by_norm[_norm(t)]

    to_sim = {}
    for sim_name, ratings_name in json.loads((DATA_DIR / FILES["names"]).read_text())["ratings_name"].items():
        to_sim.setdefault(ratings_name, sim_name)
    to_sim.update({"James Madison": "J. Madison", "Kennesaw": "Kennesaw St.", "Sam Houston St": "Sam Houston St.",
                   "Jacksonville St": "Jacksonville St."})

    s = pd.read_csv(DATA_DIR / FILES["schedule_raw"])
    s = s[(s.season_type == "regular") & (s.home_division == "fbs") & (s.away_division == "fbs") & (s.week <= 14)].copy()
    et = pd.to_datetime(s.start_date, utc=True).dt.tz_convert("America/New_York")
    s["date_et"] = et.dt.date.astype(str)
    s["NumDay"] = (et.dt.dayofweek + 1) % 7 + 1
    days = (pd.to_datetime(s.date_et) - pd.Timestamp("2024-08-24")).dt.days
    s["Week"] = ((days + 4) // 7).clip(lower=0)
    s["m1"], s["m2"] = s.home_team.map(to_ratings), s.away_team.map(to_ratings)
    s["Team1"], s["Team2"] = s.m1.map(lambda t: to_sim.get(t, t)), s.m2.map(lambda t: to_sim.get(t, t))
    s["kickoff_et"] = et.dt.strftime("%H:%M")

    v = pd.read_csv(DATA_DIR / FILES["viewership"])
    v = v[(v.Year == 2024) & v.fbs1 & v.fbs2 & ~v.regional & (v.Week <= v.RW) & ~v.Network.isin(EXCLUDED_NETWORKS)].copy()
    tv = {(frozenset((a, b)), int(w)): (n, md, sl, dd) for a, b, w, n, md, sl, dd in zip(v.c1, v.c2, v.Week, v.Network, v.medium, v.slot, v.NumDay)}
    hit = [tv.get((frozenset((a, b)), int(w))) for a, b, w in zip(s.m1, s.m2, s.Week)]
    s["Network"] = [h[0] if h else "" for h in hit]
    s["medium"] = [h[1] if h else "" for h in hit]
    s["slot"] = [h[2] if h else "" for h in hit]
    s["tv"] = [h is not None for h in hit]
    assert sum(s.tv) == len(v), f"{len(v) - sum(s.tv)} televised games not matched to the schedule"
    assert not any(h is not None and h[3] != d for h, d in zip(hit, s.NumDay)), "day of week differs between sources"
    schedule = s[["date_et", "kickoff_et", "Week", "NumDay", "Team1", "Team2", "tv", "Network", "medium", "slot", "conference_game",
                  "neutral_site", "game_id"]].sort_values(["Week", "NumDay", "kickoff_et"])
    schedule.to_csv(DATA_DIR / FILES["games2024"], index=False)

    inv = (v.assign(b=(v.medium == "broadcast").astype(int), e=(v.medium == "espn").astype(int), o=(v.medium == "cable_other").astype(int))
           .groupby(["Week", "NumDay", "slot"]).agg(**{"Num Broadcast": ("b", "sum"), "Num ESPN": ("e", "sum"), "Num Other Cable": ("o", "sum")})
           .reset_index().rename(columns={"slot": "Slot"}))
    inv["Num Games"] = inv[["Num Broadcast", "Num ESPN", "Num Other Cable"]].sum(axis=1)
    inv["Total Power"] = 0.0
    inv = inv[["Week", "NumDay", "Slot", "Num Games", "Num Broadcast", "Num ESPN", "Num Other Cable", "Total Power"]]
    inv.to_csv(DATA_DIR / FILES["inventory"], index=False)
    return schedule, inv
