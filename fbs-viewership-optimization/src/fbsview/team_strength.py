"""Team-strength dynamics: a smoothed regime-switching AR(3) model of program ratings.

A program's rating relative to the league mean is Z_t = mu_t + x_t. The era baseline mu_t moves toward an era target
at rate alpha; each era lasts 5 to 10 seasons, after which a new target lambda * m_i + N(0, sigma_mu^2) is drawn, where
m_i is the program's long-run level. Momentum follows x_t = phi1 x_{t-1} + phi2 x_{t-2} + phi3 x_{t-3} + N(0, sigma_eps^2).
Ratings are re-centred on 55 each season and kept within [35, 85].

phi, sigma_eps, sigma_mu and alpha are estimated by the simulated method of moments on the 1960-2024 panel of programs
rated in all 65 seasons (within-program SD and autocorrelations at lags 1, 2, 3, 5 and 10). The anchoring weight lambda
is calibrated so that the simulated long-run spread of ratings matches its 2011-2024 average.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .inputs import POWER_DF, data_path
from .reference_season import CONF_2024, TEAMS_2024

DYN = dict(phi=(0.55, 0.20, 0.10), sigma_eps=4.5, sigma_mu=5.0, alpha=0.4, era_min=5, era_max=10,
           p_min=35.0, p_max=85.0, center=55.0, anchor_weight="calibrate")
MOM_KEYS = ["within_sd", "ac1", "ac2", "ac3", "ac5", "ac10"]
MIN_SEASONS = 5

_hist_panel = POWER_DF[(POWER_DF.Year >= 1960) & (POWER_DF.Year <= 2024)].pivot_table(index="Year", columns="Team", values="Power")
PANEL65 = _hist_panel.dropna(axis=1)
assert len(PANEL65) == 65


def panel_moments(Z, lags=(1, 2, 3, 5, 10)):
    Z = Z - Z.mean(1, keepdims=True)
    D = Z - Z.mean(0, keepdims=True)
    out = dict(within_sd=np.median(D.std(0, ddof=1)))
    for L in lags:
        out[f"ac{L}"] = np.median([np.corrcoef(D[:-L, j], D[L:, j])[0, 1] for j in range(D.shape[1])])
    return out


MOM_DATA = panel_moments(PANEL65.to_numpy())


def _sim_within(p, n_teams=400, T=65, burn=40, seed=11):
    rng = np.random.default_rng(seed)
    N = n_teams
    phi1, phi2, phi3 = p["phi"]
    mu = np.zeros(N)
    target = rng.normal(0, p["sigma_mu"], N)
    yl = rng.integers(1, p["era_max"] + 1, N)
    x1 = x2 = x3 = np.zeros(N)
    out = []
    for s in range(T + burn):
        yl -= 1
        new = yl <= 0
        target[new] = rng.normal(0, p["sigma_mu"], new.sum())
        yl[new] = rng.integers(p["era_min"], p["era_max"] + 1, new.sum())
        mu = p["alpha"] * target + (1 - p["alpha"]) * mu
        x = phi1 * x1 + phi2 * x2 + phi3 * x3 + rng.normal(0, p["sigma_eps"], N)
        x3, x2, x1 = x2, x1, x
        if s >= burn:
            out.append(mu + x)
    return np.array(out)


def _sim_moments(p, seed=11):
    m = panel_moments(_sim_within(p, seed=seed))
    return np.array([m[k] for k in MOM_KEYS])


def estimate_parameters():
    """Simulated method of moments (Nelder-Mead from three starting points). Writes the parameter file."""
    from scipy.optimize import minimize
    target = np.array([MOM_DATA[k] for k in MOM_KEYS])
    weight = np.array([1 / target[0], 1, 1, 1, 1, 1])

    def loss(th):
        p1, p2, p3, se, sm, al = th
        if se <= 0 or sm <= 0 or not (0.05 < al <= 1) or p1 + p2 + p3 >= 0.98 or min(p1, p2, p3) < -0.3:
            return 1e3
        return float((((_sim_moments(dict(DYN, phi=(p1, p2, p3), sigma_eps=se, sigma_mu=sm, alpha=al)) - target) * weight) ** 2).sum())

    starts = ([0.55, 0.2, 0.1, 4.5, 5.0, 0.4], [0.7, 0.0, 0.0, 4.0, 4.0, 0.6], [0.4, 0.2, 0.1, 4.5, 6.0, 0.2])
    best = min((minimize(loss, x0, method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-3, fatol=1e-8)) for x0 in starts),
               key=lambda r: r.fun)
    fit = dict(phi=[round(float(v), 3) for v in best.x[:3]], sigma_eps=round(float(best.x[3]), 3),
               sigma_mu=round(float(best.x[4]), 3), alpha=round(float(best.x[5]), 3), loss=float(best.fun))
    data_path("strength_parameters").write_text(json.dumps(fit, indent=1))
    return fit


_param_file = data_path("strength_parameters")
_fit = json.loads(_param_file.read_text()) if _param_file.exists() else estimate_parameters()
DYN.update(phi=tuple(_fit["phi"]), sigma_eps=_fit["sigma_eps"], sigma_mu=_fit["sigma_mu"], alpha=_fit["alpha"])
DYN_FIT_TABLE = pd.DataFrame({"statistic": MOM_KEYS, "data 1960-2024": [MOM_DATA[k] for k in MOM_KEYS], "model": _sim_moments(DYN)})

TEAMS_SIM = list(TEAMS_2024)
CONF_SIM = dict(CONF_2024)
_pw = {y: POWER_DF[POWER_DF.Year == y].set_index("Team")["Power"] for y in (2022, 2023, 2024)}
RHO_INIT = np.array([_pw[2024][t] for t in TEAMS_SIM])
REC = np.array([[_pw[y].get(t, np.nan) - 55 for y in (2022, 2023, 2024)] for t in TEAMS_SIM])
_hist = POWER_DF[(POWER_DF.Year >= 2011) & (POWER_DF.Year <= 2024) & (POWER_DF.Year != 2020)].copy()
_hist["Z"] = _hist.Power - 55
_m_hist = _hist.groupby("Team").Z.mean()
_n_hist = _hist.groupby("Team").Z.size()

# Long-run level m_i: mean over the program's 2011-2024 FBS seasons (2020 excluded). Programs with fewer than five such
# seasons take the mean m_i of their 2024 conference, computed over members with at least five seasons.
_own = pd.Series({t: _m_hist[t] for t in TEAMS_SIM})
_n = pd.Series({t: int(_n_hist[t]) for t in TEAMS_SIM})
_conf = pd.Series(CONF_SIM)
_conf_mean = _own[_n >= MIN_SEASONS].groupby(_conf[_n >= MIN_SEASONS]).mean()
SHORT_HISTORY = {t: dict(seasons=int(_n[t]), own=round(float(_own[t]), 2), conference=_conf[t], assigned=round(float(_conf_mean[_conf[t]]), 2))
                 for t in TEAMS_SIM if _n[t] < MIN_SEASONS}
LONG_RUN = np.array([_conf_mean[_conf[t]] if _n[t] < MIN_SEASONS else _own[t] for t in TEAMS_SIM])
TARGET_SD = _hist.groupby("Year").Z.std().mean()


def _start_state(z0, lam, w=0.5):
    """Era baseline: an equal mix of the last three seasons' mean and the anchored long-run level (missing seasons filled
    with the 2024 rating). Momentum: the last three seasons' deviations from that baseline."""
    rec = np.where(np.isnan(REC), z0[:, None], REC)
    mu0 = w * rec.mean(1) + (1 - w) * lam * LONG_RUN
    return mu0, [z0 - mu0, rec[:, 1] - mu0, rec[:, 0] - mu0]


def simulate_power(init_rating, long_run, n_seasons, n_reps, seed=0, p=DYN, anchor=None, start="history", trace=None):
    """Ratings of shape (n_reps, n_seasons, n_teams); season 0 is the 2024 final rating.

    start='history' builds the starting state from the last three seasons; start='naive' sets the era baseline to the
    current rating with no momentum. If `trace` is a dict, era targets and baselines are recorded in it.
    """
    rng = np.random.default_rng(seed)
    init_rating = np.asarray(init_rating, float)
    N, R = len(init_rating), n_reps
    lam = p["anchor_weight"] if anchor is None else anchor
    center = p["center"]
    phi1, phi2, phi3 = p["phi"]
    z0 = init_rating - init_rating.mean()
    if start == "history":
        mu0, xs = _start_state(z0, lam)
        mu = np.repeat(mu0[None, :], R, 0)
        x1, x2, x3 = [np.repeat(x[None, :], R, 0) for x in xs]
    else:
        mu = np.repeat(z0[None, :], R, 0)
        x1 = np.zeros((R, N)); x2 = np.zeros((R, N)); x3 = np.zeros((R, N))
    target = mu.copy()
    years_left = rng.integers(1, p["era_max"] + 1, (R, N))
    out = np.empty((R, n_seasons, N))
    out[:, 0, :] = np.clip(center + z0, p["p_min"], p["p_max"])
    if trace is not None:
        trace["target"], trace["baseline"] = [target.copy()], [mu.copy()]
    for s in range(1, n_seasons):
        years_left -= 1
        new = years_left <= 0
        if new.any():
            cols = np.nonzero(new)[1]
            target[new] = lam * long_run[cols] + rng.normal(0, p["sigma_mu"], new.sum())
            years_left[new] = rng.integers(p["era_min"], p["era_max"] + 1, new.sum())
        mu = p["alpha"] * target + (1 - p["alpha"]) * mu
        x = phi1 * x1 + phi2 * x2 + phi3 * x3 + rng.normal(0, p["sigma_eps"], (R, N))
        x3, x2, x1 = x2, x1, x
        z = mu + x
        z -= z.mean(1, keepdims=True)
        out[:, s, :] = np.clip(center + z, p["p_min"], p["p_max"])
        if trace is not None:
            trace["target"].append(target.copy()); trace["baseline"].append(mu.copy())
    return out


def calibrate_anchor(p, start="history"):
    """Bisection on lambda so that the simulated long-run cross-sectional SD equals TARGET_SD."""
    lo, hi = 0.0, 1.2
    for _ in range(18):
        lam = (lo + hi) / 2
        sd = simulate_power(RHO_INIT, LONG_RUN, 120, 20, seed=1, p=p, anchor=lam, start=start)[:, 60:, :].std(2).mean()
        lo, hi = (lam, hi) if sd < TARGET_SD else (lo, lam)
    return round((lo + hi) / 2, 3)


DYN["anchor_weight"] = calibrate_anchor(DYN)


def team_stats(panel):
    """Per-program SD and lag-1 autocorrelation of the season-centred rating."""
    z = panel - panel.mean(1, keepdims=True)
    sd = z.std(0, ddof=1)
    a, b = z[:-1] - z[:-1].mean(0), z[1:] - z[1:].mean(0)
    return sd, (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def validate(reps=10, seed=11):
    """Two-sample KS tests of per-program rating variance and lag-1 autocorrelation over 65 seasons, data vs model."""
    sd_h, ac_h = team_stats(PANEL65.to_numpy())
    sims = [team_stats(w) for w in simulate_power(RHO_INIT, LONG_RUN, 65, reps, seed=seed)]
    sd_s = np.concatenate([x[0] for x in sims])
    ac_s = np.concatenate([x[1] for x in sims])
    k1, k2 = stats.ks_2samp(sd_h ** 2, sd_s ** 2), stats.ks_2samp(ac_h, ac_s)
    table = pd.DataFrame([{"variance: data median": np.median(sd_h ** 2), "variance: sim median": np.median(sd_s ** 2),
                           "KS D (var)": k1.statistic, "p (var)": k1.pvalue, "AC: data median": np.median(ac_h),
                           "AC: sim median": np.median(ac_s), "KS D (AC)": k2.statistic, "p (AC)": k2.pvalue}])
    samples = dict(var_data=sd_h ** 2, var_sim=sd_s ** 2, ac_data=ac_h, ac_sim=ac_s)
    return table, samples
