"""Season-by-season simulation of a league under one or more matchup policies, with every benchmark.

In each simulated season, games are decided by the season's true ratings plus normal noise (SD 15.5 points, no home
advantage, continuous margins). The viewership model, and therefore the scheduler, the 2024-style television rule and
benchmark A, use the previous season's ratings, as preseason ratings would be known to networks. Season 0 uses the
2024 final ratings. Every policy faces the same game noise in a given replication and season.

Benchmarks per season:
  A      the 2024 televised slate mapped onto this season's teams by preseason rank, in its 2024 positions
  A'     the 2024 televised slate between the same programs, in its 2024 positions
  B      A's games re-slotted optimally within their weeks
  D'     optimal choice of televised games from the full 2024 schedule (mapped by rank), within weeks
  Dw     as D', free to move games between weeks
  F      any two teams may meet (the theoretical ceiling)
B and D' are computed every fifth season.
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from .policies import (POLICY_CLASSES, SEASON_GAMES, SIGMA_GAME, SIM, Fixtures, LeagueContext, PromotionFixed, conference_games,
                       results_rating)
from .reference_season import (ALL_RANK_PAIRS_2024, ALL_WEEK_2024, HIST_POS, PAIRS_2024, SLOT_ORDER_2024, TEAMS_2024,
                               TV_RANK_PAIRS_2024, WEEK_2024)
from .scheduling import INV, SeasonScheduler, pattern_tv
from .settings import CACHE_DIR, SEED, scenario_constraints
from .team_strength import CONF_SIM, RHO_INIT, TEAMS_SIM

CTX = LeagueContext(TEAMS_SIM, CONF_SIM)
TID_SIM = {t: k for k, t in enumerate(TEAMS_SIM)}
TV_TEAM_PAIRS_2024 = np.sort(np.array([[TID_SIM[TEAMS_2024[a]], TID_SIM[TEAMS_2024[b]]] for a, b in PAIRS_2024]), axis=1)
BENCH_EVERY = 5
TV_RATING = "previous"
MARQUEE_POWER = 140


def game_noise(rep, season, N=CTX.N, seed=SEED):
    """Common random numbers: z[i, j] = -z[j, i] ~ N(0, 1) for every possible game of a (replication, season)."""
    rng = np.random.default_rng([seed, rep, season, 99])
    z = rng.standard_normal((N, N))
    return np.triu(z, 1) - np.triu(z, 1).T


def warmup_season(rho0, rep, seed=SEED):
    """A status-quo season played before season 1; its scores give every policy its initial results-based rating."""
    fx = Fixtures(CTX.N)
    rng = np.random.default_rng([seed, rep, 77])
    conference_games(fx, CTX, rng)
    fx.fill(SEASON_GAMES, rng, allowed=lambda t: CTX.conf != CTX.conf[t])
    pairs = fx.complete(rng).array()
    z = game_noise(rep, 10_000, seed=seed)
    return pairs, rho0[pairs[:, 0]] - rho0[pairs[:, 1]] + SIGMA_GAME * z[pairs[:, 0], pairs[:, 1]]


def policy_checks():
    """Rank correlation of the warm-up rating with true strength, and three seasons of fixtures for each policy."""
    wp, wm = warmup_season(RHO_INIT, 0)
    spearman = float(stats.spearmanr(results_rating(wp, wm, CTX.N), RHO_INIT).statistic)
    rng = np.random.default_rng(0)
    lines = []
    for key, prm in [("status_quo", {}), ("bowl_games", {"k": 4}), ("conference_tiers", {"c": 4, "m": "re-sort"}),
                     ("promotion_fixed", {"n": 12, "p": 3, "fill": "adjacent_random"}), ("promotion_fixed", {"n": 8, "p": 2, "fill": "nearest"}),
                     ("promotion_fluid", {})]:
        P = POLICY_CLASSES[key](CTX, **prm)
        P.setup(wp, wm)
        for _ in range(3):
            pr = P.schedule(rng)
            cnt = np.bincount(pr.ravel(), minlength=CTX.N)
            assert len({tuple(x) for x in pr}) == len(pr), "duplicate game"
            P.update(pr, RHO_INIT[pr[:, 0]] - RHO_INIT[pr[:, 1]] + SIGMA_GAME * rng.standard_normal(len(pr)))
        lines.append(f"{P.label():<70} games {len(pr):4d} | per team min/max {cnt.min()}/{cnt.max()}")
    return spearman, lines


def make_scheduler(mode="subset", min_exposure=0, sigma=None, rest_rule=True, grasp_starts=1, **solver):
    sigma = SIM["power_cap_slack"] if sigma is None else (None if sigma == "none" else sigma)
    cons = scenario_constraints(None, matchup_mode=mode, min_exposure=min_exposure, power_cap_slack=sigma, rest_rule=rest_rule)
    return SeasonScheduler(TEAMS_SIM, CONF_SIM, cons, solver=dict(grasp_starts=grasp_starts, **solver))


class Schedulers:
    def __init__(self, sigma=None, min_exposure=0, grasp_starts=1):
        kw = dict(sigma=sigma, grasp_starts=grasp_starts)
        self.opt = make_scheduler("subset", min_exposure=min_exposure, **kw)
        self.free = make_scheduler("free", min_exposure=min_exposure, **kw)
        self.pattern = make_scheduler("subset", **kw)
        self.fixed = make_scheduler("fixed_week", rest_rule=False, **kw)
        self.subweek = make_scheduler("subset_week", rest_rule=False, **kw)
        self.score = make_scheduler("subset", **kw)


def rank_slates(rho):
    """The 2024 televised slate and the full 2024 schedule mapped onto this season's teams by preseason rank."""
    team_at_rank = np.argsort(-rho, kind="stable")
    return np.sort(team_at_rank[TV_RANK_PAIRS_2024], axis=1), np.sort(team_at_rank[ALL_RANK_PAIRS_2024], axis=1)


def reference_power(rho, tv_pairs, how=None):
    """Window reference power for the power caps: the rank-mapped 2024 slate's power, or the fixed 2024 values."""
    if (how or SIM["cap_reference"]) == "absolute_2024":
        return INV.Ptot.copy()
    return np.bincount(INV.pos_win[HIST_POS], weights=rho[tv_pairs].sum(1), minlength=len(INV.Ptot))


def score_fixed(sch, rho, pairs, positions, ref):
    saved = sch.c["matchup_mode"]
    sch.c["matchup_mode"] = "subset"
    sch._prepare(np.asarray(rho, float), np.asarray(pairs, int), None, ref_power=ref)
    sch.c["matchup_mode"] = saved
    return sch.evaluate(list(zip(range(len(pairs)), positions)))[1]


def tv_stats(res, rho):
    t = res.table
    on = np.zeros(len(rho), bool)
    if len(t):
        on[[TID_SIM[x] for x in t.team1]] = True
        on[[TID_SIM[x] for x in t.team2]] = True
    return dict(tv_games=len(t), never_on_tv=int((~on).sum()), mean_tv_power=t.game_power.mean() if len(t) else np.nan,
                marquee_games=int((t.game_power >= MARQUEE_POWER).sum()) if len(t) else 0)


def simulate_rep(rep, traj, policies, scheds, seasons=None, bench=False, free=True, pattern=True, cap_reference=None,
                 tv_rating=None, seed=SEED, detail=False):
    """One replication along a strength trajectory `traj` (seasons x teams). Returns (policy rows, benchmark rows)."""
    tv_rating = tv_rating or TV_RATING
    S = traj.shape[0] if seasons is None else seasons
    wp, wm = warmup_season(traj[0], rep, seed)
    for P in policies.values():
        P.setup(wp, wm)
        P.tie_rng = np.random.default_rng([seed, rep, 55])
    prow, brow = [], []
    for s in range(S):
        rho = traj[s]
        rho_tv = rho if (tv_rating == "current" or s == 0) else traj[s - 1]
        tv_pairs, all_pairs = rank_slates(rho_tv)
        ref = reference_power(rho_tv, tv_pairs, cap_reference)
        b = dict(rep=rep, season=s)
        b["A_rank"] = score_fixed(scheds.score, rho_tv, tv_pairs, HIST_POS, ref)
        b["A_team"] = score_fixed(scheds.score, rho_tv, TV_TEAM_PAIRS_2024, HIST_POS, ref)
        if bench and s % BENCH_EVERY == 0:
            b["B_rank"] = scheds.fixed.solve(rho_tv, pairs=tv_pairs, pair_week=WEEK_2024, ref_power=ref,
                                             start=list(zip(range(len(tv_pairs)), HIST_POS))).realized
            b["Dp_rank"] = scheds.subweek.solve(rho_tv, pairs=all_pairs, pair_week=ALL_WEEK_2024, ref_power=ref).realized
        if bench or free:
            b["Dw_rank"] = scheds.opt.solve(rho_tv, pairs=all_pairs, ref_power=ref, seed=seed + s).realized
        if free:
            b["F_max"] = scheds.free.solve(rho_tv, ref_power=ref, seed=seed + s).realized
        brow.append(b)
        z = game_noise(rep, s, seed=seed)
        for key, P in policies.items():
            rng = np.random.default_rng([seed, rep, s, P.rng_stream])
            pairs = P.schedule(rng)
            margin = rho[pairs[:, 0]] - rho[pairs[:, 1]] + SIGMA_GAME * z[pairs[:, 0], pairs[:, 1]]
            opt = scheds.opt.solve(rho_tv, pairs=pairs, ref_power=ref, seed=int(rng.integers(1 << 30)))
            row = dict(rep=rep, season=s, policy=key, setting=P.label(), optimized=opt.realized, linear=opt.linear,
                       feasible=not opt.stats["violations"], seats_filled=opt.stats["games"], sched_games=len(pairs),
                       min_games=int(np.bincount(pairs.ravel(), minlength=CTX.N).min()), **tv_stats(opt, rho_tv))
            if pattern:
                row["style2024"] = pattern_tv(scheds.pattern, rho_tv, pairs, SLOT_ORDER_2024, ref_power=ref).realized
            grp = pd.Series(rho).groupby(P.groups()).mean().sort_values(ascending=False)
            row.update({f"group{k + 1}_power": grp.iloc[k] for k in range(4)})
            if detail:
                row["groups"] = np.asarray(P.groups()).tolist()
                row["tv"] = [(TID_SIM[r.team1], TID_SIM[r.team2], r.medium, r.time, int(r.week), round(float(r.realized_view), 3))
                             for r in opt.table.itertuples()]
            g_before = np.asarray(P.groups()).copy()
            prow.append(row)
            P.update(pairs, margin)
            row["moved"] = int((np.asarray(P.groups()) != g_before).sum())
            row["jump2"] = int((np.abs(np.asarray(P.groups()) - g_before) >= 2).sum()) if isinstance(P, PromotionFixed) else 0
            row.update(getattr(P, "last_stats", {}))
    return prow, brow


def run_job(spec):
    """Run one replication described by a job specification (a plain dict, so it can be sent to worker processes)."""
    sch = Schedulers(grasp_starts=spec.get("grasp_starts", 1), **spec.get("sched", {}))
    pols = {key: POLICY_CLASSES[cls_key](CTX, **prm) for key, (cls_key, prm) in spec["policies"].items()}
    prow, brow = simulate_rep(spec["rep"], spec["traj"], pols, sch, **spec.get("sim", {}))
    for r in prow + brow:
        r.update(spec.get("tag", {}))
    return prow, brow


def _run_job_indexed(arg):
    k, spec = arg
    t0 = time.time()
    return k, run_job(spec), time.time() - t0


def n_workers():
    return int(os.environ.get("FBSVIEW_JOBS", min(os.cpu_count() or 1, 8)))


def start_method():
    return os.environ.get("FBSVIEW_START", "spawn" if sys.platform == "darwin" else "fork")


def run_jobs(jobs, name, mode, log=print):
    """Run a list of jobs, in parallel where possible. Each finished job is saved in outputs/cache/<name>_<mode>/ so an
    interrupted stage resumes where it stopped; the combined result is saved as outputs/cache/<name>_<mode>.pkl."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    final = CACHE_DIR / f"{name}_{mode}.pkl"
    if final.exists():
        log(f"[{name}] loaded cached results ({final.name})")
        return pd.read_pickle(final)
    part = CACHE_DIR / f"{name}_{mode}"
    part.mkdir(exist_ok=True)
    pending = [k for k in range(len(jobs)) if not (part / f"{k}.pkl").exists()]
    n_before = len(jobs) - len(pending)
    n_done = n_before
    workers = min(n_workers(), max(1, len(pending)))
    log(f"[{name}] {len(jobs)} jobs ({n_before} already saved); running {len(pending)} on {workers} worker(s)")
    t0 = time.time()

    def save(k, res, dt):
        nonlocal n_done
        pd.to_pickle(res, part / f"{k}.pkl")
        n_done += 1
        elapsed = time.time() - t0
        left = (len(jobs) - n_done) * elapsed / max(1, n_done - n_before)
        log(f"[{name}] {n_done}/{len(jobs)} done | job {dt:.0f}s | stage {elapsed / 60:.1f} min | about {left / 60:.0f} min left")

    if workers > 1:
        with mp.get_context(start_method()).Pool(workers) as pool:
            for k, res, dt in pool.imap_unordered(_run_job_indexed, [(k, jobs[k]) for k in pending], chunksize=1):
                save(k, res, dt)
    else:
        for k in pending:
            k, res, dt = _run_job_indexed((k, jobs[k]))
            save(k, res, dt)
    out = [pd.read_pickle(part / f"{k}.pkl") for k in range(len(jobs))]
    res = pd.DataFrame([r for o in out for r in o[0]]), pd.DataFrame([r for o in out for r in o[1]])
    pd.to_pickle(res, final)
    log(f"[{name}] {len(jobs)} jobs in {time.time() - t0:.0f}s")
    return res

