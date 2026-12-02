"""The 2024 reference season: teams, schedule, the televised slate and its placement in the broadcast inventory.

The 134 programs play in their 2024 conferences; preseason ratings are the 2023 year-end ratings. Kennesaw St., new to
FBS in 2024 and without a 2023 FBS rating, takes the median of its conference. This module also fixes each window's
reference power (the total preseason power of the games televised there in 2024), which sets the window power caps.
"""
import numpy as np
import pandas as pd

from .inputs import GAMES_2024, INVENTORY_DF, POWER_DF, observed_viewership_2024
from .scheduling import INV, SeasonScheduler, ScheduleResult, matchup_appeal, pattern_tv
from .settings import ALIGN_2024, MEDIA, SCHEDULE_CONFIG, SEED, TIMES, scenario_constraints

TEAMS_2024 = [t for g in ALIGN_2024.values() for t in g]
CONF_2024 = {t: k for k, g in ALIGN_2024.items() for t in g}
_tid24 = {t: k for k, t in enumerate(TEAMS_2024)}
_pw23 = POWER_DF[POWER_DF.Year == 2023].set_index("Team")["Power"]
NEW_FBS_2024 = [t for t in TEAMS_2024 if t not in _pw23.index]
_conf_median = pd.Series({t: _pw23.get(t, np.nan) for t in TEAMS_2024}).groupby(pd.Series(CONF_2024)).median()
RHO_2023 = np.array([_pw23.get(t, _conf_median[CONF_2024[t]]) for t in TEAMS_2024])

_g = GAMES_2024
assert _g.Team1.isin(_tid24).all() and _g.Team2.isin(_tid24).all()
ALL_PAIRS_2024 = np.sort(np.array([[_tid24[a], _tid24[b]] for a, b in zip(_g.Team1, _g.Team2)]), axis=1)
ALL_WEEK_2024 = _g.Week.to_numpy()
TV_MASK_2024 = _g.tv.to_numpy().astype(bool)
PAIRS_2024 = ALL_PAIRS_2024[TV_MASK_2024]
WEEK_2024 = ALL_WEEK_2024[TV_MASK_2024]
DAY_2024 = _g.NumDay.to_numpy()[TV_MASK_2024]
MED_2024 = np.array([MEDIA.index(m) for m in _g.medium[TV_MASK_2024]])
SLOT_2024 = _g.slot.to_numpy()[TV_MASK_2024]

_pos_index = {(INV.week[INV.pos_win[p]], INV.day[INV.pos_win[p]], TIMES[INV.pos_time[p]], INV.pos_med[p]): p for p in range(INV.S)}
HIST_ASSIGN = [(i, _pos_index[(WEEK_2024[i], DAY_2024[i], SLOT_2024[i], MED_2024[i])]) for i in range(len(PAIRS_2024))]
assert (np.bincount([p for _, p in HIST_ASSIGN], minlength=INV.S) == INV.pos_cap).all(), "2024 slate does not fill the inventory"
HIST_POS = np.array([p for _, p in HIST_ASSIGN])
INV.Ptot[:] = np.bincount(INV.pos_win[HIST_POS], weights=RHO_2023[PAIRS_2024].sum(1), minlength=len(INV.Ptot))
INVENTORY_WITH_POWER = INVENTORY_DF.assign(**{"Total Power": INV.Ptot})

_hist_sched = SeasonScheduler(TEAMS_2024, CONF_2024, scenario_constraints("Actual 2024 slate"))
_hist_sched.tol = 1e-6
_hist_sched._prepare(RHO_2023, PAIRS_2024, WEEK_2024, DAY_2024, MED_2024)
_lin, _real, _tab = _hist_sched.evaluate(HIST_ASSIGN)
HIST = ScheduleResult(_tab, _lin, _real, dict(games=len(HIST_ASSIGN),
                                               violations=_hist_sched.audit(HIST_ASSIGN, np.ones(len(PAIRS_2024), bool))))
_hist_sched.tol = 1e-9
OBS_2024, OBS_2024_GAMES = observed_viewership_2024()

# Appeal rank (matchup terms of the viewership model) of every 2024 game, used by the 2024-style television rule.
_s_all = SeasonScheduler(TEAMS_2024, CONF_2024, scenario_constraints(None, matchup_mode="subset"))
_s_all._prepare(RHO_2023, ALL_PAIRS_2024, None)
_rank_all = np.empty(len(ALL_PAIRS_2024), int)
_rank_all[np.argsort(-matchup_appeal(_s_all), kind="stable")] = np.arange(len(ALL_PAIRS_2024))
_tv_rank = _rank_all[TV_MASK_2024]
SLOT_ORDER_2024 = [((r + 0.5) / len(ALL_PAIRS_2024), int(p_)) for r, p_ in sorted(zip(_tv_rank, HIST_POS))]
SELECTIVITY = dict(televised=len(PAIRS_2024), games=len(ALL_PAIRS_2024), top_n_televised=int((_tv_rank < len(PAIRS_2024)).sum()),
                   median_rank=float(np.median(_tv_rank) + 1))

# Preseason rank of each 2024 team: benchmark A maps the 2024 slate onto this season's teams by rank.
RANK_2024 = np.empty(len(TEAMS_2024), int)
RANK_2024[np.argsort(-RHO_2023, kind="stable")] = np.arange(len(TEAMS_2024))
TV_RANK_PAIRS_2024 = RANK_2024[PAIRS_2024]
ALL_RANK_PAIRS_2024 = RANK_2024[ALL_PAIRS_2024]


def style_rule_check():
    """Viewership of the 2024-style television rule applied to the actual 2024 schedule (compare with HIST)."""
    sch = SeasonScheduler(TEAMS_2024, CONF_2024, scenario_constraints(None, matchup_mode="subset"))
    return pattern_tv(sch, RHO_2023, ALL_PAIRS_2024, SLOT_ORDER_2024, pair_week=ALL_WEEK_2024).realized


def replay_2024():
    """The 2024 season replayed under each scheduling scenario. Returns (table, results by scenario)."""
    rows, results = [], {}
    for name in SCHEDULE_CONFIG["scenarios"]:
        cons = scenario_constraints(name)
        if cons["matchup_mode"] == "historical":
            results[name] = HIST
            rows.append(dict(scenario=name, games=HIST.stats["games"], realized_M=HIST.realized, gain_vs_2024=0.0,
                             feasible=not HIST.stats["violations"]))
            continue
        sch = SeasonScheduler(TEAMS_2024, CONF_2024, cons)
        mode = cons["matchup_mode"]
        kw = dict(pairs=ALL_PAIRS_2024, pair_week=ALL_WEEK_2024) if mode == "subset_week" else dict(pairs=PAIRS_2024, pair_week=WEEK_2024)
        if mode == "fixed_week":
            kw["start"] = HIST_ASSIGN
        if mode == "fixed_season":
            r0 = results["Same games, best slots within their weeks"].table
            kw["start"] = list(zip(r0.pair.astype(int), r0.pos.astype(int)))
        res = sch.solve(RHO_2023, seed=SEED, **kw)
        results[name] = res
        rows.append(dict(scenario=name, games=res.stats["games"], realized_M=res.realized,
                         gain_vs_2024=100 * (res.realized / HIST.realized - 1), feasible=not res.stats["violations"]))
    return pd.DataFrame(rows), results


def heuristic_quality():
    """Heuristic schedule against the bound of an integer program over a candidate pool, for the free-matchup scenarios.
    The integer program has a 60-second limit; if it finds no solution in that time, it is solved again with a longer limit."""
    out = []
    for name in ["Any matchups", "Any matchups within the 2024 conference limits"]:
        for limit in (60, 600):
            sch = SeasonScheduler(TEAMS_2024, CONF_2024, scenario_constraints(name), solver=dict(use_mip=True, top_k=120, mip_time_limit=limit))
            r = sch.solve(RHO_2023, seed=SEED)
            st = r.stats
            if st.get("mip_bound") is not None:
                break
        out.append(dict(scenario=name, heuristic_M=st["heuristic_linear"], final_M=r.linear, pool_vars=st.get("mip_vars"),
                        pool_bound_M=st.get("mip_bound"), heuristic_gap_pct=100 * (st.get("mip_bound", np.nan) / st["heuristic_linear"] - 1)))
    return pd.DataFrame(out)
