"""Simulation experiments: tuning, the main experiment, mobility, alternative fluid tables, the tier-winner bonus sweep
and robustness checks. Each function adds its results to the shared run state and writes its tables."""
import json
import time

import numpy as np
import pandas as pd

from . import figures
from .policies import SEASON_GAMES, WEIGHT_PROFILES
from .scheduling import N_SEATS
from .settings import SEED
from .simulation import run_jobs
from .team_strength import LONG_RUN, RHO_INIT, simulate_power

NAMES = {"status_quo": "Status quo", "bowl_games": "In-season Bowl games", "conference_tiers": "Conference tiers",
         "promotion_fixed": "Promotion-style, fixed", "promotion_fluid": "Promotion-style, fluid"}
MAIN_POLICIES = list(NAMES)
ALTERNATIVES = MAIN_POLICIES[1:]


class RunState:
    """Run settings, intermediate results and the summary dictionary written at the end."""

    def __init__(self, mode, sizes, small, tables_dir, figures_dir, log):
        self.mode, self.run, self.small = mode, sizes, small
        self.tables, self.figures, self.log = tables_dir, figures_dir, log
        self.summary = {"run_mode": mode, "run": sizes, "seed": SEED, "tv_rating": "previous", "inventory_seats": N_SEATS}
        self.best = {"status_quo": ("status_quo", {})}

    def jobs(self, jobs, name):
        for j in jobs:
            j.setdefault("grasp_starts", self.run["grasp_starts"])
        return run_jobs(jobs, name, self.mode, log=self.log)

    def save(self, df, name, **kw):
        df.to_csv(self.tables / name, **({"index": False} | kw))


def index_table(raw):
    """Index against the status quo on the same seasons: ratio of mean viewership, plus summary statistics."""
    sq = raw[raw.cand == "status_quo"].set_index(["rep", "season"])[["optimized", "style2024"]]
    d = raw[raw.cand != "status_quo"].join(sq.rename(columns=lambda c: "sq_" + c), on=["rep", "season"])
    g = d.groupby("cand", sort=False)
    out = g.agg(policy=("policy", "first"), setting=("setting", "first"), viewers=("optimized", "mean"), sq_viewers=("sq_optimized", "mean"),
                v24=("style2024", "mean"), sq_v24=("sq_style2024", "mean"), never_on_tv=("never_on_tv", "mean"),
                marquee=("marquee_games", "mean"), min_games=("min_games", "min"),
                moved=("moved", lambda x: x[d.loc[x.index, "season"] > 0].mean()))
    out["index_opt"] = 100 * out.viewers / out.sq_viewers
    out["index_2024tv"] = 100 * out.v24 / out.sq_v24
    d["idx"] = 100 * d.optimized / d.sq_optimized
    out["se"] = g.apply(lambda x: x.idx.groupby(x.rep).mean().std(ddof=1) / np.sqrt(x.rep.nunique()) if x.rep.nunique() > 1 else np.nan)
    return out.reset_index()


def candidate_jobs(traj, reps, cands):
    jobs = []
    for r in reps:
        jobs.append(dict(rep=r, traj=traj[r], policies={"status_quo": ("status_quo", {})}, sim=dict(free=False), tag=dict(cand="status_quo")))
        for name, (cls, prm) in cands.items():
            jobs.append(dict(rep=r, traj=traj[r], policies={cls: (cls, prm)}, sim=dict(free=False), tag=dict(cand=name)))
    return jobs


def points_name(prm):
    return f"L {prm['level']:g}, Q {prm['place']:g}, {prm['weights'].split(' (')[0]}, n {prm['n']}"


def tune_policies(st):
    """Grid search over the settings of in-season Bowl games, conference tiers and fixed promotion."""
    grid = {
        "bowl_games": [dict(k=k) for k in (1, 2, 3, 4)],
        "conference_tiers": [dict(c=c, m=m) for c in (1, 2, 3, 4) for m in (1, 2, 3, "re-sort")],
        "promotion_fixed": [dict(n=n, p=p, fill=f) for n in (6, 8, 10, 12) for p in (1, 2, 3, "re-sort") for f in ("nearest", "adjacent_random")],
    }
    if st.small:
        grid = {"bowl_games": [dict(k=3), dict(k=4)], "conference_tiers": [dict(c=4, m="re-sort"), dict(c=4, m=1)],
                "promotion_fixed": [dict(n=12, p=3, fill="adjacent_random"), dict(n=8, p=2, fill="nearest"),
                                    dict(n=12, p="re-sort", fill="adjacent_random")]}
    st.tuning_traj = simulate_power(RHO_INIT, LONG_RUN, st.run["doe_seasons"], max(3, st.run["doe_reps"] + 1), seed=SEED + 1)
    jobs = []
    for r in range(st.run["doe_reps"]):
        jobs.append(dict(rep=r, traj=st.tuning_traj[r], policies={"status_quo": ("status_quo", {})}, sim=dict(free=False),
                         tag=dict(cand="status_quo")))
        for key, settings in grid.items():
            for prm in settings:
                jobs.append(dict(rep=r, traj=st.tuning_traj[r], policies={key: (key, prm)}, sim=dict(free=False),
                                 tag=dict(cand=key + "|" + json.dumps(prm))))
    raw, _ = st.jobs(jobs, "tuning")
    doe = index_table(raw)
    st.save(doe, "tuning_policy_settings.csv")
    st.summary["tuning"] = {}
    for key in grid:
        sub = doe[doe.policy == key].sort_values("index_opt", ascending=False)
        st.best[key] = (key, json.loads(sub.iloc[0].cand.split("|", 1)[1]))
        st.summary["tuning"][key] = sub[["setting", "index_opt", "index_2024tv"]].round(2).to_dict("records")
        st.log(f"{NAMES[key]}: best {sub.iloc[0].setting} -> {sub.iloc[0].index_opt:.1f}")
        st.log(sub.head(8)[["setting", "index_opt", "index_2024tv", "never_on_tv", "min_games"]].round(2).to_string(index=False))
    figures.tuning_fixed_promotion(doe, st.figures)


def tune_fluid(st):
    """Two-stage search over points tables for fluid promotion, on the tuning trajectories."""
    fixed_best = ("promotion_fixed", dict(st.best["promotion_fixed"][1]))
    levels, places = ([0, 6], [0.5]) if st.small else ([0, 2, 4, 6, 8, 12], [0, 0.5, 1])
    cands1 = {"fixed: " + json.dumps(fixed_best[1]): fixed_best}
    for lv in levels:
        for pl in places:
            for wp in (WEIGHT_PROFILES if not st.small else ["last season only"]):
                prm = dict(n=12, level=lv, place=pl, weights=wp, fill="adjacent_random")
                cands1[points_name(prm)] = ("promotion_fluid", prm)
    raw1, _ = st.jobs(candidate_jobs(st.tuning_traj, range(st.run["doe_reps"]), cands1), "fluid_stage1")
    s1 = index_table(raw1)
    s1["kind"] = np.where(s1.cand.str.startswith("fixed"), "fixed", "points")
    st.prm1 = {k: v[1] for k, v in cands1.items()}
    for col in ("level", "place", "weights", "n"):
        s1[col] = s1.cand.map(lambda c: st.prm1[c].get(col, np.nan))
    st.save(s1, "tuning_fluid_stage1.csv")
    fixed_idx = s1.loc[s1.kind == "fixed", "index_opt"].iloc[0]
    top1 = s1[s1.kind == "points"].sort_values("index_opt", ascending=False)
    by_level = s1[s1.kind == "points"].groupby("level").index_opt.agg(["mean", "max"])
    st.log(f"Fluid stage 1: {len(cands1)} settings; fixed promotion {fixed_idx:.2f}")
    st.log(top1.head(10)[["cand", "index_opt", "index_2024tv", "moved", "marquee"]].round(2).to_string(index=False))
    st.summary["fluid_stage1"] = dict(fixed=round(float(fixed_idx), 2), by_level=by_level.round(2).to_dict("index"),
                                      top=top1.head(10)[["cand", "index_opt", "moved"]].round(2).to_dict("records"))
    figures.tuning_fluid_stage1(s1, by_level, fixed_idx, st.figures)
    st.stage1 = s1

    b1 = st.prm1[top1.iloc[0].cand]
    lv_grid = sorted({max(0, b1["level"] + d) for d in (-1, 0, 1)})
    pl_grid = sorted({max(0, b1["place"] + d) for d in (-0.25, 0, 0.25)})
    cands2 = {"fixed: " + json.dumps(fixed_best[1]): fixed_best}
    for n in ((8, 10, 12, 16) if not st.small else (12,)):
        for lv in lv_grid:
            for pl in pl_grid:
                prm = dict(n=n, level=lv, place=pl, weights=b1["weights"], fill="adjacent_random")
                cands2[points_name(prm)] = ("promotion_fluid", prm)
    raw2, _ = st.jobs(candidate_jobs(st.tuning_traj, range(st.run["doe_reps"]), cands2), "fluid_stage2")
    s2 = index_table(raw2)
    prm2 = {k: v[1] for k, v in cands2.items()}
    for col in ("level", "place", "n"):
        s2[col] = s2.cand.map(lambda c: prm2[c].get(col, np.nan))
    st.save(s2, "tuning_fluid_stage2.csv")
    top2 = s2[~s2.cand.str.startswith("fixed")].sort_values("index_opt", ascending=False)
    st.best["promotion_fluid"] = ("promotion_fluid", prm2[top2.iloc[0].cand])
    st.log(top2.head(10)[["cand", "index_opt", "se", "moved"]].round(2).to_string(index=False))
    st.log(f"Selected fluid table: {points_name(st.best['promotion_fluid'][1])}")
    st.summary["fluid_stage2"] = dict(n_settings=len(cands2), best_by_n=top2.groupby("n").index_opt.max().round(2).to_dict(),
                                      selected=st.best["promotion_fluid"][1], selected_index=round(float(top2.iloc[0].index_opt), 2))
    st.summary["tuned"] = {k: v[1] for k, v in st.best.items() if k != "status_quo"}


def main_experiment(st):
    """Status quo and every tuned policy on the main trajectories, with every benchmark."""
    t0 = time.time()
    st.main_traj = simulate_power(RHO_INIT, LONG_RUN, st.run["seasons"], st.run["reps"], seed=SEED + 2)
    st.policies = {k: st.best[k] for k in MAIN_POLICIES}
    main, bench = st.jobs([dict(rep=r, traj=st.main_traj[r], policies=st.policies, sim=dict(bench=True, detail=True))
                           for r in range(st.run["reps"])], "main")
    st.log(f"Main experiment: {len(main)} policy-seasons in {time.time() - t0:.0f}s; all feasible: {main.feasible.all()}; "
           f"every team 12 games: {(main.min_games == SEASON_GAMES).all()}; every slate filled: {(main.seats_filled == N_SEATS).all()}")
    st.save(main.drop(columns=[c for c in ("groups", "tv") if c in main]), "main_experiment_seasons.csv")
    st.save(bench, "main_benchmarks_seasons.csv")
    w = main.pivot_table(index=["rep", "season"], columns="policy", values=["style2024", "optimized"])
    w.columns = [f"{a}:{b}" for a, b in w.columns]
    st.main, st.bench, st.wide = main, bench, w.join(bench.set_index(["rep", "season"]))
    st.summary["main_checks"] = dict(feasible=bool(main.feasible.all()), twelve_games=bool((main.min_games == SEASON_GAMES).all()),
                                     all_seats=bool((main.seats_filled == N_SEATS).all()), policy_seasons=int(len(main) / len(st.policies)))


def policy_comparison(st):
    """Mean viewership per season by policy, televised as in 2024 and optimally, and the value of scheduling."""
    W, main = st.wide, st.main
    C, D = W["style2024:status_quo"], W["optimized:status_quo"]
    rows = []
    for k in st.policies:
        E0, E = W[f"style2024:{k}"], W[f"optimized:{k}"]
        idx = 100 * E / D
        rows.append({"policy": NAMES[k], "setting": main[main.policy == k].setting.iloc[0],
                     "as 2024 (M)": E0.mean(), "as 2024 vs SQ %": 100 * (E0.mean() / C.mean() - 1),
                     "optimal (M)": E.mean(), "optimal vs SQ %": 100 * (E.mean() / D.mean() - 1),
                     "value of scheduling %": 100 * (E.mean() / E0.mean() - 1), "vs A %": 100 * (E.mean() / W.A_rank.mean() - 1),
                     "mean per-season index": idx.mean(), "seasons beating SQ %": 100 * (E > D).mean() if k != "status_quo" else np.nan,
                     "index p10": idx.quantile(.1), "index p90": idx.quantile(.9),
                     "marquee games": main[main.policy == k].marquee_games.mean(), "never on TV": main[main.policy == k].never_on_tv.mean()})
    table = pd.DataFrame(rows)
    st.save(table, "policy_comparison.csv")
    st.log(table.drop(columns="setting").round(2).T.to_string(header=False))
    dfl = 100 * (W["optimized:promotion_fluid"] - W["optimized:promotion_fixed"]) / W["optimized:status_quo"]
    st.comparison = table
    st.summary["policy_comparison"] = table.round(2).to_dict("records")
    st.summary["A_mean"], st.summary["F_mean"] = float(W.A_rank.mean()), float(W.F_max.mean())
    st.summary["F_vs_A_pct"] = 100 * (W.F_max.mean() / W.A_rank.mean() - 1)
    st.summary["SQ_style_vs_A_pct"] = 100 * (C.mean() / W.A_rank.mean() - 1)
    st.summary["fluid_minus_fixed"] = dict(mean_index_pts=float(dfl.mean()), fluid_ahead_pct=float(100 * (dfl > 0).mean()))


def decomposition(st):
    """From the 2024 slate to the ceiling, one freedom at a time, on the seasons where every benchmark was computed."""
    W = st.wide
    sub = W.dropna(subset=["B_rank", "Dp_rank"])
    ladder = ([("A", "A_rank"), ("A'", "A_team"), ("B", "B_rank"), ("D'", "Dp_rank"), ("Dw", "Dw_rank"), ("C", "style2024:status_quo"),
               ("D", "optimized:status_quo")] + [(f"E0 {NAMES[k]}", f"style2024:{k}") for k in ALTERNATIVES]
              + [(f"E {NAMES[k]}", f"optimized:{k}") for k in ALTERNATIVES] + [("F", "F_max")])
    st.save(pd.DataFrame([{"rung": lab, "col": c, "mean_viewers_M": sub[c].mean(), "index_A=100": 100 * sub[c].mean() / sub.A_rank.mean()}
                          for lab, c in ladder]), "benchmark_ladder.csv")
    paths = {}
    for k in ("promotion_fixed", "promotion_fluid"):
        steps = [("A->B re-slot within week", "A_rank", "B_rank"), ("B->D' choose TV games", "B_rank", "Dp_rank"),
                 ("D'->Dw free the calendar", "Dp_rank", "Dw_rank"), ("Dw->D simulated status quo", "Dw_rank", "optimized:status_quo"),
                 (f"D->E {NAMES[k]}", "optimized:status_quo", f"optimized:{k}"), ("E->F to the ceiling", f"optimized:{k}", "F_max")]
        tot = np.log(sub[f"optimized:{k}"].mean() / sub.A_rank.mean())
        paths[k] = pd.DataFrame([{"step": s, "from_M": sub[a].mean(), "to_M": sub[b].mean(), "gain %": 100 * (sub[b].mean() / sub[a].mean() - 1),
                                  "share of A->E log gain %": 100 * np.log(sub[b].mean() / sub[a].mean()) / tot if b != "F_max" else np.nan}
                                 for s, a, b in steps])
        st.save(paths[k], f"decomposition_path_{k}.csv")
        st.log(f"Path to {NAMES[k]} ({len(sub)} season-replications; A = {sub.A_rank.mean():.1f}M, total +{100 * (np.exp(tot) - 1):.1f}%)")
        st.log(paths[k].round(1).to_string(index=False))
    st.summary["decomposition"] = dict(n=len(sub), A=float(sub.A_rank.mean()), A_full=float(W.A_rank.mean()),
                                       paths={k: v.round(2).to_dict("records") for k, v in paths.items()})
    figures.waterfall(paths["promotion_fixed"], st.figures)


def season_figures(st):
    mech = figures.season_figures(st.wide, st.main, st.policies, ALTERNATIVES, NAMES, st.figures)
    st.summary["top_groups"] = mech


def mobility(st):
    """Movement between tiers, access to the top tier and who is televised under each promotion-style variant."""
    main = st.main

    def one(k):
        m = main[main.policy == k]
        before_last = m.season < main.season.max()
        out = dict(teams_changing_per_season=float(m[before_last].moved.mean()), jump2_per_season=float(m[before_last].jump2.mean()))
        reach, stays, share_top, share_top_bc, share_low = [], [], [], [], []
        for _, rr in m.groupby("rep"):
            rr = rr.sort_values("season")
            G = np.array(rr.groups.tolist())
            top = G == 0
            reach.append(int(top.any(0).sum()))
            for t in range(G.shape[1]):
                run = 0
                for v in top[:, t]:
                    if v:
                        run += 1
                    elif run:
                        stays.append(run)
                        run = 0
                if run:
                    stays.append(run)
            tv = [(s, i, j, md) for s, rows_ in enumerate(rr.tv) for (i, j, md, *_x) in rows_]
            bt = np.array([min(G[s][i], G[s][j]) for s, i, j, _ in tv])
            bc = np.array([md == "broadcast" for *_x, md in tv])
            share_top.append(100 * (bt == 0).mean())
            share_top_bc.append(100 * (bt[bc] == 0).mean())
            share_low.append(100 * (bt >= 3).mean())
        out.update(programs_reaching_top=float(np.mean(reach)), median_top_stay=float(np.median(stays)),
                   tv_better_team_tier1_pct=float(np.mean(share_top)), broadcast_better_team_tier1_pct=float(np.mean(share_top_bc)),
                   tv_better_team_tier4plus_pct=float(np.mean(share_low)), never_on_tv=float(m.never_on_tv.mean()))
        return out

    st.summary["mobility"] = {k: one(k) for k in ("promotion_fixed", "promotion_fluid")}
    st.summary["never_on_tv_status_quo"] = float(main[main.policy == "status_quo"].never_on_tv.mean())
    table = pd.DataFrame(st.summary["mobility"])
    st.save(table, "promotion_mobility.csv", index=True)
    st.log(table.round(2).to_string())


def fluid_alternatives(st):
    """Two further points tables from the stage-1 plateau, run on the main trajectories."""
    pl1 = st.stage1[st.stage1.kind == "points"]
    plateau = pl1[pl1.index_opt >= pl1.index_opt.max() - 0.5]
    alt = {"most movement on the plateau": ("promotion_fluid", st.prm1[plateau.sort_values("moved", ascending=False).iloc[0].cand]),
           "median movement on the plateau": ("promotion_fluid", st.prm1[plateau.iloc[(plateau.moved - plateau.moved.median()).abs().argsort()].iloc[0].cand])}
    jobs = [dict(rep=r, traj=st.main_traj[r], policies={"promotion_fluid": spec}, sim=dict(free=False, detail=True), tag=dict(cand=name))
            for r in range(st.run["reps"]) for name, spec in alt.items()]
    res, _ = st.jobs(jobs, "fluid_alternatives")
    rows = []
    for name, spec in alt.items():
        s_ = res[res.cand == name].set_index(["rep", "season"])
        tops = []
        for _, rr in res[res.cand == name].groupby("rep"):
            G = np.array(rr.sort_values("season").groups.tolist())
            tops.append(int((G == 0).any(0).sum()))
        seasons = s_.index.get_level_values("season")
        rows.append(dict(table=name, setting=points_name(spec[1]), viewers=s_.optimized.mean(),
                         vs_sq_pct=100 * (s_.optimized.mean() / st.wide["optimized:status_quo"].mean() - 1),
                         teams_moving=s_[seasons < seasons.max()].moved.mean(), jump2=s_[seasons < seasons.max()].jump2.mean(),
                         programs_reaching_top=float(np.mean(tops))))
    table = pd.DataFrame(rows)
    st.save(table, "fluid_alternative_tables.csv")
    st.log(table.round(2).to_string(index=False))
    st.summary["fluid_alternatives"] = table.round(2).to_dict("records")


def tier_winner_bonus(st):
    """Bonus points for finishing first in one's tier, added to the tuned fluid table."""
    base = dict(st.best["promotion_fluid"][1])
    bonuses = [0, 12] if st.small else [0, 3, 6, 9, 12, 18, 24, 36]
    jobs = []
    for r in range(st.run["rob_reps"]):
        jobs.append(dict(rep=r, traj=st.main_traj[r], policies={"status_quo": ("status_quo", {})}, sim=dict(free=False), tag=dict(bonus=-1)))
        for b in bonuses:
            jobs.append(dict(rep=r, traj=st.main_traj[r],
                             policies={"promotion_fluid_bonus": ("promotion_fluid_bonus", {**base, "champ": float(b)})},
                             sim=dict(free=False), tag=dict(bonus=b)))
    ch, _ = st.jobs(jobs, "tier_winner_bonus")
    sqc = ch[ch.bonus == -1].set_index(["rep", "season"])[["optimized"]]
    dc = ch[ch.bonus >= 0].join(sqc.rename(columns=lambda c: "sq_" + c), on=["rep", "season"])
    dc["idx"] = 100 * dc.optimized / dc.sq_optimized
    base0 = dc[dc.bonus == 0].set_index(["rep", "season"]).idx
    dc["diff0"] = dc.idx.to_numpy() - base0.reindex(pd.MultiIndex.from_frame(dc[["rep", "season"]])).to_numpy()
    rows = []
    for b, g in dc.groupby("bonus"):
        later = g[g.season > 0]
        se = g.diff0.std(ddof=1) / np.sqrt(len(g)) if b else 0.0
        rows.append(dict(bonus=b, viewers_M=g.optimized.mean(), index_opt=100 * g.optimized.mean() / g.sq_optimized.mean(),
                         change_vs_no_bonus=g.diff0.mean(), se=se, teams_moving=later.moved.mean(),
                         winners_promoted_pct=100 * later.winner_promoted.mean(), winners_jump2_pct=100 * later.winner_jump2.mean()))
    table = pd.DataFrame(rows)
    st.save(table, "tier_winner_bonus_sweep.csv")
    st.log(f"Tier-winner bonus on {points_name(base)}:")
    st.log(table.round(2).to_string(index=False))
    figures.tier_winner_bonus(table, st.figures)
    st.summary["tier_winner_bonus"] = dict(base=base, rows=table.round(2).to_dict("records"))


def robustness(st):
    """The main comparison under alternative scheduling and information assumptions."""
    arms = {
        "baseline": dict(),
        "cap 0%": dict(sched=dict(sigma=1.0)),
        "cap 10%": dict(sched=dict(sigma=1.10)),
        "no cap": dict(sched=dict(sigma="none")),
        "cap at absolute 2024 values": dict(sim=dict(cap_reference="absolute_2024")),
        "every team televised at least once": dict(sched=dict(min_exposure=1)),
        "audience and schedulers use this season's ratings": dict(sim=dict(tv_rating="current")),
    }
    jobs = [dict(rep=r, traj=st.main_traj[r], policies=st.policies, sched=spec.get("sched", {}), sim=dict(spec.get("sim", {})), tag=dict(arm=arm))
            for arm, spec in arms.items() for r in range(st.run["rob_reps"])]
    rp, rb = st.jobs(jobs, "robustness")
    rows = []
    for arm in arms:
        p = rp[rp.arm == arm].pivot_table(index=["rep", "season"], columns="policy", values=["style2024", "optimized"])
        p.columns = [f"{a}:{b}" for a, b in p.columns]
        p = p.join(rb[rb.arm == arm].set_index(["rep", "season"])[["A_rank", "F_max"]])
        row = {"assumption": arm, "A": p.A_rank.mean(), "SQ optimal (M)": p["optimized:status_quo"].mean(), "F": p.F_max.mean(),
               "value of scheduling %": 100 * (p["optimized:status_quo"].mean() / p["style2024:status_quo"].mean() - 1)}
        for k in ALTERNATIVES:
            row[f"{NAMES[k]} %"] = 100 * (p[f"optimized:{k}"].mean() / p["optimized:status_quo"].mean() - 1)
        row["no broadcast (SQ)"] = rp[(rp.arm == arm) & (rp.policy == "status_quo")].never_on_tv.mean()
        row["all feasible"] = bool(rp[rp.arm == arm].feasible.all())
        rows.append(row)
    table = pd.DataFrame(rows)
    st.save(table, "robustness.csv")
    st.log(table.round(2).to_string(index=False))
    st.summary["robustness"] = table.round(2).to_dict("records")


STAGES = [tune_policies, tune_fluid, main_experiment, policy_comparison, decomposition, season_figures, mobility,
          fluid_alternatives, tier_winner_bonus, robustness]
