"""Run the full analysis: viewership model, 2024 season, team-strength model, simulation experiments, tables and figures.

    python run.py                      # standard run (50 seasons x 6 trajectories)
    python run.py --mode smoke         # a few minutes; checks that everything runs
    python run.py --mode quick         # reduced experiment sizes
    python run.py --rebuild-inputs     # rebuild the derived inputs in data/ from the source files first

Outputs go to outputs/tables, outputs/figures and outputs/results_summary.json; the log to outputs/run_<mode>.log.
Simulation stages are cached in outputs/cache/, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


class Logger:
    def __init__(self, path):
        self.file = open(path, "w")
        self.t0 = time.time()

    def __call__(self, *lines):
        for line in lines:
            for part in str(line).split("\n"):
                print(part, flush=True)
                self.file.write(part + "\n")
        self.file.flush()

    def stage(self, name):
        self(f"--- {name} finished at {time.time() - self.t0:.0f}s")


def _json_safe(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if hasattr(o, "item") and np.ndim(o) == 0:
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="standard", choices=["smoke", "quick", "standard", "extended"])
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: number of cores, at most 8)")
    ap.add_argument("--rebuild-inputs", action="store_true", help="rebuild the 2024 schedule, inventory and viewership coefficients")
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs", help="integer-programming solver")
    args = ap.parse_args()
    if args.jobs:
        os.environ["FBSVIEW_JOBS"] = str(args.jobs)
    os.environ["FBSVIEW_SOLVER"] = args.solver

    from fbsview.settings import OUTPUT_DIR, RUN_MODES, SMALL_MODES
    tables, figs = OUTPUT_DIR / "tables", OUTPUT_DIR / "figures"
    for d in (tables, figs):
        d.mkdir(parents=True, exist_ok=True)
    log = Logger(OUTPUT_DIR / f"run_{args.mode}.log")
    sizes = RUN_MODES[args.mode]
    small = args.mode in SMALL_MODES
    log(f"Mode {args.mode}: {sizes}")

    # Viewership model
    from fbsview import prepare
    if args.rebuild_inputs:
        schedule, inv = prepare.build_2024_inputs()
        log(f"Rebuilt 2024 schedule ({len(schedule)} games, {int(schedule.tv.sum())} televised) and inventory ({int(inv['Num Games'].sum())} seats)")
        prepare.write_viewership_inputs()
        log("Refit viewership model and wrote its coefficients to data/")
    coef_table, oos, predictions, fit_sample = prepare.fit_viewership_model()
    coef_table.to_csv(tables / "viewership_model_coefficients.csv", index_label="term")
    predictions.to_csv(tables / "viewership_2024_predictions.csv", index=False)

    import numpy as np
    import pandas as pd
    from fbsview import figures, inputs
    from fbsview.viewership import implied_effects
    shipped = pd.read_csv(inputs.data_path("coefficients")).set_index("term").Estimate
    log(f"Viewership model: N = {coef_table.loc['n_games', 'Estimate']:.0f}, {coef_table.loc['outliers_removed', 'Estimate']:.0f} outliers removed, "
        f"adjusted R2 {coef_table.loc['adjR2_after', 'Estimate']:.3f} ({coef_table.loc['adjR2_before', 'Estimate']:.3f} before), "
        f"smearing factor {coef_table.loc['smearing_factor', 'Estimate']:.3f}",
        f"Held-out 2024: {oos['games']} games, predicted {oos['predicted_total']:.1f}M vs observed {oos['observed_total']:.1f}M, "
        f"correlation of logs {oos['corr_log']:.2f}",
        f"Largest difference between the refit and data/{inputs.FILES['coefficients']}: "
        f"{(coef_table.Estimate - shipped.reindex(coef_table.index)).abs().max():.1e}")
    effects = pd.Series(implied_effects(inputs.COEF), name="value")
    effects.to_csv(tables / "viewership_implied_effects.csv", index_label="effect")
    log(effects.round(2).to_string())
    figures.viewership_predicted_vs_actual(predictions, figs)
    fit_counts = fit_sample.groupby("Year").medium.value_counts().unstack(fill_value=0)
    fit_counts.to_csv(tables / "viewership_sample_by_season.csv")
    log(*inputs.describe())
    log.stage("viewership model")

    # The 2024 season
    from fbsview import reference_season as ref
    from fbsview.scheduling import INV, N_SEATS
    from fbsview.settings import SCHEDULE_CONFIG
    log(INV.describe(), f"No 2023 FBS rating (conference median used): {ref.NEW_FBS_2024}",
        f"Actual 2024 slate: {ref.HIST.stats['games']} games, violations={ref.HIST.stats['violations']}, predicted {ref.HIST.realized:.1f}M "
        f"(observed {ref.OBS_2024:.1f}M for the same {ref.OBS_2024_GAMES} games)",
        f"2024-style rule on the actual 2024 schedule: {ref.style_rule_check():.1f}M",
        f"2024 selectivity: of the {ref.SELECTIVITY['televised']} most appealing games, {ref.SELECTIVITY['top_n_televised']} were televised; "
        f"median appeal rank of a televised game {ref.SELECTIVITY['median_rank']:.0f} of {ref.SELECTIVITY['games']}")
    ref.INVENTORY_WITH_POWER.to_csv(tables / "inventory_2024_with_power.csv", index=False)
    (tables / "schedule_config.json").write_text(json.dumps(SCHEDULE_CONFIG, indent=1))
    inv_df = ref.INVENTORY_WITH_POWER
    day = np.where(inv_df.NumDay == 7, "Saturday " + inv_df.Slot, np.where(inv_df.NumDay == 6, "Friday", "Sunday-Thursday"))
    inv_summary = inv_df.assign(day=day).groupby("day").agg(windows=("Num Games", "size"), broadcast=("Num Broadcast", "sum"),
                                                           espn=("Num ESPN", "sum"), other_cable=("Num Other Cable", "sum"),
                                                           seats=("Num Games", "sum"))
    inv_summary.loc["Total"] = inv_summary.sum()
    inv_summary.to_csv(tables / "inventory_summary.csv")
    scenarios, _ = ref.replay_2024()
    scenarios.to_csv(tables / "scenario_results_2024.csv", index=False)
    log(scenarios.round(1).to_string(index=False))
    quality = pd.DataFrame()
    if not small:
        quality = ref.heuristic_quality()
        quality.to_csv(tables / "heuristic_quality_2024.csv", index=False)
        log(quality.round(2).to_string(index=False))
    log.stage("2024 season")

    # Team strength
    from fbsview import team_strength as ts
    from fbsview.settings import SEED
    validation, samples = ts.validate()
    ts.DYN_FIT_TABLE.to_csv(tables / "team_strength_moments.csv", index=False)
    validation.to_csv(tables / "team_strength_validation.csv", index=False)
    log(f"Panel: {ts.PANEL65.shape[1]} programs rated in all 65 seasons 1960-2024", ts.DYN_FIT_TABLE.round(3).to_string(index=False),
        f"Parameters: { {k: ts.DYN[k] for k in ('phi', 'sigma_eps', 'sigma_mu', 'alpha', 'anchor_weight')} }",
        f"Programs with fewer than {ts.MIN_SEASONS} FBS seasons in 2011-2024 (long-run level = conference mean): {ts.SHORT_HISTORY}",
        validation.round(3).T.to_string(header=False))
    figures.team_strength_validation(samples, figs)
    naive = ts.simulate_power(ts.RHO_INIT, ts.LONG_RUN, 60, 20, seed=SEED, start="naive")
    hist = ts.simulate_power(ts.RHO_INIT, ts.LONG_RUN, 60, 20, seed=SEED)
    top10 = lambda s: np.sort(s, axis=2)[:, :, -10:].mean(axis=(0, 2))
    figures.team_strength_startup(naive.std(2).mean(0), hist.std(2).mean(0), top10(naive), top10(hist), ts.TARGET_SD, figs)
    trace = {}
    one = ts.simulate_power(ts.RHO_INIT, ts.LONG_RUN, 60, 1, seed=SEED, trace=trace)
    k = int(np.argmin(np.abs(ts.LONG_RUN - 10)))
    figures.simulated_program(np.array(trace["target"])[:, 0, k], np.array(trace["baseline"])[:, 0, k], one[0, :, k] - 55, figs)
    log.stage("team strength")

    # Policies and simulation
    from fbsview import experiments
    from fbsview.policies import tier_sizes
    from fbsview.simulation import CTX, policy_checks
    spearman, lines = policy_checks()
    log(f"Results-based rating after one warm-up season vs true strength: Spearman {spearman:.2f}",
        f"Tier sizes, n = 12: {tier_sizes(CTX.N, 12)} | n = 8: {tier_sizes(CTX.N, 8)}", *lines)
    st = experiments.RunState(args.mode, sizes, small, tables, figs, log)
    for stage in experiments.STAGES:
        stage(st)
        log.stage(stage.__name__)

    # Summary
    s = st.summary
    s["viewership_model"] = {k: inputs.COEF[k] for k in ("smearing_factor", "n_games", "outliers_removed", "adjR2_before", "adjR2_after")}
    s["viewership_model"]["coefficients"] = {k: v for k, v in inputs.COEF.items() if k not in s["viewership_model"]}
    s["viewership_model"]["out_of_sample_2024"] = json.loads(inputs.data_path("out_of_sample").read_text())
    s["viewership_model"]["implied_effects"] = effects.to_dict()
    s["season_2024"] = dict(seats=N_SEATS, predicted_actual_slate=ref.HIST.realized, observed=ref.OBS_2024, selectivity=ref.SELECTIVITY,
                            scenarios=scenarios.round(2).to_dict("records"), heuristic_quality=quality.to_dict("records"))
    s["team_strength"] = dict(params={k: ts.DYN[k] for k in ("phi", "sigma_eps", "sigma_mu", "alpha", "anchor_weight")},
                              moments=ts.DYN_FIT_TABLE.round(3).to_dict("records"), validation=validation.round(3).to_dict("records")[0],
                              short_history=ts.SHORT_HISTORY, warmup_spearman=spearman)
    s["tier_sizes_n12"] = tier_sizes(CTX.N, 12)
    s["elapsed_s"] = time.time() - log.t0
    (OUTPUT_DIR / "results_summary.json").write_text(json.dumps(_json_safe(s), indent=1, default=str))
    t = st.comparison
    log(t[["policy", "as 2024 (M)", "optimal (M)", "optimal vs SQ %", "value of scheduling %", "vs A %"]].round(1).to_string(index=False),
        f"A = {s['A_mean']:.1f}M, F = {s['F_mean']:.1f}M (+{s['F_vs_A_pct']:.1f}% vs A)")
    log.stage("summary")


if __name__ == "__main__":
    main()
