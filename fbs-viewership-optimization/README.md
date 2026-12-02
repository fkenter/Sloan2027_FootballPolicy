# Optimizing NCAA FBS Viewership: Scheduling and League Structure

This repository contains the code and data for a four-part analysis of regular-season college football (FBS) television
viewership:

1. **Viewership model.** A log-linear model of national television audiences, fit to FBS-vs-FBS broadcasts from
   2012–2023 and validated on the held-out 2024 season.
2. **Season scheduler.** An optimization model that fills every national broadcast seat of the 2024 inventory
   (401 seats in 109 windows) with the games that maximize predicted season viewership.
3. **Team-strength model.** A smoothed regime-switching AR(3) model of program ratings, estimated on 65 seasons of
   ratings (1960–2024).
4. **Policy simulation.** Fifty-season simulations comparing four matchup policies: the status quo, in-season Bowl
   games, conference tiers, and a promotion-style system with fixed or fluid promotion. Every simulated season is
   televised twice: as networks did in 2024, and optimally.

A single command reproduces every table and figure.

## Requirements

* Python 3.10 or later
* numpy, pandas, scipy (≥ 1.11, for the HiGHS integer-programming solver) and matplotlib

```bash
pip install -r requirements.txt
```

Gurobi is optional. If a licensed copy is installed, `--solver gurobi` uses it for the integer programs. The default
is SciPy/HiGHS.

## Running

```bash
python run.py --mode smoke      # a few minutes: checks that every stage runs
python run.py --mode quick      # about an hour: 12 seasons x 2 trajectories
python run.py                   # standard run: 50 seasons x 6 trajectories
```

| Mode | Main experiment | Tuning | Robustness | Typical time (8 workers) |
|---|---|---|---|---|
| `smoke` | 3 seasons × 1 | 2 seasons × 1, reduced grids | 1 trajectory | minutes |
| `quick` | 12 seasons × 2 | 8 seasons × 1, reduced grids | 1 trajectory | about 1 hour |
| `standard` | 50 seasons × 6 | 25 seasons × 2, full grids | 2 trajectories | about 14 hours |
| `extended` | 50 seasons × 20 | 30 seasons × 4, full grids | 5 trajectories | several days |

Reported results use `standard`. Options:

* `--jobs N`: number of worker processes (default: the number of cores, at most 8).
* `--rebuild-inputs`: rebuild the derived inputs in `data/` (2024 schedule, broadcast inventory, viewership
  coefficients) from the source files before running. The rebuilt schedule and inventory are identical to the
  shipped files. The refit coefficients agree with them to about 1e-10.
* `--solver {highs,gurobi}`.

Each simulation stage saves its results to `outputs/cache/` as it goes. If a run is interrupted, run the same command
again and it resumes where it stopped. Delete `outputs/cache/` to start from scratch. On macOS, `caffeinate -i python
run.py` keeps the machine awake during a long run.

All random numbers derive from one seed (2026, in `src/fbsview/settings.py`). Every policy faces the same game
outcomes and the same team-strength trajectories. The integer programs run under time limits, so on a slower or faster
machine a few 2024 replay scenarios can differ in the first decimal (under 0.1%). The heuristic-quality check solves two
large integer programs with a 60-second limit; if the solver finds no solution in that time, it retries with a
10-minute limit.

## Repository layout

```
run.py                         entry point
requirements.txt
src/fbsview/
    settings.py                paths, seeds, run sizes, 2024 conference alignment, scheduling constraints
    inputs.py                  loading of the input data
    prepare.py                 viewership-model fit; construction of the 2024 schedule and inventory
    viewership.py              viewership model used by the scheduler and the simulation
    scheduling.py              season television scheduler (heuristic with exact integer-programming repairs)
    reference_season.py        the 2024 season, its televised slate, and the 2024 replay scenarios
    team_strength.py           team-strength dynamics: estimation, calibration, simulation, validation
    policies.py                matchup policies and season fixtures
    simulation.py              season-by-season simulation and benchmarks; parallel job runner with caching
    experiments.py             tuning, main experiment, decomposition, mobility, bonus sweep, robustness
    figures.py                 figures
data/                          inputs (described below)
outputs/                       created by the run
```

## Method summary

**Viewership.** The log of a game's national audience is modelled on its game power *P* (sum of the two teams'
preseason ratings), the power gap, the number of games in its window *G*, its share of the window's power *F*, the
interactions *F×G* and *F×P*, channel tier (broadcast network, ESPN, other cable), rivalry, kickoff window, day,
week and season. The model uses no conference or team brand terms. Influential observations (Cook's distance > 4/N)
are removed, and predictions are retransformed with Duan's smearing factor. Simulations use the 2023 season effect.
The viewership model always uses the previous season's ratings, as networks would. Games are decided by the current
season's ratings.

**Scheduling.** Given the season's matchups, the scheduler assigns games to the 2024 broadcast inventory (week, day,
kickoff window, channel tier). Constraints:

* every seat is filled;
* each team plays at most one game a week;
* teams get rest between a late kickoff and an early kickoff the following week;
* each window's total game power is capped at 1.05 times its 2024 reference value;
* optional conference, time-zone and minimum-exposure rules.

The scheduler combines a randomized greedy construction, local search and exact integer-programming repairs.
Fixed-matchup scenarios are solved exactly.

**Team strength.** A program's rating relative to the league mean is the sum of a slowly moving era baseline and an
AR(3) momentum term. Eras last 5–10 seasons, and each era's target is drawn around the program's long-run level. The
parameters are estimated by the simulated method of moments. An anchoring weight is calibrated so that the long-run
spread of ratings matches its 2011–2024 average.

**Policies and benchmarks.** Policies rank teams by a results-based rating computed from simulated scores. Every
team plays twelve games. Settings for each policy are tuned on separate trajectories before the main experiment.
Benchmarks:

* **A**: the 2024 televised slate, mapped onto each season's teams by preseason rank;
* **B**: A's games re-slotted within their weeks;
* **D′**: the best choice of televised games from the full 2024 schedule, within weeks;
* **D_w**: as D′, but games may move between weeks;
* **F**: any two teams may meet (the theoretical ceiling).

## Outputs

`outputs/results_summary.json` collects the headline quantities. `outputs/run_<mode>.log` records each stage.

**Tables** (`outputs/tables/`)

| File | Content |
|---|---|
| `viewership_model_coefficients.csv` | Estimates, p-values and fit statistics of the viewership model |
| `viewership_implied_effects.csv` | Implied percentage effects on a typical game |
| `viewership_2024_predictions.csv` | Held-out 2024 games: observed and predicted viewers |
| `viewership_sample_by_season.csv` | Games in the estimation sample by season and channel tier |
| `inventory_2024_with_power.csv`, `inventory_summary.csv` | The 2024 broadcast inventory and its window reference power |
| `schedule_config.json` | Scheduling constraints and scenario definitions |
| `scenario_results_2024.csv` | The 2024 season replayed under each scheduling scenario |
| `heuristic_quality_2024.csv` | Heuristic schedules against an integer-programming bound |
| `team_strength_moments.csv`, `team_strength_validation.csv` | Moment fit and Kolmogorov–Smirnov validation of the team-strength model |
| `tuning_policy_settings.csv` | Tuning of in-season Bowl games, conference tiers and fixed promotion |
| `tuning_fluid_stage1.csv`, `tuning_fluid_stage2.csv` | Two-stage search over points tables for fluid promotion |
| `main_experiment_seasons.csv`, `main_benchmarks_seasons.csv` | Season-level results of the main experiment |
| `policy_comparison.csv` | Mean viewership by policy, as televised in 2024 and optimally; value of scheduling |
| `benchmark_ladder.csv`, `decomposition_path_promotion_fixed.csv`, `decomposition_path_promotion_fluid.csv` | From benchmark A to the ceiling, one step at a time |
| `promotion_mobility.csv` | Movement between tiers and television exposure under promotion |
| `fluid_alternative_tables.csv` | Two further points tables on the main trajectories |
| `tier_winner_bonus_sweep.csv` | Effect of a bonus for winning one's tier |
| `robustness.csv` | The comparison under alternative assumptions |

**Figures** (`outputs/figures/`)

| File | Content |
|---|---|
| `fig_viewership_predicted_vs_actual.png` | Held-out 2024: predicted against observed viewers |
| `fig_simulated_program.png` | One simulated program: era targets, baseline, rating |
| `fig_team_strength_startup.png` | Spread and top-ten strength by season, naive start against history start |
| `fig_team_strength_validation.png` | Rating variance and autocorrelation, data against model |
| `fig_tuning_fixed_promotion.png` | Tuning of fixed promotion |
| `fig_tuning_fluid_stage1.png` | Stage 1 of the points-table search |
| `fig_decomposition_waterfall.png` | From the 2024 slate to the ceiling |
| `fig_viewership_by_season.png` | Mean viewership per simulated season |
| `fig_index_boxplot.png` | Season-level index of each policy against the status quo |
| `fig_top_groups_rating.png` | Strength of the four strongest conferences and tiers |
| `fig_tier_winner_bonus.png` | Tier-winner bonus sweep |

## Data

| File | Description |
|---|---|
| `viewership_games_2012_2025.csv` | Game-level national viewership (Nielsen estimates, millions), 2012–2025, with network, kickoff, week category, rivalry flag and both teams' preseason ratings (`p1`, `p2`). `V` is viewers in millions; `medium` is the channel tier; `slot` the kickoff window in Eastern time (morning before 13:30, afternoon to 17:30, evening to 20:30, late after); `RW` the season's rivalry week; `regional` marks regional broadcasts. |
| `team_ratings_1924_2024.csv` | Massey Ratings "Detail 2" power ratings by team and season, shifted each season so the FBS mean is 55 (`Power`). |
| `rivalries.csv` | Traditional rivalry pairs. |
| `team_names.json` | Mapping from the program names used in the simulation to the ratings file. |
| `team_strength_parameters.json` | Estimated team-strength parameters. Delete it to re-estimate them (slow). |
| `raw/cfb_schedules_2024.csv` | 2024 schedule from CollegeFootballData.com, via the sportsdataverse `cfbfastR-data` repository (see `raw/SOURCE.txt`). |
| `games_2024_fbs.csv` | *Derived.* The 743 regular-season FBS-vs-FBS games of 2024 through rivalry week, with the 401 national broadcasts flagged. |
| `inventory_2024.csv` | *Derived.* National broadcast seats of 2024 by week, day, kickoff window and channel tier. |
| `viewership_coefficients.csv`, `viewership_out_of_sample.json` | *Derived.* Viewership-model estimates and held-out 2024 fit. |

Derived files are rebuilt with `python run.py --rebuild-inputs`. Channel classes are the same in the model and the
inventory: broadcast networks (ABC, CBS, NBC, FOX), ESPN, and other cable (ESPN2, FS1, BTN, CW, truTV, ESPNU, ESPNEWS,
FS2). A simulcast counts at its higher tier. Games on beIN Sports and NFL Network are excluded.
