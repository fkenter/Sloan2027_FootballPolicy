"""Paths, run sizes, random seeds and the league configuration shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"

FILES = {
    "viewership": "viewership_games_2012_2025.csv",
    "coefficients": "viewership_coefficients.csv",
    "out_of_sample": "viewership_out_of_sample.json",
    "inventory": "inventory_2024.csv",
    "games2024": "games_2024_fbs.csv",
    "ratings": "team_ratings_1924_2024.csv",
    "rivalries": "rivalries.csv",
    "names": "team_names.json",
    "strength_parameters": "team_strength_parameters.json",
    "schedule_raw": "raw/cfb_schedules_2024.csv",
}

# Random numbers. Every stream derives from SEED: tuning trajectories use SEED + 1 and the main trajectories SEED + 2;
# the robustness checks and the tier-winner sweep reuse the first main trajectories. Game noise is keyed by
# (SEED, replication, season), fixtures by (SEED, replication, season, policy stream), points-table tie-breaks by
# (SEED, replication, 55) and the warm-up season by (SEED, replication, 77).
SEED = 2026

# Experiment sizes: simulated seasons and strength trajectories for the main experiment, the tuning experiments
# and the robustness checks, and the number of randomized restarts of the scheduling heuristic.
RUN_MODES = {
    "smoke":    dict(seasons=3,  reps=1,  doe_seasons=2,  doe_reps=1, rob_reps=1, grasp_starts=1),
    "quick":    dict(seasons=12, reps=2,  doe_seasons=8,  doe_reps=1, rob_reps=1, grasp_starts=1),
    "standard": dict(seasons=50, reps=6,  doe_seasons=25, doe_reps=2, rob_reps=2, grasp_starts=1),
    "extended": dict(seasons=50, reps=20, doe_seasons=30, doe_reps=4, rob_reps=5, grasp_starts=2),
}
SMALL_MODES = ("smoke", "quick")

TIMES = ["morning", "afternoon", "evening", "late"]
MEDIA = ["broadcast", "espn", "cable_other"]
MEDIA_COLS = ["Num Broadcast", "Num ESPN", "Num Other Cable"]
EXCLUDED_NETWORKS = {"beIN", "NFLN"}

# 2024 conference alignment (134 programs). The simulation keeps it fixed.
ALIGN_2024 = {
    "Southeastern": ["ALA", "ARK", "AUB", "FLA", "Georgia", "Kentucky", "LSU", "Mississippi", "Mississippi State", "Missouri",
                     "Oklahoma", "South Carolina", "Tennessee", "Texas", "Texas A&M", "Vanderbilt"],
    "Big_10": ["Illinois", "Indiana", "Iowa", "Maryland", "Michigan", "Michigan State", "Minnesota", "Nebraska", "Northwestern",
               "Ohio State", "Oregon", "Penn State", "Purdue", "Rutgers", "UCLA", "USC", "Washington", "Wisconsin"],
    "Big_12": ["ARIZ", "Arizona St.", "BAY", "BYU", "CIN", "Colorado", "Houston", "Iowa State", "KANSAS", "Kansas State",
               "Oklahoma State", "TCU", "Texas Tech", "UCF", "Utah", "West Virginia"],
    "Atlantic_Coast": ["BC", "Cal", "CLEM", "Duke", "Florida State", "Georgia Tech", "Louisville", "Miami", "N.C. State",
                       "North Carolina", "Pittsburgh", "SMU", "Stanford", "Syracuse", "Virginia", "Virginia Tech", "Wake Forest"],
    "Pac_12": ["Oregon State", "Washington State"],
    "Mountain_West": ["AF", "Boise", "Colorado St.", "Fresno State", "Hawaii", "Nevada", "NM", "San Diego State",
                      "San Jose State", "UNLV", "Utah State", "Wyoming"],
    "American_Athletic": ["Army", "Charlotte", "ECU", "Florida Atlantic", "Memphis", "Navy", "North Texas", "Rice", "Temple",
                          "TULANE", "Tulsa", "UAB", "USF", "UTSA"],
    "Sun_Belt": ["APP ST", "ARK ST", "C CAR", "Georgia Southern", "Georgia St.", "J. Madison", "MARSHALL", "Old Dominion",
                 "South Alabama", "Southern Miss", "Texas State", "TROY", "UL-Lafayette", "UL-Monroe"],
    "Mid_American": ["Akron", "BALL", "BGSU", "BUF", "C. Mich.", "E. Michigan", "Kent State", "Miami (Ohio)",
                     "Northern Illinois", "Ohio", "Toledo", "Western Michigan"],
    "Conference_USA": ["FIU", "Jacksonville St.", "Kennesaw St.", "Liberty", "Louisiana Tech", "Middle Tennessee",
                       "N. Mexico St.", "Sam Houston St.", "UTEP", "Western Kentucky"],
    "FBS_Indep": ["Connecticut", "UMASS", "Notre Dame"],
}

# Conference games per team in 2024. The two Pac-12 members meet once; independents play no conference games.
CONF_GAMES_2024 = {"Southeastern": 8, "Big_10": 9, "Big_12": 9, "Atlantic_Coast": 8, "American_Athletic": 8, "Sun_Belt": 8,
                   "Mid_American": 8, "Mountain_West": 7, "Conference_USA": 8, "Pac_12": 1, "FBS_Indep": 0}
# Maximum non-conference games against FBS opponents per team in 2024.
OUTSIDE_CAPS_2024 = {"American_Athletic": 4, "Atlantic_Coast": 4, "Big_10": 3, "Big_12": 3, "Conference_USA": 4, "FBS_Indep": 12,
                     "Mid_American": 4, "Mountain_West": 4, "Pac_12": 12, "Southeastern": 4, "Sun_Belt": 4}

SCHEDULE_CONFIG = {
    "calendar": {"early_days": [1, 2, 3, 4, 5], "late_days": [6, 7], "last_week": 14},
    "defaults": {"matchup_mode": "free", "max_games_per_team": 12, "one_game_per_week": True, "rest_rule": True,
                 "fill_all_seats": True, "power_cap_slack": 1.05, "low_power_window": 50, "min_exposure": 0,
                 "team_group_caps": None, "time_zone_caps": None},
    "solver": {"grasp_starts": 1, "rcl_noise": 0.03, "improve_passes": 4, "swap_moves": True, "fill_margin": 6.0,
               "use_mip": False, "mip_backend": "auto", "mip_time_limit": 30, "mip_gap": 0.015, "top_k": 120, "exact_fixed": True},
    "simulation": {"cap_reference": "rank_2024", "power_cap_slack": 1.05, "season_games": 12, "sigma_game": 15.5,
                   "conference_games": CONF_GAMES_2024},
    "groups": {"2024": ALIGN_2024},
    "team_group_cap_sets": {
        "conference_2024": {"groups": "2024",
                            "rules": [{"team_group": c, "opp_group": c, "max": max(k, 1)} for c, k in CONF_GAMES_2024.items() if c != "FBS_Indep"]
                            + [{"team_group": c, "opp_not_group": c, "max": k} for c, k in OUTSIDE_CAPS_2024.items()]}},
    "time_zones": {
        "West": ["AF", "ARIZ", "Arizona St.", "Boise", "BYU", "Cal", "Colorado", "Colorado St.", "Fresno State", "Hawaii",
                 "N. Mexico St.", "Nevada", "NM", "Oregon", "Oregon State", "San Diego State", "San Jose State", "Stanford", "UCLA",
                 "UNLV", "USC", "Utah", "Utah State", "UTEP", "Washington", "Washington State", "Wyoming"],
        "Central": ["ALA", "ARK ST", "AUB", "BALL", "BAY", "CIN", "Houston", "Illinois", "Iowa", "Iowa State", "KANSAS", "Kansas State",
                    "LSU", "Memphis", "Michigan", "Middle Tennessee", "Minnesota", "Mississippi", "Mississippi State", "Missouri", "Nebraska",
                    "North Texas", "Northern Illinois", "Northwestern", "Notre Dame", "Oklahoma", "Oklahoma State", "Rice", "SMU",
                    "South Alabama", "Southern Miss", "TCU", "Texas", "Texas A&M", "Texas State", "Texas Tech", "TROY", "TULANE", "Tulsa",
                    "UAB", "UL-Lafayette", "UL-Monroe", "UTSA", "Vanderbilt", "Western Kentucky", "Wisconsin", "Jacksonville St.",
                    "Sam Houston St."],
        "_default": "East"},
    "time_zone_cap_sets": {"mild_2024": [{"zone": "West", "time": "morning", "max": 2}, {"zone": "Central", "time": "late", "max": 6},
                                         {"zone": "East", "time": "late", "max": 2}]},
    "scenarios": {
        "Actual 2024 slate": {"matchup_mode": "historical", "rest_rule": False},
        "Same games, best slots within their weeks": {"matchup_mode": "fixed_week", "rest_rule": False},
        "Same games, any week": {"matchup_mode": "fixed_season", "rest_rule": False},
        "Best choice of televised games from the 2024 schedule, within weeks": {"matchup_mode": "subset_week", "rest_rule": False},
        "Same games by week, cap 10%": {"matchup_mode": "fixed_week", "power_cap_slack": 1.10, "rest_rule": False},
        "Any matchups within the 2024 conference limits": {"team_group_caps": "conference_2024"},
        "Conference limits + time zones": {"team_group_caps": "conference_2024", "time_zone_caps": "mild_2024"},
        "Conference limits + every team televised": {"team_group_caps": "conference_2024", "min_exposure": 1},
        "Any matchups": {},
        "Any matchups + time zones": {"time_zone_caps": "mild_2024"},
        "Any matchups + every team televised": {"min_exposure": 1},
    },
}


def scenario_constraints(name=None, **overrides):
    """Scheduling constraints: the defaults, updated by a named scenario and then by keyword overrides."""
    c = dict(SCHEDULE_CONFIG["defaults"])
    if name:
        c.update(SCHEDULE_CONFIG["scenarios"][name])
    c.update(overrides)
    return c
