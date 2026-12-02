"""Input data: viewership-model coefficients, the 2024 broadcast inventory and schedule, team ratings and rivalries.

Ratings are Massey Detail 2 power ratings, shifted each season so that the FBS mean is 55 (spread unchanged).
A season's preseason rating is the previous season's year-end value.
"""
import json

import pandas as pd

from .settings import DATA_DIR, FILES, MEDIA_COLS


def data_path(key):
    return DATA_DIR / FILES[key]


for _key in ("coefficients", "inventory", "games2024", "viewership", "rivalries", "ratings", "names"):
    if not data_path(_key).exists():
        raise FileNotFoundError(f"missing input file {data_path(_key)}")

_coef = pd.read_csv(data_path("coefficients"))
_coef = _coef.rename(columns={_coef.columns[0]: "term"}).dropna(subset=["term"])
COEF = dict(zip(_coef["term"].str.strip(), _coef["Estimate"].astype(float)))

INVENTORY_DF = pd.read_csv(data_path("inventory"))[["Week", "NumDay", "Slot", "Num Games"] + MEDIA_COLS + ["Total Power"]]
assert (INVENTORY_DF["Num Games"] == INVENTORY_DF[MEDIA_COLS].sum(axis=1)).all()

GAMES_2024 = pd.read_csv(data_path("games2024"))
GAMES_2024["medium"] = GAMES_2024["medium"].fillna("")
GAMES_2024["slot"] = GAMES_2024["slot"].fillna("")

TO_RATINGS_NAME = json.loads(data_path("names").read_text())["ratings_name"]
RATINGS_RAW = pd.read_csv(data_path("ratings"))
_RIVALRY_RAW = pd.read_csv(data_path("rivalries"))

RATINGS_TO_SIM = {}
for _sim_name, _ratings_name in TO_RATINGS_NAME.items():
    RATINGS_TO_SIM.setdefault(_ratings_name, _sim_name)
RATINGS_TO_SIM.update({"James Madison": "J. Madison", "Kennesaw": "Kennesaw St.", "Sam Houston St": "Sam Houston St.",
                       "Jacksonville St": "Jacksonville St."})

POWER_DF = RATINGS_RAW.assign(Team=RATINGS_RAW.Team.map(lambda t: RATINGS_TO_SIM.get(t, t)))[["Team", "Power", "Year"]]


def canonical_name(name):
    name = str(name).strip()
    return RATINGS_TO_SIM.get(TO_RATINGS_NAME.get(name, name), name)


RIVALRIES = {frozenset((canonical_name(a), canonical_name(b))) for a, b in zip(_RIVALRY_RAW.Team1, _RIVALRY_RAW.Team2)}


def observed_viewership_2024():
    """Total observed national viewership (millions) of the 2024 FBS-vs-FBS games in the inventory's channel classes."""
    from .settings import EXCLUDED_NETWORKS
    v = pd.read_csv(data_path("viewership"))
    v = v[(v.Year == 2024) & v.fbs1 & v.fbs2 & ~v.regional & (v.Week <= v.RW) & ~v.Network.isin(EXCLUDED_NETWORKS)]
    return float(pd.to_numeric(v.V, errors="coerce").sum()), len(v)


def describe():
    inv = INVENTORY_DF
    return [f"Coefficients: {len(COEF)} | windows: {len(inv)} | seats: {inv['Num Games'].sum()} "
            f"(broadcast {inv['Num Broadcast'].sum()}, ESPN {inv['Num ESPN'].sum()}, other cable {inv['Num Other Cable'].sum()})",
            f"Ratings {RATINGS_RAW.Year.min()}-{RATINGS_RAW.Year.max()} | 2024 FBS-vs-FBS games {len(GAMES_2024)}, "
            f"televised {int(GAMES_2024.tv.sum())} | rivalries {len(RIVALRIES)}"]

