"""Matchup policies and season fixtures.

Every team plays twelve games against FBS opponents. Policies differ in who plays whom:

* Status quo: the 2024 conference-game counts, with the remaining games against random non-conference opponents.
* In-season Bowl games: conference games plus k games against the nearest-ranked teams from other conferences.
* Conference tiers: conferences of eight or more teams split into an upper and a lower half by rating; each half plays a
  round robin plus c crossover games, and m teams move between halves each season (or the halves are re-sorted).
* Promotion-style system, fixed promotion: all of FBS in tiers of n; round robin within the tier; the top p teams of
  each tier are promoted and the bottom p relegated.
* Promotion-style system, fluid promotion: tiers are re-cut each season from a points table
  (wins + L x tier level + Q x max(0, n - place)), averaged over up to four seasons with a chosen weighting.

Policies rank teams by a results-based rating (least squares on capped point margins), never by true strength.
"""
from collections import defaultdict

import numpy as np
from scipy import sparse

from .settings import SCHEDULE_CONFIG

SIM = SCHEDULE_CONFIG["simulation"]
SEASON_GAMES = SIM["season_games"]
SIGMA_GAME = SIM["sigma_game"]
CONF_GAMES = SIM["conference_games"]

class LeagueContext:
    def __init__(self, teams, conf_of):
        self.teams = list(teams)
        self.N = len(teams)
        self.conf_names = list(dict.fromkeys(conf_of[t] for t in teams))
        self.conf = np.array([self.conf_names.index(conf_of[t]) for t in teams])
        self.members = [np.nonzero(self.conf == c)[0] for c in range(len(self.conf_names))]


def rr_rounds(members, rng):
    """Randomized single round robin (circle method): list of rounds, each a list of (i, j)."""
    m = list(rng.permutation(members))
    if len(m) % 2:
        m.append(-1)
    n = len(m)
    rounds = []
    for _ in range(n - 1):
        rounds.append([(m[k], m[n - 1 - k]) for k in range(n // 2) if m[k] >= 0 and m[n - 1 - k] >= 0])
        m = [m[0]] + [m[-1]] + m[1:-1]
    rng.shuffle(rounds)
    return rounds


class Fixtures:
    """A season's matchups with a completion step that guarantees every team twelve games whenever possible. The
    completion step may pair any two teams still short of twelve games, whatever their tier or conference."""

    def __init__(self, N):
        self.N = N
        self.played = np.zeros((N, N), bool)
        self.count = np.zeros(N, int)
        self.pairs = []

    def add(self, i, j):
        if i == j or self.played[i, j] or self.count[i] >= SEASON_GAMES or self.count[j] >= SEASON_GAMES:
            return False
        self.played[i, j] = self.played[j, i] = True
        self.count[i] += 1; self.count[j] += 1
        self.pairs.append((min(i, j), max(i, j)))
        return True

    def remove(self, i, j):
        self.played[i, j] = self.played[j, i] = False
        self.count[i] -= 1; self.count[j] -= 1
        self.pairs.remove((min(i, j), max(i, j)))

    def fill(self, target, rng, allowed=None, rank=None):
        """Give every team up to `target` games. allowed(t): mask of acceptable partners. rank=None: uniform random
        partner, teams drawing in random order; otherwise the partner nearest in `rank`, best-ranked team first."""
        order = rng.permutation(self.N) if rank is None else np.argsort(rank, kind="stable")
        for t in order:
            while self.count[t] < target:
                ok = (self.count < target) & ~self.played[t]
                if allowed is not None:
                    ok &= allowed(t)
                ok[t] = False
                cand = np.nonzero(ok)[0]
                if len(cand) == 0:
                    break
                j = rng.choice(cand) if rank is None else cand[np.argmin(np.abs(rank[cand] - rank[t]) + 1e-6 * rng.random(len(cand)))]
                self.add(t, j)
        return self

    def complete(self, rng, target=SEASON_GAMES):
        self.fill(target, rng)
        for _ in range(6 * self.N):
            deficit = target - self.count
            short = np.nonzero(deficit > 0)[0]
            if len(short) == 0:
                break
            t = short[np.argmax(deficit[short])]
            u = t if deficit[t] >= 2 else next((x for x in short if x != t), None)
            if u is None:
                break
            done_ = False
            for (a, b) in rng.permutation(np.array(self.pairs)):
                a, b = int(a), int(b)
                if t in (a, b) or u in (a, b):
                    continue
                for x, y in ((a, b), (b, a)):
                    if not self.played[t, x] and not self.played[u, y]:
                        self.remove(a, b); self.add(t, x); self.add(u, y); done_ = True
                        break
                if done_:
                    break
            if not done_:
                break
        return self

    def array(self):
        return np.array(self.pairs, int)


def conference_games(fx, ctx, rng):
    """Conference round robins truncated to the 2024 number of conference games per team."""
    for c, mem in enumerate(ctx.members):
        k = min(CONF_GAMES.get(ctx.conf_names[c], 8), len(mem) - 1)
        for rnd in rr_rounds(mem, rng)[:k]:
            for i, j in rnd:
                fx.add(i, j)


def season_results(pairs, margin, N):
    i, j = pairs[:, 0], pairs[:, 1]
    games = np.bincount(i, minlength=N) + np.bincount(j, minlength=N)
    wins = np.bincount(i, weights=margin > 0, minlength=N) + np.bincount(j, weights=margin < 0, minlength=N)
    diff = np.bincount(i, weights=margin, minlength=N) - np.bincount(j, weights=margin, minlength=N)
    return dict(games=games, wins=wins, diff=diff)


def standings(idx, res):
    """Teams in `idx` first to last by wins, then point differential (margins are continuous: no exact ties)."""
    key = res["wins"][idx] + 1e-4 * res["diff"][idx]
    return np.asarray(idx)[np.argsort(-key, kind="stable")]


def results_rating(pairs, margin, N, ridge=2.0):
    """Least-squares point-margin rating from one season's scores (margins capped at 35; ridge 2; mean zero)."""
    X = sparse.csr_matrix((np.r_[np.ones(len(pairs)), -np.ones(len(pairs))],
                           (np.r_[np.arange(len(pairs)), np.arange(len(pairs))], np.r_[pairs[:, 0], pairs[:, 1]])), shape=(len(pairs), N))
    A = (X.T @ X).toarray() + ridge * np.eye(N)
    r = np.linalg.solve(A, X.T @ np.clip(margin, -35, 35))
    return r - r.mean()


def tier_sizes(N, n):
    """Tiers of n from the top; the N - n*T teams left over go one each to the lowest tiers (T = floor(N / n))."""
    T = max(1, N // n)
    sizes = [n] * T
    for k in range(N - n * T):
        sizes[T - 1 - (k % T)] += 1
    return sizes


class Policy:
    """Base class. `rng_stream` identifies the policy's stream of fixture random numbers."""
    name = "base"
    key = "base"
    rng_stream = 0
    params = {}

    def __init__(self, ctx, **params):
        self.ctx = ctx
        self.params = {**self.params, **params}
        self.tie_rng = np.random.default_rng(0)

    def setup(self, warm_pairs, warm_margin):
        self.rating = results_rating(warm_pairs, warm_margin, self.ctx.N)
        self.seed()

    def seed(self):
        pass

    def update(self, pairs, margin):
        self.rating = results_rating(pairs, margin, self.ctx.N)

    def groups(self):
        return self.ctx.conf

    def label(self):
        return self.name + (" (" + ", ".join(f"{k}={v}" for k, v in self.params.items()) + ")" if self.params else "")


class StatusQuo(Policy):
    name, key, rng_stream = "Status quo", "status_quo", 976

    def schedule(self, rng):
        fx = Fixtures(self.ctx.N)
        conference_games(fx, self.ctx, rng)
        conf = self.ctx.conf
        fx.fill(SEASON_GAMES, rng, allowed=lambda t: conf != conf[t])
        return fx.complete(rng).array()


class BowlGames(Policy):
    """In-season Bowl games: k games against the nearest-ranked teams from other conferences (fewer if the schedule
    would exceed twelve games: k = 4 gives 3 for nine-game conferences)."""
    name, key, rng_stream = "In-season Bowl games", "bowl_games", 5779
    params = {"k": 3}

    def schedule(self, rng):
        fx = Fixtures(self.ctx.N)
        conf = self.ctx.conf
        conference_games(fx, self.ctx, rng)
        order = np.empty(self.ctx.N); order[np.argsort(-self.rating, kind="stable")] = np.arange(self.ctx.N)
        target = np.minimum(fx.count + self.params["k"], SEASON_GAMES)
        for t in np.argsort(order):
            while fx.count[t] < target[t]:
                ok = (fx.count < target) & ~fx.played[t] & (conf != conf[t]); ok[t] = False
                cand = np.nonzero(ok)[0]
                if len(cand) == 0:
                    break
                fx.add(t, cand[np.argmin(np.abs(order[cand] - order[t]))])
        fx.fill(SEASON_GAMES, rng, allowed=lambda t: conf != conf[t])
        return fx.complete(rng).array()


class ConferenceTiers(Policy):
    """Conference tiers. Conferences of fewer than eight teams (Pac-12, independents) are not split."""
    name, key, rng_stream = "Conference tiers", "conference_tiers", 9931
    params = {"c": 3, "m": 2}
    MIN_SIZE = 8

    def seed(self):
        self.div = {}
        for c, mem in enumerate(self.ctx.members):
            if len(mem) >= self.MIN_SIZE:
                order = mem[np.argsort(-self.rating[mem], kind="stable")]
                k = (len(order) + 1) // 2
                self.div[c] = [order[:k], order[k:]]

    def schedule(self, rng):
        fx = Fixtures(self.ctx.N)
        conf = self.ctx.conf
        for c, mem in enumerate(self.ctx.members):
            if c not in self.div:
                for rnd in rr_rounds(mem, rng)[:min(CONF_GAMES.get(self.ctx.conf_names[c], 8), len(mem) - 1)]:
                    for i, j in rnd:
                        fx.add(i, j)
                continue
            up, lo = self.div[c]
            for d in (up, lo):
                for rnd in rr_rounds(d, rng):
                    for i, j in rnd:
                        fx.add(i, j)
            cross = defaultdict(int)
            for _ in range(self.params["c"]):
                for t in rng.permutation(up):
                    if cross[t] >= self.params["c"]:
                        continue
                    for j in rng.permutation(lo):
                        if cross[j] < self.params["c"] and fx.add(t, j):
                            cross[t] += 1; cross[j] += 1
                            break
        fx.fill(SEASON_GAMES, rng, allowed=lambda t: conf != conf[t])
        return fx.complete(rng).array()

    def update(self, pairs, margin):
        super().update(pairs, margin)
        res = season_results(pairs, margin, self.ctx.N)
        m = self.params["m"]
        for c, (up, lo) in self.div.items():
            if m == "re-sort":
                mem = np.r_[up, lo]
                order = mem[np.argsort(-self.rating[mem], kind="stable")]
                self.div[c] = [order[:len(up)], order[len(up):]]
                continue
            su, sl = standings(up, res), standings(lo, res)
            self.div[c] = [np.r_[su[:len(su) - m], sl[:m]], np.r_[su[len(su) - m:], sl[m:]]]

    def groups(self):
        g = self.ctx.conf * 2
        for c, (up, lo) in self.div.items():
            g[lo] += 1
        return g


class PromotionFixed(Policy):
    """Promotion-style system, fixed promotion. fill='adjacent_random': remaining games against a team drawn
    uniformly from the tier directly above or below; fill='nearest': the nearest-ranked team in any other tier."""
    name, key, rng_stream = "Promotion-style, fixed", "promotion_fixed", 2493
    params = {"n": 12, "p": 3, "fill": "adjacent_random"}

    def seed(self):
        self.order = np.argsort(-self.rating, kind="stable")
        self._tiers()

    def _tiers(self):
        self.sizes = tier_sizes(self.ctx.N, self.params["n"])
        self.n_tiers = len(self.sizes)
        self.blocks = np.split(self.order, np.cumsum(self.sizes)[:-1])
        self.tier = np.empty(self.ctx.N, int)
        for k, b in enumerate(self.blocks):
            self.tier[b] = k
        self.pos = np.empty(self.ctx.N, float); self.pos[self.order] = np.arange(self.ctx.N)

    def schedule(self, rng):
        fx = Fixtures(self.ctx.N)
        for b in self.blocks:
            for rnd in rr_rounds(b, rng):
                for i, j in rnd:
                    fx.add(i, j)
        tier = self.tier
        if self.params["fill"] == "nearest":
            fx.fill(SEASON_GAMES, rng, allowed=lambda t: tier != tier[t], rank=self.pos)
        else:
            fx.fill(SEASON_GAMES, rng, allowed=lambda t: np.abs(tier - tier[t]) == 1)
        return fx.complete(rng).array()

    def update(self, pairs, margin):
        super().update(pairs, margin)
        p = self.params["p"]
        if p == "re-sort":
            self.order = np.argsort(-self.rating, kind="stable")
        else:
            res = season_results(pairs, margin, self.ctx.N)
            ranked = [list(standings(b, res)) for b in self.blocks]
            for k in range(len(ranked) - 1):
                up, dn = ranked[k], ranked[k + 1]
                q = min(p, len(up) // 2, len(dn) // 2)
                ranked[k], ranked[k + 1] = up[:len(up) - q] + dn[:q], up[len(up) - q:] + dn[q:]
            self.order = np.array([t for r in ranked for t in r])
        self._tiers()

    def groups(self):
        return self.tier


WEIGHT_PROFILES = {
    "last season only": (1.0, 0.0, 0.0, 0.0),
    "steep (1, 1/2, 1/4, 1/8)": (1.0, 0.5, 0.25, 0.125),
    "moderate (1, 3/4, 1/2, 1/4)": (1.0, 0.75, 0.5, 0.25),
    "equal (1, 1, 1, 1)": (1.0, 1.0, 1.0, 1.0),
}


class PromotionFluid(PromotionFixed):
    """Promotion-style system, fluid promotion: points = wins + L x (tiers above the bottom tier)
    + Q x max(0, n - place); the league is ranked by (weighted) points and cut into tiers afresh. Ties: uniform random."""
    name, key, rng_stream = "Promotion-style, fluid", "promotion_fluid", 3764
    params = {"n": 12, "level": 6.0, "place": 0.5, "weights": "last season only", "fill": "adjacent_random"}

    def seed(self):
        super().seed()
        self.history = []

    def season_points(self, res):
        T, n = self.n_tiers, self.params["n"]
        pts = res["wins"] + self.params["level"] * (T - 1 - self.tier)
        for b in self.blocks:
            ranked = standings(b, res)
            pts[ranked] += self.params["place"] * np.maximum(0, n - 1 - np.arange(len(b)))    # place q = 1..: Q * max(0, n - q)
        return pts

    def update(self, pairs, margin):
        Policy.update(self, pairs, margin)
        res = season_results(pairs, margin, self.ctx.N)
        self.history.insert(0, self.season_points(res))
        self.history = self.history[:4]
        w = np.array(WEIGHT_PROFILES[self.params["weights"]][:len(self.history)])
        S = sum(wk * h for wk, h in zip(w, self.history)) / w.sum()
        tie = self.tie_rng.random(self.ctx.N)                         # uniform random tie-break
        self.order = np.lexsort((tie, -np.round(S, 9)))
        self._tiers()


class PromotionFluidBonus(PromotionFluid):
    """Fluid promotion plus a bonus for finishing first in one's tier."""
    name, key, rng_stream = "Promotion-style, fluid + tier-winner bonus", "promotion_fluid_bonus", 8338
    params = dict(PromotionFluid.params, champ=0.0)

    def season_points(self, res):
        pts = super().season_points(res)
        self._winners = [standings(b, res)[0] for b in self.blocks]
        for w in self._winners:
            pts[w] += self.params["champ"]
        return pts

    def update(self, pairs, margin):
        old_tier = self.tier.copy()
        super().update(pairs, margin)
        movers = self._winners[1:]
        self.last_stats = {"winner_promoted": float(np.mean([self.tier[t] < old_tier[t] for t in movers])),
                           "winner_jump2": float(np.mean([old_tier[t] - self.tier[t] >= 2 for t in movers]))}


POLICY_CLASSES = {cls.key: cls for cls in (StatusQuo, BowlGames, ConferenceTiers, PromotionFixed, PromotionFluid, PromotionFluidBonus)}
