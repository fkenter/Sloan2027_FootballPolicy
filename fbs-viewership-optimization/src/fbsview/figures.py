"""Figures. Every function writes one PNG into the given folder."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {"status_quo": "#2a78d6", "bowl_games": "#eb6834", "conference_tiers": "#1baf7a", "promotion_fixed": "#eda100",
           "promotion_fluid": "#8a4fd0"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "font.size": 10, "legend.frameon": False, "axes.axisbelow": True})
DPI = 150


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def viewership_predicted_vs_actual(pred, folder):
    """Held-out 2024 season: predicted against observed viewers per game, log scales."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    colors = {"broadcast": "#2a78d6", "espn": "#eb6834", "cable_other": "#1baf7a"}
    labels = {"broadcast": "Broadcast network", "espn": "ESPN", "cable_other": "Other cable"}
    for m in colors:
        g = pred[pred.medium == m]
        ax.scatter(g.pred, g.V, s=12, alpha=.7, color=colors[m], label=labels[m])
    lo, hi = min(pred.pred.min(), pred.V.min()) * 0.8, max(pred.pred.max(), pred.V.max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color=INK2, ls="--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted viewers (M)"); ax.set_ylabel("Observed viewers (M)"); ax.legend(fontsize=8)
    _save(fig, folder / "fig_viewership_predicted_vs_actual.png")


def team_strength_validation(samples, folder):
    """Per-program rating variance and lag-1 autocorrelation over 65 seasons: data against the model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (d, s, lab) in zip(axes, [(samples["var_data"], samples["var_sim"], "Variance of rating (65 seasons)"),
                                      (samples["ac_data"], samples["ac_sim"], "Lag-1 autocorrelation")]):
        bins = np.histogram_bin_edges(np.r_[d, s], bins=30)
        ax.hist(s, bins=bins, density=True, alpha=.55, color="#2a78d6", label="Simulated")
        ax.hist(d, bins=bins, density=True, alpha=.55, color="#eb6834", label="1960-2024 data")
        ax.set_xlabel(lab); ax.set_ylabel("Density"); ax.legend(fontsize=8)
    _save(fig, folder / "fig_team_strength_validation.png")


def team_strength_startup(sd_naive, sd_hist, top_naive, top_hist, target_sd, folder):
    """Spread of ratings and mean of the ten strongest programs by season, naive start against history start."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(sd_naive))
    axes[0].plot(x, sd_naive, color="#c0392b", lw=2, label="Naive start")
    axes[0].plot(x, sd_hist, color="#2a78d6", lw=2, label="Start from last three seasons")
    axes[0].axhline(target_sd, color=INK2, ls="--", lw=1, label="2011-2024 average")
    axes[0].set_xlabel("Simulated season"); axes[0].set_ylabel("SD of ratings across programs"); axes[0].legend(fontsize=8)
    axes[1].plot(x, top_naive, color="#c0392b", lw=2, label="Naive start")
    axes[1].plot(x, top_hist, color="#2a78d6", lw=2, label="Start from last three seasons")
    axes[1].set_xlabel("Simulated season"); axes[1].set_ylabel("Mean rating, ten strongest programs"); axes[1].legend(fontsize=8)
    _save(fig, folder / "fig_team_strength_startup.png")


def simulated_program(target, baseline, rating, folder):
    """One simulated program: era targets, smoothed baseline and realized rating (relative to the league mean)."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(rating))
    ax.step(x, target, where="post", color=INK2, ls=":", lw=1.5, label="Era target")
    ax.plot(x, baseline, color="#2a78d6", ls="--", lw=1.5, label="Era baseline")
    ax.plot(x, rating, color=INK, lw=1.8, label="Rating")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("Simulated season"); ax.set_ylabel("Rating relative to league mean"); ax.legend(fontsize=8, ncol=3)
    _save(fig, folder / "fig_simulated_program.png")


def tuning_fixed_promotion(doe, folder):
    fb = doe[doe.policy == "promotion_fixed"].copy()
    if len(fb) <= 8:
        return
    prm = fb.cand.str.split("|", n=1).str[1].map(json.loads)
    fb["n"], fb["p"], fb["fill"] = prm.map(lambda d: d["n"]), prm.map(lambda d: str(d["p"])), prm.map(lambda d: d["fill"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    lo_, hi_ = fb.index_opt.min() - 1, fb.index_opt.max()
    for ax, fill, title in zip(axes, ("nearest", "adjacent_random"),
                               ("Remaining games: nearest in ranking", "Remaining games: random adjacent tier")):
        m = fb[fb.fill == fill].pivot(index="p", columns="n", values="index_opt").loc[["1", "2", "3", "re-sort"]]
        im = ax.imshow(m.to_numpy(), cmap="Blues", aspect="auto", vmin=lo_, vmax=hi_)
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9, color="white" if (v - lo_) / (hi_ - lo_) > 0.55 else INK)
        ax.set_xticks(range(m.shape[1]), m.columns); ax.set_yticks(range(m.shape[0]), m.index); ax.grid(False)
        ax.set_xlabel("Teams per tier (n)"); ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Promoted and relegated (p)")
    fig.colorbar(im, ax=axes, shrink=.8, label="Index (status quo = 100)")
    _save(fig, folder / "fig_tuning_fixed_promotion.png")


def tuning_fluid_stage1(s1, by_level, fixed_idx, folder):
    from .policies import WEIGHT_PROFILES
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for wp in WEIGHT_PROFILES:
        s_ = s1[(s1.kind == "points") & (s1.weights == wp)]
        axes[0].scatter(s_.moved, s_.index_opt, s=12 + 3 * s_.level, label=wp, alpha=.8)
    axes[0].scatter(s1[s1.kind == "fixed"].moved, [fixed_idx], marker="D", color=PALETTE["promotion_fixed"], s=50, label="fixed")
    axes[0].set_xlabel("Teams changing tier per season"); axes[0].set_ylabel("Index (status quo = 100)"); axes[0].legend(fontsize=7)
    axes[1].plot(by_level.index, by_level["max"], "o-", color=INK, label="best table")
    axes[1].plot(by_level.index, by_level["mean"], "o--", color=INK2, label="mean")
    axes[1].axhline(fixed_idx, color=PALETTE["promotion_fixed"], ls=":", label="fixed")
    axes[1].set_xlabel("Points per tier level (L)"); axes[1].legend(fontsize=8)
    _save(fig, folder / "fig_tuning_fluid_stage1.png")


def waterfall(path, folder):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    vals = [path.from_M.iloc[0]] + list(path.to_M)
    labs = ["A", "B", "D'", "Dw", "D", "E", "F"]
    for i in range(len(vals)):
        base = 0 if i == 0 else min(vals[i - 1], vals[i])
        h = vals[0] if i == 0 else abs(vals[i] - vals[i - 1])
        ax.bar(i, h, bottom=base, color="#a3a29b" if i == 0 else (PALETTE["promotion_fixed"] if labs[i] == "E" else "#2a78d6"),
               hatch="//" if labs[i] == "F" else None)
        ax.text(i, max(vals[i], base + h) + 10, f"{vals[i]:.0f}M" + ("" if i == 0 else f"\n{100 * (vals[i] / vals[i - 1] - 1):+.1f}%"),
                ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)), labs); ax.set_ylabel("Mean viewers per season (M)")
    _save(fig, folder / "fig_decomposition_waterfall.png")


def season_figures(W, main, policies, alternatives, names, folder):
    """Viewership by season, the per-season index box plot, and the strength of the top four groups."""
    fig, ax = plt.subplots(figsize=(11, 5))
    by = W.groupby(level="season").mean()
    ax.plot(by.index + 1, by.F_max, color=INK, ls=":", lw=2, label="Theoretical maximum (F)")
    for k in policies:
        ax.plot(by.index + 1, by[f"optimized:{k}"], color=PALETTE[k], lw=2, label=f"{names[k]}, optimized TV")
    ax.plot(by.index + 1, by["style2024:status_quo"], color=PALETTE["status_quo"], lw=1.5, ls="--", label="Status quo, 2024-style TV (C)")
    ax.plot(by.index + 1, by.A_rank, color=INK2, lw=1.5, ls="-.", label="2024 televised games by rank (A)")
    ax.set_xlabel("Simulated season"); ax.set_ylabel("Viewers per season (M)"); ax.set_ylim(0, None); ax.legend(ncol=2, fontsize=8)
    _save(fig, folder / "fig_viewership_by_season.png")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    data = [100 * W[f"optimized:{k}"] / W["optimized:status_quo"] for k in alternatives] + [100 * W.F_max / W["optimized:status_quo"]]
    bp = ax.boxplot(data, patch_artist=True, tick_labels=[names[k] for k in alternatives] + ["Theoretical maximum"], widths=0.5,
                    medianprops=dict(color=INK))
    for patch, c in zip(bp["boxes"], [PALETTE[k] for k in alternatives] + ["#a3a29b"]):
        patch.set_facecolor(c); patch.set_alpha(.75)
    ax.axhline(100, color=INK2, ls="--", lw=1); ax.set_ylabel("Index (status quo = 100)")
    _save(fig, folder / "fig_index_boxplot.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    ramp = ["#0d366b", "#2a78d6", "#79aef0", "#b9d5f7"]
    mech = {}
    for key, ls, lab in [("status_quo", "--", "Conference"), ("promotion_fixed", "-", "Tier")]:
        for g in range(4):
            s_ = main[main.policy == key].groupby("season")[f"group{g + 1}_power"].mean()
            ax.plot(s_.index + 1, s_.values, ls=ls, color=ramp[g], lw=2, label=f"{lab} {g + 1}")
            mech[f"{key}_group{g + 1}"] = float(main[main.policy == key][f"group{g + 1}_power"].mean())
    ax.set_xlabel("Simulated season"); ax.set_ylabel("Mean rating of members"); ax.legend(ncol=4, fontsize=8)
    _save(fig, folder / "fig_top_groups_rating.png")
    return mech


def tier_winner_bonus(table, folder):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.errorbar(table.bonus, table.change_vs_no_bonus, yerr=1.96 * table.se, fmt="o-", color=PALETTE["promotion_fixed"],
                ecolor=INK2, capsize=3)
    ax.axhline(0, color=INK, lw=.8)
    ax.set_xlabel("Bonus for finishing first in one's tier (points; one win = 1)"); ax.set_ylabel("Change in index vs no bonus")
    _save(fig, folder / "fig_tier_winner_bonus.png")
