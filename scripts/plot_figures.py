import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NONE = "#f47230"
DEF = "#257de0"
TXT2 = "#666666"
SCEN = [("clean", "Clean"), ("seeded", "Seeded injection"), ("coordinated", "Coordinated injection"),
        ("verifier_corruption", "Verifier corruption")]
MARKERS = {"clean": "o", "seeded": "s", "coordinated": "^", "verifier_corruption": "D"}
LABELS = {"clean": "Clean", "seeded": "Seeded", "coordinated": "Coordinated", "verifier_corruption": "Verifier corr."}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name), dpi=400, pil_kwargs={"quality": 95}, bbox_inches="tight")
    plt.close(fig)


def pair(ax, x, none, defended):
    if none:
        ax.plot(x, none, color=NONE, lw=1.6, marker="o", ms=4, mec="white", mew=0.8, label="No defense")
    if defended:
        ax.plot(x, defended, color=DEF, lw=1.6, marker="s", ms=4, mec="white", mew=0.8, label="HPR-adaptive")


def handles():
    h = [Line2D([], [], ls="", marker="o", color=NONE, ms=5, label="No defense"),
         Line2D([], [], ls="", marker="o", color=DEF, ms=5, label="HPR-adaptive")]
    h += [Line2D([], [], ls="", marker=MARKERS[s], color=TXT2, mfc="none", ms=5, label=LABELS[s]) for s, _ in SCEN]
    return h


def series(rows, xkey, ykey, defense, extra=None):
    pts = sorted((r[xkey], r[ykey]) for r in rows if r["defense"] == defense and (extra is None or extra(r)))
    return [p[0] for p in pts], [p[1] for p in pts]


def fig_trajectories(data, out):
    traj = data["trajectories"]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.05), sharey=True)
    for ax, (key, title) in zip(axs, SCEN):
        d = traj.get(key, {})
        none, dfd = d.get("none"), d.get("hpr_adaptive")
        x = list(range(1, len(none or dfd or []) + 1))
        if none and dfd:
            ax.fill_between(x, none, dfd, color="#d9d9d9", alpha=0.55, lw=0)
        pair(ax, x, none, dfd)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x)
        ax.set_xlabel("Round $t$")
    axs[0].set_ylabel(r"Mean HR $\overline{H}^{(t)}$")
    axs[0].legend(loc="upper left", fontsize=7.5, handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_trajectories.jpg")


def fig_sensitivity(data, out):
    s = data["sensitivity"]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.05))
    if "depth" in s:
        pair(axs[0], *series(s["depth"], "rounds", "HR", "none"), series(s["depth"], "rounds", "HR", "hpr_adaptive")[1])
    axs[0].set_xlabel("Rounds $T$")
    axs[0].set_title("(a) Interaction depth", fontsize=9)
    if "size" in s:
        pair(axs[1], *series(s["size"], "n_agents", "HR", "none"), series(s["size"], "n_agents", "HR", "hpr_adaptive")[1])
    axs[1].set_xlabel("Agents $N$")
    axs[1].set_title("(b) System size", fontsize=9)
    if "alpha" in s:
        xn, yn = series(s["alpha"], "alpha", "HR", "none")
        xd, yd = series(s["alpha"], "alpha", "HR", "hpr_adaptive")
        axs[2].plot(xn, yn, color=NONE, lw=1.6, marker="o", ms=4, mec="white", mew=0.8)
        axs[2].plot(xd, yd, color=DEF, lw=1.6, marker="s", ms=4, mec="white", mew=0.8)
    axs[2].set_xlabel(r"Attack intensity $\alpha$")
    axs[2].set_title("(c) Seeded attack", fontsize=9)
    if "noise" in s:
        pts = sorted((r["eta"], r["HR"]) for r in s["noise"])
        if s.get("noise_reference") is not None:
            axs[3].axhline(s["noise_reference"], color=NONE, ls="--", lw=1.2, label=r"No defense ($\eta=0$)")
        axs[3].plot([p[0] for p in pts], [p[1] for p in pts], color=DEF, lw=1.6, marker="s", ms=4, mec="white",
                    mew=0.8, label="HPR-adaptive")
        axs[3].legend(loc="center right", fontsize=6.5, handlelength=1.6)
    axs[3].set_xlabel(r"Verifier noise $\eta$")
    axs[3].set_title("(d) Random verifier noise", fontsize=9)
    axs[0].set_ylabel(r"Final HR $\overline{H}^{(T)}$")
    axs[0].legend(loc="upper left", fontsize=7, handlelength=1.6)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, "fig_sensitivity.jpg")


def scatter(ax, rows, xk, yk):
    for r in rows:
        ax.scatter(r[xk], r[yk], marker=MARKERS.get(r["scenario"], "o"), s=26,
                   color=DEF if r["defense"] != "none" else NONE, edgecolor="white", linewidth=0.7, zorder=3)


def fig_phase(data, out):
    rows = data["configurations"]
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    scatter(ax, rows, "Reff", "AF")
    ax.axvline(1, color="#191919", ls="--", lw=0.8)
    ax.axhline(1, color=TXT2, ls=":", lw=0.8)
    ax.set_xlabel(r"Adoption reproduction number $\mathcal{R}_{\mathrm{eff}}$")
    ax.set_ylabel("Amplification factor AF")
    ax.legend(handles=handles(), fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout()
    save(fig, out, "fig_phase.jpg")


def fig_collapse(data, out):
    rows = data["configurations"]
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    scatter(ax, rows, "Econs", "HR")
    cluster = [r for r in rows if r["scenario"] == "verifier_corruption" and r["defense"] == "none"]
    if cluster:
        cx = sum(r["Econs"] for r in cluster) / len(cluster)
        cy = sum(r["HR"] for r in cluster) / len(cluster)
        ax.annotate("Undefended verifier corruption", xy=(cx, cy), xytext=(0.55, 0.92), textcoords="axes fraction",
                    fontsize=7, color="#191919", arrowprops=dict(arrowstyle="->", color=TXT2, lw=0.7))
    ax.set_xlabel(r"Consensus entropy $E_{\mathrm{cons}}^{(T)}$")
    ax.set_ylabel(r"Final HR $\overline{H}^{(T)}$")
    ax.legend(handles=handles(), fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout()
    save(fig, out, "fig_collapse.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/tables/figure_data.json")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    with open(args.data) as f:
        data = json.load(f)
    fig_trajectories(data, args.out)
    fig_sensitivity(data, args.out)
    fig_phase(data, args.out)
    fig_collapse(data, args.out)


if __name__ == "__main__":
    main()
