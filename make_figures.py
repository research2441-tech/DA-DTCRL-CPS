"""Redraw Fig. 10 (ablation and unseen-condition results) and Fig. 12 (simulation vs OPAL-RT HIL)
directly from the source-data CSV files of the manuscript tables (Table 5 and Table 6).

    python make_figures.py   ->  fig10_ablation_unseen.png/.jpg, fig12_simulation_vs_hil.png
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
GREY = ["#9aa3ad", "#7f8a96", "#66717e", "#4f5a66"]
BLUE, ORANGE = "#1f5fa8", "#d9822b"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig10(path_csv="table5_ablation_unseen.csv", out="fig10_ablation_unseen"):
    rows = read(path_csv)
    names = ["w/o difficulty\nestimator", "w/o distributional\nlearning", "Single\ncritic",
             "w/o predictive\nconstraints", "Complete\nDA-DTCRL-CPS", "Unseen\nconditions"]
    colors = GREY + [BLUE, ORANGE]
    panels = [("thd_percent", "(a) Source-current THD (%)", "{:.2f}", (1.8, 2.75)),
              ("power_factor", "(b) Power factor", "{:.3f}", (0.980, 0.995)),
              ("compensation_accuracy_percent", "(c) Compensation accuracy (%)", "{:.1f}", (94.0, 98.0)),
              ("switching_energy_change_percent", "(d) Switching-energy reduction\nvs. predictive control (%)", "{:.1f}", (0, 33)),
              ("recovery_time_ms", "(e) Recovery time (ms)", "{:.1f}", (28, 42))]
    fig, axs = plt.subplots(2, 3, figsize=(6.43, 4.63), dpi=300)
    x = np.arange(len(rows))
    for ax, (key, title, fmt, lim) in zip(axs.flat, panels):
        v = np.array([float(r[key]) for r in rows])
        if key == "switching_energy_change_percent":
            v = -v
        bars = ax.bar(x, v, color=colors, width=0.7, edgecolor="none")
        bars[-1].set_hatch("////"); bars[-1].set_edgecolor("white")
        ax.set_ylim(*lim)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xticks(x); ax.set_xticklabels([str(i + 1) for i in x])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + (lim[1] - lim[0]) * 0.015, fmt.format(val),
                    ha="center", va="bottom", fontsize=5.8, rotation=90)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    # (f): change of the complete controller between training-type and unseen conditions
    ax = axs.flat[5]
    full = rows[4]; un = rows[5]
    keys = [("thd_percent", "THD", 1), ("power_factor", "PF", -1), ("compensation_accuracy_percent", "Comp.", -1),
            ("switching_energy_change_percent", "Sw. energy", 1), ("recovery_time_ms", "Recovery", 1)]
    deg = []
    for k, _, sgn in keys:
        a, b = float(full[k]), float(un[k])
        deg.append(100 * sgn * (b - a) / abs(a))
    bars = ax.bar(np.arange(5), deg, color=ORANGE, width=0.6)
    for b, val in zip(bars, deg):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.15, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels([k[1] for k in keys], rotation=30, ha="right")
    ax.set_ylim(0, 8)
    ax.set_title("(f) Degradation on unseen\nconditions (%)", fontsize=7.5, loc="left")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, [f"{i + 1}: {n.replace(chr(10), ' ')}" for i, n in enumerate(names)], loc="lower center",
               ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.2, w_pad=0.8)
    fig.savefig(out + ".png"); fig.savefig(out + ".jpg", pil_kwargs={"quality": 95})
    plt.close(fig)


def fig12(path_csv="table6_simulation_vs_hil.csv", out="fig12_simulation_vs_hil"):
    rows = read(path_csv)[:6]
    fig, axs = plt.subplots(1, 6, figsize=(7.25, 2.2), dpi=300)
    for ax, r in zip(axs, rows):
        s, h = float(r["simulation"]), float(r["opal_rt_hil"])
        ax.bar([0, 1], [s, h], color=[BLUE, ORANGE], width=0.6)
        lo = min(s, h); hi = max(s, h); pad = (hi - lo) * 1.5 + 1e-3
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Sim.", "HIL"])
        ax.set_title(r["metric"], fontsize=6.5)
        for xx, val in zip([0, 1], [s, h]):
            ax.text(xx, val, f"{val:g}", ha="center", va="bottom", fontsize=6)
    fig.tight_layout()
    fig.savefig(out + ".png")
    plt.close(fig)


if __name__ == "__main__":
    fig10()
    fig12()
    print("figures written")
