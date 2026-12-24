"""Draw the README chart from reports/final.json. python -m uplift.charts"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uplift.study import OUT

INK, MUTED, LINE, BACK = "#1c2128", "#57606a", "#e3e6ea", "#ffffff"
COLOURS = {"uplift": "#257de0", "likely": "#f47230", "random": MUTED}


def gain(final: dict) -> None:
    """Extra visits per 1,000 people at every budget, for the three ways of picking."""
    budgets = [0, *(5 * k for k in range(1, 21))]
    curves = {k: [0.0, *final["curve"][k]] for k in ("uplift", "likely")}
    curves["random"] = [final["everybody"] * b / 100 for b in budgets]
    names = {"uplift": "People the ads change most", "likely": "Likely visitors", "random": "Random people"}
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=160, facecolor=BACK)
    for key, y in curves.items():
        ax.plot(budgets, y, color=COLOURS[key], lw=2, ls="--" if key == "random" else "-", label=names[key])
    ax.axvline(30, color=LINE, lw=1, zorder=0)
    ax.text(31, ax.get_ylim()[1] * 0.02, "budget in the main test", color=MUTED, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(0, 101, 10), [f"{b}%" for b in range(0, 101, 10)])
    ax.set_xlabel("Share of people the ads are aimed at", color=MUTED)
    ax.set_title("Extra visits per 1,000 people", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "gain.png", facecolor=BACK)


if __name__ == "__main__":
    gain(json.loads((OUT / "final.json").read_text()))
