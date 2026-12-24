"""What a way of picking people is worth, measured on people whose ad was decided at random."""

from __future__ import annotations

import numpy as np


def pick_top(score: np.ndarray, share: float, seed: int = 0) -> np.ndarray:
    """True for the share of people with the highest score. Equal scores are broken at random."""
    n = int(round(share * len(score)))
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    chosen = np.zeros(len(score), dtype=bool)
    chosen[order[:n]] = True
    return chosen


def extra_per_1000(chosen: np.ndarray, treated: np.ndarray, y: np.ndarray) -> float:
    """Extra outcomes per 1,000 people in the audience when only the chosen ones get the ad."""
    t, c = chosen & (treated == 1), chosen & (treated == 0)
    return float(1000 * chosen.mean() * (y[t].mean() - y[c].mean()))


def _from_cells(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cells has the axes: draw, picked by A, picked by B, got the ad, outcome."""
    n = cells.sum(axis=(1, 2, 3, 4))
    values = []
    for picked in (cells[:, 1, :], cells[:, :, 1]):
        g = picked.sum(axis=1)  # draw, got the ad, outcome
        rate = g[:, :, 1] / g.sum(axis=2)
        values.append(1000 * g.sum(axis=(1, 2)) / n * (rate[:, 1] - rate[:, 0]))
    return values[0], values[1]


def compare(
    a: np.ndarray, b: np.ndarray, treated: np.ndarray, y: np.ndarray, draws: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """A minus B with a 95% interval, on the same people.

    Everybody falls in one of 16 cells (picked by A or not, by B or not, ad or not, outcome or not).
    Drawing people again with replacement is the same as drawing new cell counts, so 10,000
    draws on four million people take a second.
    """
    code = 8 * a.astype(int) + 4 * b.astype(int) + 2 * treated.astype(int) + y.astype(int)
    count = np.bincount(code, minlength=16)
    va, vb = (float(v[0]) for v in _from_cells(count.reshape(1, 2, 2, 2, 2).astype(float)))
    new = np.random.default_rng(seed).multinomial(count.sum(), count / count.sum(), size=draws)
    da, db = _from_cells(new.reshape(draws, 2, 2, 2, 2).astype(float))
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return {
        "a": va, "a_low": float(np.percentile(da, 2.5)), "a_high": float(np.percentile(da, 97.5)),
        "b": vb, "b_low": float(np.percentile(db, 2.5)), "b_high": float(np.percentile(db, 97.5)),
        "gap": va - vb, "gap_low": float(lo), "gap_high": float(hi),
    }  # fmt: skip


def gain_curve(score: np.ndarray, treated: np.ndarray, y: np.ndarray, steps: int = 20) -> list[float]:
    """Extra outcomes per 1,000 people at budgets of 5%, 10% and so on up to everybody."""
    return [extra_per_1000(pick_top(score, k / steps), treated, y) for k in range(1, steps + 1)]


def area(curve: list[float]) -> float:
    """Average height of the gain curve above picking at random (0 means no better than random)."""
    line = np.linspace(curve[-1] / len(curve), curve[-1], len(curve))
    return float(np.mean(np.asarray(curve) - line))


def break_even(extra: float, share: float) -> float:
    """How many offers one extra outcome costs. An outcome must be worth more than this many offers."""
    return float("inf") if extra <= 0 else 1000 * share / extra
