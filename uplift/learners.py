"""Five ways to score people. All use the same XGBoost settings, so only the idea differs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xgboost as xgb

SETTINGS = {
    "max_depth": 6, "learning_rate": 0.1, "min_child_weight": 100, "subsample": 0.8,
    "colsample_bytree": 0.8, "reg_lambda": 10.0, "tree_method": "hist", "seed": 7,
}  # fmt: skip
TREES = 200
Score = Callable[[np.ndarray], np.ndarray]


def fit(x: np.ndarray, y: np.ndarray, kind: str, weight: np.ndarray | None = None, device: str = "cpu") -> Score:
    """Train one XGBoost model. kind is 'chance' for a yes or no outcome, 'number' for anything else."""
    objective = "binary:logistic" if kind == "chance" else "reg:squarederror"
    data = xgb.QuantileDMatrix(x, y, weight=weight)
    model = xgb.train({**SETTINGS, "objective": objective, "device": device}, data, num_boost_round=TREES)
    return lambda new: model.inplace_predict(new)


def likely(x: np.ndarray, t: np.ndarray, y: np.ndarray, ad_chance: Score, device: str) -> Score:
    """Chance of the outcome among people who got the ad. No idea of cause, just who responds."""
    return fit(x[t == 1], y[t == 1], "chance", device=device)


def s_learner(x: np.ndarray, t: np.ndarray, y: np.ndarray, ad_chance: Score, device: str) -> Score:
    """One model with the ad as an input. Score each person twice, with and without the ad."""
    f = fit(np.column_stack([x, t]), y, "chance", device=device)
    ad = lambda new, v: np.column_stack([new, np.full(len(new), v, dtype=new.dtype)])  # noqa: E731
    return lambda new: f(ad(new, 1)) - f(ad(new, 0))


def t_learner(x: np.ndarray, t: np.ndarray, y: np.ndarray, ad_chance: Score, device: str) -> Score:
    """Two models, one for each group. The uplift is the gap between them."""
    f1, f0 = (fit(x[t == g], y[t == g], "chance", device=device) for g in (1, 0))
    return lambda new: f1(new) - f0(new)


def x_learner(x: np.ndarray, t: np.ndarray, y: np.ndarray, ad_chance: Score, device: str) -> Score:
    """Guess what each person would have done in the other group, then learn the difference.

    The two answers are mixed by each person's chance of getting the ad. When almost everybody got it,
    the model learned from the small group leans on the big group's better outcome model.
    """
    f1, f0 = (fit(x[t == g], y[t == g], "chance", device=device) for g in (1, 0))
    d1 = y[t == 1] - f0(x[t == 1])
    d0 = f1(x[t == 0]) - y[t == 0]
    g1, g0 = fit(x[t == 1], d1, "number", device=device), fit(x[t == 0], d0, "number", device=device)
    return lambda new: ad_chance(new) * g0(new) + (1 - ad_chance(new)) * g1(new)


def dr_learner(x: np.ndarray, t: np.ndarray, y: np.ndarray, ad_chance: Score, device: str) -> Score:
    """Turn each person into one noisy but fair guess of their own uplift, then learn those.

    The outcome models come from the other half of the people, so nobody is scored by a model
    that already saw their answer.
    """
    half = np.random.default_rng(7).random(len(y)) < 0.5
    guess = np.empty(len(y), dtype=np.float32)
    for here in (half, ~half):
        other = ~here
        m1, m0 = (fit(x[other & (t == g)], y[other & (t == g)], "chance", device=device)(x[here]) for g in (1, 0))
        th, yh, p = t[here], y[here], ad_chance(x[here])
        guess[here] = m1 - m0 + th * (yh - m1) / p - (1 - th) * (yh - m0) / (1 - p)
    return fit(x, guess, "number", device=device)


UPLIFT = {"S learner": s_learner, "T learner": t_learner, "X learner": x_learner, "DR learner": dr_learner}
