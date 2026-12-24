"""Was the ad really given at random? Look before using the experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from uplift.data import FEATURES
from uplift.learners import Score, fit
from uplift.value import weights


def balance(df: pd.DataFrame) -> dict[str, float]:
    """Gap between the two groups' averages for each input, in standard deviations."""
    a, b = df[df.treatment == 1][FEATURES], df[df.treatment == 0][FEATURES]
    spread = np.sqrt((a.var() + b.var()) / 2)
    return {k: float(v) for k, v in ((a.mean() - b.mean()) / spread).items()}


def chance_of_ad(train: pd.DataFrame, device: str = "cpu") -> Score:
    """A model of each person's chance of getting the ad, rounded to three decimals."""
    f = fit(train[FEATURES].to_numpy("float32"), train.treatment.to_numpy(), "chance", device=device)
    return lambda x: np.clip(np.round(f(x).astype("float64"), 3), 0.02, 0.98)


def guess_the_group(ad_chance: Score, test: pd.DataFrame) -> float:
    """AUC of a model that guesses who got the ad. 0.5 means it can't tell."""
    return float(roc_auc_score(test.treatment, ad_chance(test[FEATURES].to_numpy("float32"))))


def effect(df: pd.DataFrame, outcome: str, chance: np.ndarray | None = None) -> dict[str, float]:
    """Visit or purchase rate with the ad, without it, and the gap with a 95% interval."""
    t, y = df.treatment.to_numpy(), df[outcome].to_numpy()
    w = weights(t, chance)
    rate, var = {}, 0.0
    for g in (1, 0):
        wg, yg = w[t == g], y[t == g]
        rate[g] = float(np.average(yg, weights=wg))
        var += float((wg**2 * (yg - rate[g]) ** 2).sum() / wg.sum() ** 2)
    gap, se = rate[1] - rate[0], var**0.5
    return {"with_ad": rate[1], "without_ad": rate[0], "gap": gap, "low": gap - 1.96 * se, "high": gap + 1.96 * se}
