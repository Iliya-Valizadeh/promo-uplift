"""Was the ad really given at random? Look before using the experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from uplift.data import FEATURES
from uplift.learners import fit


def balance(df: pd.DataFrame) -> dict[str, float]:
    """Gap between the two groups' averages for each input, in standard deviations."""
    a, b = df[df.treatment == 1][FEATURES], df[df.treatment == 0][FEATURES]
    spread = np.sqrt((a.var() + b.var()) / 2)
    return {k: float(v) for k, v in ((a.mean() - b.mean()) / spread).items()}


def guess_the_group(train: pd.DataFrame, test: pd.DataFrame, device: str = "cpu") -> float:
    """AUC of a model that guesses who got the ad. 0.5 means it can't tell."""
    f = fit(train[FEATURES].to_numpy(), train.treatment.to_numpy(), "chance", device=device)
    return float(roc_auc_score(test.treatment, f(test[FEATURES].to_numpy())))


def effect(df: pd.DataFrame, outcome: str) -> dict[str, float]:
    """Visit or purchase rate with the ad, without it, and the gap with a 95% interval."""
    a, b = (df[df.treatment == g][outcome] for g in (1, 0))
    gap = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    return {"with_ad": float(a.mean()), "without_ad": float(b.mean()), "gap": float(gap),
            "low": float(gap - 1.96 * se), "high": float(gap + 1.96 * se)}  # fmt: skip
