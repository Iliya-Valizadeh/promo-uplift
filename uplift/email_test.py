"""The same question on a real store's email test: 64,000 customers with real spending.

python -m uplift.email_test   writes reports/emails.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from uplift import learners, value
from uplift.study import BUDGET, GUESS_LIMIT, OUT

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
EMAILS = {"Men's email": "Mens E-Mail", "Women's email": "Womens E-Mail"}
FOLDS = 5


def load(folder: Path) -> pd.DataFrame:
    path = folder / "hillstrom.csv"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the file this study used")
    return pd.read_csv(path)


def inputs(df: pd.DataFrame) -> np.ndarray:
    """What the store knew before the email. history_segment repeats history, so it's left out."""
    known = df[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]]
    return pd.get_dummies(known, columns=["zip_code", "channel"]).to_numpy("float32")


def folds(rows: int, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.arange(rows) % FOLDS)


def score_unseen(method, x: np.ndarray, t: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Pick the top 30% in each fold with a model trained on the other four."""
    picked = np.zeros(len(y), dtype=bool)
    for f in range(FOLDS):
        train, test = fold != f, fold == f
        half = lambda new: np.full(len(new), t[train].mean())  # noqa: E731, B023
        picked[test] = value.pick_top(method(x[train], t[train], y[train], half, "cpu")(x[test]), BUDGET)
    return picked


def dollars(a: np.ndarray, b: np.ndarray, t: np.ndarray, spend: np.ndarray, draws: int = 2000) -> dict[str, float]:
    """Extra dollars per 1,000 customers, A minus B, with a 95% interval from resampling customers."""
    groups = np.column_stack([p & (t == g) for p in (a, b) for g in (1, 0)]).astype("float32")
    money = groups * spend[:, None].astype("float32")

    def extra(w: np.ndarray) -> np.ndarray:
        n, s, all_ = w @ groups, w @ money, w.sum(axis=1)
        mean = s / n
        share = np.column_stack([n[:, 0] + n[:, 1], n[:, 2] + n[:, 3]]) / all_[:, None]
        return 1000 * share * np.column_stack([mean[:, 0] - mean[:, 1], mean[:, 2] - mean[:, 3]])

    real = extra(np.ones((1, len(t)), dtype="float32"))[0]
    rng = np.random.default_rng(0)
    seen = np.vstack([extra(rng.poisson(1.0, (100, len(t))).astype("float32")) for _ in range(draws // 100)])
    lo, hi = np.percentile(seen[:, 0] - seen[:, 1], [2.5, 97.5])
    gap = real[0] - real[1]
    return {k: float(v) for k, v in zip(("a", "b", "gap", "gap_low", "gap_high"), (*real, gap, lo, hi), strict=True)}


def one_email(df: pd.DataFrame, email: str) -> dict:
    from sklearn.metrics import roc_auc_score

    df = df[df.segment.isin([email, "No E-Mail"])].reset_index(drop=True)
    x, t, y = inputs(df), (df.segment == email).to_numpy("int8"), df.visit.to_numpy("int8")
    fold = folds(len(df))
    guess = np.zeros(len(df))
    for f in range(FOLDS):
        guess[fold == f] = learners.fit(x[fold != f], t[fold != f], "chance")(x[fold == f])
    auc = float(roc_auc_score(t, guess))
    if auc > GUESS_LIMIT:
        raise SystemExit("The email was not random. The plan asks for weights here.")
    uplift, likely = (score_unseen(m, x, t, y, fold) for m in (learners.s_learner, learners.likely))
    everybody = 1000 * (y[t == 1].mean() - y[t == 0].mean())
    return {
        "customers": len(df),
        "guess_the_group_auc": auc,
        "visits": value.compare(uplift, likely, t, y),
        "everybody": float(everybody),
        "random": float(BUDGET * everybody),
        "same_people_picked": float((uplift & likely).sum() / uplift.sum()),
        "dollars": dollars(uplift, likely, t, df.spend.to_numpy()),
    }


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=Path("data"))
    df = load(a.parse_args().data)
    out = {name: one_email(df, email) for name, email in EMAILS.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "emails.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
