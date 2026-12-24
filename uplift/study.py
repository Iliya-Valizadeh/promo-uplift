"""Run the study in the order docs/plan.md sets.

python -m uplift.study choose   checks the experiment, trains every method, picks one on the choose part
python -m uplift.study final    scores the closed part once, and refuses to run twice
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from uplift import check, learners, value
from uplift.data import FEATURES, load

BUDGET = 0.30
GUESS_LIMIT = 0.51
OTHER_BUDGETS = (0.10, 0.20, 0.50)
OUT = Path("reports")


def arrays(df: pd.DataFrame, outcome: str = "visit") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return df[FEATURES].to_numpy("float32"), df.treatment.to_numpy(), df[outcome].to_numpy()


def note(run: str, settings: dict, scores: dict) -> None:
    """Keep every run in MLflow when it's installed. The study doesn't depend on it."""
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment("promo-uplift")
    with mlflow.start_run(run_name=run):
        mlflow.log_params(settings)
        mlflow.log_metrics({k: v for k, v in scores.items() if isinstance(v, int | float)})


def summary(score: np.ndarray, t: np.ndarray, y: np.ndarray, chance: np.ndarray | None) -> dict[str, float]:
    at_30 = value.extra_per_1000(value.pick_top(score, BUDGET), t, y, chance)
    return {"extra_visits_at_30": at_30, "area": value.area(value.gain_curve(score, t, y, chance))}


def scoring_chance(ad_chance: learners.Score, x: np.ndarray, auc: float) -> np.ndarray | None:
    """The plan's rule: weight every score only when a model can guess who got the ad."""
    return ad_chance(x) if auc > GUESS_LIMIT else None


def choose(folder: Path, limit: int | None, device: str) -> None:
    df = load(folder, limit)
    fit, pick = df[df.part == "fit"], df[df.part == "choose"]
    out: dict = {
        "rows": len(df),
        "parts": df.part.value_counts().to_dict(),
        "share_with_ad": float(df.treatment.mean()),
    }
    open_parts = df[df.part != "closed"]
    out["balance"] = check.balance(open_parts)
    ad_chance = check.chance_of_ad(fit, device)
    out["guess_the_group_auc"] = auc = check.guess_the_group(ad_chance, pick)
    x, t, y = arrays(fit)
    nx, nt, ny = arrays(pick)
    chance = scoring_chance(ad_chance, nx, auc)
    out["weighted"] = chance is not None
    spread = ad_chance(nx)
    out["ad_chance"] = {k: float(np.percentile(spread, q)) for k, q in {"p1": 1, "p50": 50, "p99": 99}.items()}
    out["effect"] = {k: check.effect(pick, k, chance) for k in ("visit", "conversion")}
    out["effect_no_weights"] = {k: check.effect(pick, k) for k in ("visit", "conversion")}
    out["choose"] = {}
    for name, method in {"Likely visitors": learners.likely, **learners.UPLIFT}.items():
        start = time.time()
        score = method(x, t, y, ad_chance, device)(nx)
        out["choose"][name] = summary(score, nt, ny, chance) | {"seconds": round(time.time() - start)}
        note(name, learners.SETTINGS | {"trees": learners.TREES}, out["choose"][name])
        print(name, out["choose"][name], flush=True)
    out["picked"] = max(learners.UPLIFT, key=lambda k: out["choose"][k]["extra_visits_at_30"])
    OUT.mkdir(exist_ok=True)
    (OUT / "choose.json").write_text(json.dumps(out, indent=1))
    print("picked", out["picked"])


def final(folder: Path, limit: int | None, device: str) -> None:
    done = OUT / "final.json"
    if done.exists():
        raise SystemExit("The closed part was already scored. It is only allowed once.")
    chosen = json.loads((OUT / "choose.json").read_text())
    picked, auc = chosen["picked"], chosen["guess_the_group_auc"]
    df = load(folder, limit)
    fit, closed = df[df.part == "fit"], df[df.part == "closed"]
    x, t, y = arrays(fit)
    nx, nt, ny = arrays(closed)
    bought = closed.conversion.to_numpy()
    ad_chance = check.chance_of_ad(fit, device)
    chance = scoring_chance(ad_chance, nx, auc)
    likely = learners.likely(x, t, y, ad_chance, device)(nx)
    uplift = learners.UPLIFT[picked](x, t, y, ad_chance, device)(nx)
    a, b = value.pick_top(uplift, BUDGET), value.pick_top(likely, BUDGET)
    out: dict = {"picked": picked, "people": len(closed), "budget": BUDGET, "weighted": chance is not None}
    out["main"] = value.compare(a, b, nt, ny, chance)
    out["main_no_weights"] = value.compare(a, b, nt, ny)
    out["same_people_picked"] = float((a & b).sum() / a.sum())
    out["purchases"] = value.compare(a, b, nt, bought, chance)
    out["effect"] = {k: check.effect(closed, k, chance) for k in ("visit", "conversion")}
    out["everybody"] = 1000 * out["effect"]["visit"]["gap"]
    out["random"] = BUDGET * out["everybody"]
    out["other_budgets"] = {
        str(s): value.compare(value.pick_top(uplift, s), value.pick_top(likely, s), nt, ny, chance)
        for s in OTHER_BUDGETS
    }
    scores = {"uplift": uplift, "likely": likely}
    out["curve"] = {k: value.gain_curve(v, nt, ny, chance) for k, v in scores.items()}
    out["purchase_curve"] = {k: value.gain_curve(v, nt, bought, chance) for k, v in scores.items()}
    out["area"] = {k: value.area(v) for k, v in out["curve"].items()}
    worth = {"uplift": out["main"]["a"], "likely": out["main"]["b"], "random": out["random"]}
    out["offers_per_extra_visit"] = {k: value.break_even(v, BUDGET) for k, v in worth.items()}
    out["tenths"] = {k: tenths(v, closed, chance) for k, v in scores.items()}
    done.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("picked", "main", "purchases", "random", "everybody")}, indent=1))


def tenths(score: np.ndarray, people: pd.DataFrame, chance: np.ndarray | None) -> list[dict[str, float]]:
    """Ten equal groups from the highest score to the lowest, with what the ad really did in each."""
    rows = []
    for g in np.array_split(np.argsort(-score, kind="stable"), 10):
        real = check.effect(people.iloc[g], "visit", None if chance is None else chance[g])
        rows.append({"score": float(score[g].mean())} | real)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["choose", "final"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    {"choose": choose, "final": final}[a.step](a.data, a.limit, a.device)
