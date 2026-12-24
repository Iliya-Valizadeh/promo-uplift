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


def summary(score: np.ndarray, t: np.ndarray, y: np.ndarray) -> dict[str, float]:
    curve = value.gain_curve(score, t, y)
    return {"extra_visits_at_30": value.extra_per_1000(value.pick_top(score, BUDGET), t, y), "area": value.area(curve)}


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
    out["guess_the_group_auc"] = check.guess_the_group(fit, pick, device)
    out["effect"] = {k: check.effect(open_parts, k) for k in ("visit", "conversion")}
    x, t, y = arrays(fit)
    nx, nt, ny = arrays(pick)
    p = float(t.mean())
    out["choose"] = {}
    for name, method in {"Likely visitors": learners.likely, **learners.UPLIFT}.items():
        start = time.time()
        score = method(x, t, y, p, device)(nx)
        out["choose"][name] = summary(score, nt, ny) | {"seconds": round(time.time() - start)}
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
    picked = json.loads((OUT / "choose.json").read_text())["picked"]
    df = load(folder, limit)
    x, t, y = arrays(df[df.part == "fit"])
    closed = df[df.part == "closed"]
    nx, nt, ny = arrays(closed)
    bought = closed.conversion.to_numpy()
    p = float(t.mean())
    likely = learners.likely(x, t, y, p, device)(nx)
    uplift = learners.UPLIFT[picked](x, t, y, p, device)(nx)
    a, b = value.pick_top(uplift, BUDGET), value.pick_top(likely, BUDGET)
    out: dict = {"picked": picked, "people": len(closed), "budget": BUDGET, "main": value.compare(a, b, nt, ny)}
    out["same_people_picked"] = float((a & b).sum() / a.sum())
    out["purchases"] = value.compare(a, b, nt, bought)
    out["random"] = 1000 * BUDGET * (ny[nt == 1].mean() - ny[nt == 0].mean())
    out["everybody"] = float(1000 * (ny[nt == 1].mean() - ny[nt == 0].mean()))
    out["other_budgets"] = {
        str(s): value.compare(value.pick_top(uplift, s), value.pick_top(likely, s), nt, ny) for s in OTHER_BUDGETS
    }
    out["curve"] = {"uplift": value.gain_curve(uplift, nt, ny), "likely": value.gain_curve(likely, nt, ny)}
    out["area"] = {k: value.area(v) for k, v in out["curve"].items()}
    out["offers_per_extra_visit"] = {
        "uplift": value.break_even(out["main"]["a"], BUDGET), "likely": value.break_even(out["main"]["b"], BUDGET),
        "random": value.break_even(out["random"], BUDGET),
    }  # fmt: skip
    out["tenths"] = tenths(uplift, nt, ny)
    done.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("picked", "main", "purchases", "random", "everybody")}, indent=1))


def tenths(score: np.ndarray, t: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    """Ten equal groups from highest to lowest predicted uplift, with what really happened in each."""
    groups = np.array_split(np.argsort(-score, kind="stable"), 10)
    rows = []
    for g in groups:
        a, b = y[g][t[g] == 1], y[g][t[g] == 0]
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        gap = a.mean() - b.mean()
        rows.append({"predicted": float(score[g].mean()), "real": float(gap), "low": float(gap - 1.96 * se),
                     "high": float(gap + 1.96 * se)})  # fmt: skip
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["choose", "final"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    {"choose": choose, "final": final}[a.step](a.data, a.limit, a.device)
