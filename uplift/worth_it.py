"""What one extra visit costs in each tenth of the people, from the closed test.

The people are ranked by how much the ads should change them and cut into ten equal groups.
Aiming at one more group pays if a visit is worth more than what it costs in that group.

Run: python -m uplift.worth_it
"""

import json
from pathlib import Path
from typing import Any

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CENT = 0.01  # what it costs to aim ads at one person, in dollars. Put your own price here.


def cost_of_a_visit(gap: float, price: float = CENT) -> float | None:
    """Dollars for one extra visit, when a group gains `gap` visits per person."""
    return price / gap if gap > 0 else None


def groups_worth_it(gaps: list[float], visit_value: float, price: float = CENT) -> int:
    """How many groups to aim at, best first, before a visit costs more than it is worth."""
    count = 0
    for gap in gaps:
        cost = cost_of_a_visit(gap, price)
        if cost is None or cost > visit_value:
            break
        count += 1
    return count


def worth_it() -> dict[str, Any]:
    final = json.loads((REPORTS / "final.json").read_text(encoding="utf-8"))
    tenths = final["tenths"]["uplift"]
    gaps = [t["gap"] for t in tenths]
    return {
        "extra_visits_per_1000": [round(1000 * g, 2) for g in gaps],
        "low": [round(1000 * t["low"], 2) for t in tenths],
        "high": [round(1000 * t["high"], 2) for t in tenths],
        "dollars_per_visit_at_one_cent": [
            None if (c := cost_of_a_visit(g)) is None else round(c, 2) for g in gaps
        ],
        "last_four_groups_per_1000": round(1000 * sum(gaps[6:]) / 4, 2),
    }


if __name__ == "__main__":
    (REPORTS / "worth_it.json").write_text(json.dumps(worth_it(), indent=1) + "\n", encoding="utf-8", newline="\n")
