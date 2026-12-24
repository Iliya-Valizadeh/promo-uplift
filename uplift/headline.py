"""Save the few numbers my other pages show, so nobody has to type them.

Run: python -m uplift.headline
"""

import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def headline() -> dict[str, float]:
    final = json.loads((REPORTS / "final.json").read_text(encoding="utf-8"))
    choose = json.loads((REPORTS / "choose.json").read_text(encoding="utf-8"))
    return {
        "share_of_people": final["budget"],
        "share_of_extra_visits": round(final["main"]["a"] / final["everybody"], 4),
        "million_people_in_data": round(choose["rows"] / 1e6, 2),
    }


if __name__ == "__main__":
    (REPORTS / "headline.json").write_text(json.dumps(headline(), indent=1) + "\n", encoding="utf-8", newline="\n")
