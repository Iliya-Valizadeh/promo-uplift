"""Every number in the README has to match the result files."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
FINAL, CHOOSE, EMAILS = (json.loads((ROOT / f"reports/{n}.json").read_text()) for n in ("final", "choose", "emails"))
MAIN = FINAL["main"]


def test_headline():
    share = MAIN["a"] / FINAL["everybody"]
    assert f"brought {share:.0%} of the extra visits" in README
    assert f"other 70% brought only {1 - share:.0%} of the extra visits" in README
    assert f"{FINAL['people'] / 1e6:.1f} million people" in README
    assert f"{CHOOSE['parts']['fit'] / 1e6:.0f} million people" in README


def test_main_table():
    ads, all_ads = FINAL["offers_per_extra_visit"], 1000 / FINAL["everybody"]
    for name, visits, cost in (
        ("Everyone", FINAL["everybody"], all_ads),
        ("A random 30%", FINAL["random"], ads["random"]),
        ("The 30% most likely to visit", MAIN["b"], ads["likely"]),
        ("The 30% the ads should change most", MAIN["a"], ads["uplift"]),
    ):
        assert f"| {name} | {visits:.2f} | {cost:.0f} |" in README


def test_tie_and_small_budget():
    assert MAIN["gap_low"] < 0 < MAIN["gap_high"], "the README calls it a tie"
    assert f"by {MAIN['gap']:.2f} visits" in README
    assert f"{-MAIN['gap_low']:.2f} below zero to {MAIN['gap_high']:.2f} above" in README
    small = FINAL["other_budgets"]["0.1"]
    assert f"{small['a']:.2f} extra visits per 1,000 against {small['b']:.2f}" in README
    assert small["gap_low"] > 0 and f"({small['gap_low']:.2f} to {small['gap_high']:.2f})" in README


def test_cost_table():
    from uplift.worth_it import groups_worth_it, worth_it

    saved = json.loads((ROOT / "reports/worth_it.json").read_text(encoding="utf-8"))
    assert saved == worth_it()
    names = ("1st", "2nd", "3rd", "4th", "5th", "6th")
    rows = zip(names, saved["extra_visits_per_1000"], saved["dollars_per_visit_at_one_cent"], strict=False)
    for name, visits, cost in rows:
        assert f"| {name} | {visits:.1f} | ${cost:.2f} |" in README
    assert f"| Last four, on average | {saved['last_four_groups_per_1000']:.2f} |" in README
    gaps = [t["gap"] for t in FINAL["tenths"]["uplift"]]
    assert groups_worth_it(gaps, 5.00) == 3 and "worth $5, stop after the third group" in README
    assert groups_worth_it(gaps, 0.50) == 1 and "worth 50 cents, stop after the first one" in README


def test_correction():
    assert f"({CHOOSE['guess_the_group_auc']:.3f} where" in README
    assert f"{1000 * CHOOSE['effect_no_weights']['visit']['gap']:.1f} extra visits per 1,000. After" in README
    assert (
        f"it's {1000 * CHOOSE['effect']['visit']['gap']:.1f}, and the closed test gave {FINAL['everybody']:.1f}"
        in README
    )


def test_emails():
    gaps = [f"{EMAILS[k]['visits']['gap']:.1f}" for k in ("Men's email", "Women's email")]
    assert f"are {gaps[0]} and {gaps[1]}, and both could be zero" in README
    for name, key in (("Men's products", "Men's email"), ("Women's products", "Women's email")):
        e = EMAILS[key]
        assert e["visits"]["gap_low"] < 0 < e["visits"]["gap_high"], "the README calls it a tie"
        assert f"| {name} | {e['random']:.1f} | {e['visits']['a']:.1f} | {e['visits']['b']:.1f} |" in README


def test_numbers_for_other_pages():
    from uplift.headline import headline

    assert json.loads((ROOT / "reports/headline.json").read_text(encoding="utf-8")) == headline()
