"""Every test uses made-up people whose true uplift is known."""

import numpy as np
import pytest

from uplift.data import SHARES, split
from uplift.learners import UPLIFT, likely
from uplift.value import area, break_even, compare, extra_per_1000, gain_curve, pick_top


def people(n=60_000, seed=1):
    """x0 decides who visits anyway. x1 decides who the ad changes. The two have nothing to do with each other."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 4)).astype("float32")
    t = (r.random(n) < 0.85).astype(int)
    base = 1 / (1 + np.exp(1.5 - 1.5 * x[:, 0]))
    lift = 0.15 * (x[:, 1] > 0.5) * (1 - base)
    y = (r.random(n) < base + t * lift).astype(int)
    return x, t, y, lift


def test_split_is_fixed_and_has_the_right_shares():
    a = split(200_000)
    assert (a == split(200_000)).all()
    for name, share in SHARES.items():
        assert abs((a == name).mean() - share) < 0.005


def test_pick_top_takes_the_exact_share_even_with_ties():
    assert pick_top(np.zeros(1000), 0.3).sum() == 300
    score = np.arange(10.0)
    assert pick_top(score, 0.2).tolist() == [False] * 8 + [True] * 2


def test_value_matches_the_known_answer():
    _, t, y, lift = people(400_000)
    chosen = pick_top(lift, 0.3)
    assert extra_per_1000(chosen, t, y) == pytest.approx(1000 * np.mean(chosen * lift), abs=2.0)


def test_compare_agrees_with_the_direct_count_and_with_plain_resampling():
    x, t, y, lift = people(20_000)
    a, b = pick_top(lift, 0.3), pick_top(x[:, 0], 0.3)
    got = compare(a, b, t, y, draws=4000)
    assert got["a"] == pytest.approx(extra_per_1000(a, t, y))
    assert got["b"] == pytest.approx(extra_per_1000(b, t, y))
    r, gaps = np.random.default_rng(3), []
    for _ in range(1500):
        i = r.integers(0, len(y), len(y))
        gaps.append(extra_per_1000(a[i], t[i], y[i]) - extra_per_1000(b[i], t[i], y[i]))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    width = hi - lo
    assert abs(got["gap_low"] - lo) < 0.12 * width
    assert abs(got["gap_high"] - hi) < 0.12 * width


def test_weights_fix_an_ad_that_was_not_random():
    """Here people who visit anyway get the ad more often. A plain comparison is wrong, the weighted one isn't."""
    r = np.random.default_rng(4)
    keen = r.random(400_000) < 0.5
    chance = np.where(keen, 0.9, 0.7)
    t = (r.random(len(keen)) < chance).astype(int)
    y = (r.random(len(keen)) < np.where(keen, 0.4, 0.1) + 0.05 * t).astype(int)
    everybody = np.ones(len(keen), dtype=bool)
    assert extra_per_1000(everybody, t, y) > 90
    assert extra_per_1000(everybody, t, y, chance) == pytest.approx(50, abs=5)
    half = np.arange(len(keen)) % 2 == 0
    got = compare(everybody, half, t, y, chance, draws=1000)
    assert got["a"] == pytest.approx(extra_per_1000(everybody, t, y, chance))
    assert got["b"] == pytest.approx(extra_per_1000(half, t, y, chance))
    assert got["a_low"] < 50 < got["a_high"]


def test_same_choice_gives_no_gap():
    _, t, y, lift = people(5_000)
    a = pick_top(lift, 0.3)
    got = compare(a, a, t, y, draws=200)
    assert got["gap"] == got["gap_low"] == got["gap_high"] == 0


@pytest.mark.parametrize("name", list(UPLIFT))
def test_uplift_learners_beat_likely_buyers_when_the_two_differ(name):
    x, t, y, _ = people(60_000, seed=1)
    nx, _, _, lift = people(60_000, seed=2)

    def p(rows):
        return np.full(len(rows), 0.85)

    found = np.mean(pick_top(UPLIFT[name](x, t, y, p, "cpu")(nx), 0.3) * lift)
    simple = np.mean(pick_top(likely(x, t, y, p, "cpu")(nx), 0.3) * lift)
    assert found > 1.3 * simple


def test_gain_curve_ends_at_the_plain_effect_and_random_scores_have_no_area():
    _, t, y, lift = people(100_000)
    curve = gain_curve(lift, t, y)
    assert curve[-1] == pytest.approx(1000 * (y[t == 1].mean() - y[t == 0].mean()))
    noise = gain_curve(np.random.default_rng(5).random(len(y)), t, y)
    assert area(curve) > 5 * abs(area(noise))


def test_break_even():
    assert break_even(10, 0.3) == pytest.approx(30)
    assert break_even(-1, 0.3) == float("inf")


def test_dollars_counts_extra_spending_for_the_picked_people():
    from uplift.email_test import dollars

    n = 40_000
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, n)
    good = np.arange(n) < n * 0.3  # the email makes these people spend 10 dollars more
    spend = 5 + 10.0 * (good & (t == 1)) + rng.normal(0, 1, n)
    out = dollars(good, ~good & (np.arange(n) < n * 0.6), t, spend, draws=200)
    assert out["a"] == pytest.approx(3000, rel=0.02)
    assert abs(out["b"]) < 30
    assert out["gap_low"] < 3000 < out["gap_high"]


def test_every_customer_is_in_one_fold_and_folds_are_the_same_size():
    from uplift.email_test import folds

    sizes = np.bincount(folds(1003))
    assert sizes.sum() == 1003 and sizes.max() - sizes.min() <= 1
