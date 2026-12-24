# Where each number comes from

`tests/test_claims.py` reads these files and fails if the README says something else.

| README says | Source |
|---|---|
| 96% of the extra visits, 4% from the other 70% | `reports/final.json`: main.a / everybody |
| 7.5, 2.3, 7.1 and 7.2 extra visits per 1,000 | `reports/final.json`: everybody, random, main.b, main.a |
| 133, 42 and 41 people to aim at for one extra visit | `reports/final.json`: offers_per_extra_visit, and 1000 / everybody |
| Tie: 0.12, from 0.05 below zero to 0.29 above | `reports/final.json`: main.gap, gap_low, gap_high |
| 9% more at a 10% budget, 0.24 to 0.78 | `reports/final.json`: other_budgets 0.1 |
| 4.2 million people in the closed test | `reports/final.json`: people |
| 7 million people for training | `reports/choose.json`: parts.fit |
| 0.510 when guessing who was in the ad group | `reports/choose.json`: guess_the_group_auc |
| 10.5 before and 7.6 after the correction | `reports/choose.json`: effect_no_weights and effect, visits |
| Email table | `reports/emails.json`: random, visits.a, visits.b |
| Purchases, 3 in 1,000 people | `reports/final.json`: effect.conversion.with_ad |
