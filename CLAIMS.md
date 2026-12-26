# Where each number comes from

`tests/test_claims.py` reads these files and fails if the README says something else.

| README says | Source |
|---|---|
| 96% of the extra visits, 4% from the other 70% | `reports/final.json`: main.a / everybody |
| 7.54, 2.26, 7.12 and 7.25 extra visits per 1,000 | `reports/final.json`: everybody, random, main.b, main.a |
| 133, 42 and 41 people to aim at for one extra visit | `reports/final.json`: offers_per_extra_visit, and 1000 / everybody |
| Tie: 0.12, from 0.05 below zero to 0.29 above | `reports/final.json`: main.gap, gap_low, gap_high |
| 5.93 against 5.42 at a 10% budget, 0.24 to 0.78 | `reports/final.json`: other_budgets 0.1 |
| 4.2 million people in the closed test | `reports/final.json`: people |
| 7 million people for training | `reports/choose.json`: parts.fit |
| Ten groups: extra visits per 1,000 people and the cost of one at 1 cent a person | `reports/worth_it.json`, made from `reports/final.json`: tenths.uplift |
| 0.510 when guessing who was in the ad group | `reports/choose.json`: guess_the_group_auc |
| 10.5 before and 7.6 after the correction, on the practice people | `reports/choose.json`: effect_no_weights and effect, visits |
| Email table, gaps of 1.1 and 2.1 | `reports/emails.json`: random, visits.a, visits.b, visits.gap |
| Purchases, 3 in 1,000 people | `reports/final.json`: effect.conversion.with_ad |

## Numbers my other pages show

| Claim | Value | Source |
|---|---|---|
| Share of people the ads are aimed at | 30% | `reports/headline.json#share_of_people` |
| Share of the extra visits they bring | 96% | `reports/headline.json#share_of_extra_visits` |
| People in the data, in millions | 14 | `reports/headline.json#million_people_in_data` |
