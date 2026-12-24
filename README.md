# Who should get the offer?

**Aiming ads at the right 30% of people brought 96% of the extra visits you would get from aiming them at everyone.** Tested once on 4.2 million people from real ad experiments, after every choice was fixed.

![Extra visits per 1,000 people at every budget](reports/gain.png)

## In plain words

Ads and discounts cost money. Many people would have come anyway, and many never will. So a store wants to find the people an offer really changes.

I trained models on 7 million people to find them. Then I checked the pick on people the models never saw. Ads were aimed at some of those people and not at the others, so the extra visits can be counted.

| Who the ads are aimed at | Extra visits per 1,000 people | People to aim at for one extra visit |
|---|---|---|
| Everyone | 7.5 | 133 |
| A random 30% | 2.3 | 133 |
| The 30% most likely to visit | 7.1 | 42 |
| The 30% the ads should change most | 7.2 | 41 |

So a store could stop paying for the other 70%. In this test they brought 4% of the extra visits.

### Do you need the harder method?

Not at this budget. Picking people by predicted change beat picking likely visitors by 0.12 visits per 1,000, and the 95% range goes from 0.05 below zero to 0.29 above. That was the main question, so the answer is a tie. With a small budget the harder method looks better: at 10% of people it brought 9% more extra visits (range 0.24 to 0.78 per 1,000). That was a side result, so I would test it again before spending on it.

## The ad test wasn't perfectly random

The test is supposed to put people in the ad group by chance. I trained a model to guess who was in it. It should have failed, and it did a little better than a coin flip (0.510 where 0.500 is a pure guess).

That small leak matters. A plain comparison says the ads brought 10.5 extra visits per 1,000 people. After correcting for who was more likely to be in the ad group, it's 7.6. I wrote the rule for this before training anything, and every number above uses the correction.

## The same method on a store's emails

[Kevin Hillstrom's test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) sent two emails to 64,000 customers of a real store.

| Email | Extra visits from a random 30% | From the 30% it should change most | From the 30% most likely to visit |
|---|---|---|---|
| Men's products | 23.0 | 26.2 | 25.1 |
| Women's products | 13.6 | 21.0 | 18.9 |

Per 1,000 customers. The two ways of picking are a tie here as well. This store's emails worked on almost everyone, so there is less to gain from picking.

## How it was tested

1. The [plan](docs/plan.md) was written and saved before any model was trained. It fixed the question, the score and what counts as a win.
2. Five methods, all with XGBoost and the same settings: likely visitors, and the S, T, X and DR learners.
3. One uplift method was picked on a separate 20% of the people.
4. The last 30% was scored once. The code refuses to score it again.

Every number here is listed with its source in [CLAIMS.md](CLAIMS.md), and a test checks them. What this can't tell you is in [docs/whats_weak.md](docs/whats_weak.md).

## Run it

```bash
pip install -e . pytest
pytest                            # 1 minute, no download
python -m uplift.email_test       # the email test, 1 minute
python -m uplift.study choose     # the big one, about 15 minutes on a free Kaggle notebook
```

## Data

[Criteo's uplift data](https://huggingface.co/datasets/criteo/criteo-uplift), version 2.1, from Diemert and others, A Large Scale Benchmark for Uplift Modeling (2018). CC BY-NC-SA 4.0. In the ad group the company tried to show people ads. Not everyone in it saw one. The code downloads it and checks that it's the same file. This repo has only totals, never people.
