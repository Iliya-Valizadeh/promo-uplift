# Who should get the offer?

**Aiming ads at the right 30% of people brought 96% of the extra visits you would get from aiming them at everyone.** Tested once on 4.2 million people from real ad experiments, after every choice was fixed.

![Extra visits per 1,000 people at every budget](reports/gain.png)

## In plain words

Ads and discounts cost money. Many people would have come anyway, and many never will. So a store wants to find the people an offer really changes.

I trained models on 7 million people to find them. Then I checked the pick on people the models never saw. Ads were aimed at some of those people and not at the others, so the extra visits can be counted.

| Who the ads are aimed at | Extra visits per 1,000 people | People to aim at for one extra visit |
|---|---|---|
| Everyone | 7.54 | 133 |
| A random 30% | 2.26 | 133 |
| The 30% most likely to visit | 7.12 | 42 |
| The 30% the ads should change most | 7.25 | 41 |

The other 70% brought only 4% of the extra visits. **My advice is to aim the ads only at the 30%** and spend the rest of the money somewhere else.

### Do you need the harder method?

Not at this budget. Picking people by predicted change beat picking likely visitors by 0.12 visits per 1,000, and the real gap could easily be zero (95% range: 0.05 below zero to 0.29 above). That was the main question, so the answer is a tie.

With a small budget the harder method looks better. At 10% of people it brought 5.93 extra visits per 1,000 against 5.42, and the range for that gap stays above zero (0.24 to 0.78). That was a side result, so I would test it again before spending on it.

### When is it worth it?

The 30% is one budget. The right number depends on your prices, so here is the closed test cut into ten equal groups, from the people the ads should change most to the least. The last column says what one extra visit costs if it costs 1 cent to aim ads at a person.

| Group of 10% | Extra visits per 1,000 people | Cost of one extra visit |
|---|---|---|
| 1st | 59.3 | $0.17 |
| 2nd | 9.7 | $1.03 |
| 3rd | 2.9 | $3.45 |
| 4th | 1.4 | $7.31 |
| 5th | 0.9 | $10.78 |
| 6th | 0.7 | $13.56 |
| Last four, on average | 0.05 | can't tell it from zero |

Keep adding groups while a visit is worth more to you than it costs. If a visit is worth $5, stop after the third group. If it's worth 50 cents, stop after the first one. Aiming at everyone hides this, because the first group pays for all the others.

## The ad test wasn't perfectly random

The test is supposed to put people in the ad group by chance. I trained a model to guess who was in it. It should have failed, and it did a little better than a coin flip (0.510 where 0.500 is a pure guess).

That small leak matters, because the people who were a bit more likely to be in the ad group are also the ones who visit more anyway. On the practice people a plain comparison says the ads brought 10.5 extra visits per 1,000. After the correction it's 7.6, and the closed test gave 7.5. I wrote the rule for this before training anything, and every number above uses the correction.

## The same method on a store's emails

[Kevin Hillstrom's test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) sent two emails to 64,000 customers of a real store.

| Email | Extra visits from a random 30% | From the 30% it should change most | From the 30% most likely to visit |
|---|---|---|---|
| Men's products | 23.0 | 26.2 | 25.1 |
| Women's products | 13.6 | 21.0 | 18.9 |

Per 1,000 customers. The gaps between the two ways are 1.1 and 2.1, and both could be zero, so it's a tie here as well. Picking helps less with these emails than with the ads.

## How it was tested

1. The [plan](docs/plan.md) was written and saved before any model was trained. It fixed the question, the score and what counts as a win.
2. Five standard methods with the same settings: one that finds likely visitors and four that guess who the ads change. They are called the S, T, X and DR learners, and all of them use XGBoost.
3. One uplift method was picked on a separate 20% of the people.
4. The last 30% was scored once. The code stops if somebody tries to score it again.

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
