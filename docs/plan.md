# Plan, written before any model was trained

December 24, 2026. The commit date of this file is the proof. Any change after this gets its own line at the bottom with a date and a reason.

## The question

A store can only afford to send an offer to some of its customers. Two ways to pick them:

1. **Likely buyers.** Pick the people most likely to respond when they get the offer. This is what most marketing teams do.
2. **People the offer changes.** Pick the people whose chance of responding goes up the most because of the offer. This is called uplift.

**Main question: with offers for 30% of people, does picking by predicted change bring more extra visits than picking likely visitors?**

## The data

[Criteo's uplift data](https://huggingface.co/datasets/criteo/criteo-uplift), version 2.1: 13,979,592 people from real advertising tests. A random part of them never got the ads. There are 12 anonymous numbers for each person, and whether the person visited or bought. The licence is CC BY-NC-SA 4.0, so this repo links to the data and doesn't copy it.

| Part | Share | Used for |
|---|---|---|
| fit | 50% | training |
| choose | 20% | every choice: settings, which method |
| closed | 30% | scored once, at the end |

The split is random by row with a fixed seed, made before training.

## Checks before any model

1. Was it really random? The share who got the ad should not depend on the 12 numbers. I compare averages between the two groups, and I train a model to guess who got the ad. If it does better than guessing (AUC above 0.51 on people it hasn't seen), the simple comparison isn't safe and every result below uses weights from that model.
2. The plain effect of the ads on visits and on purchases, with 95% intervals.

## The methods

All use XGBoost with the same settings, so the comparison is about the idea and not the tuning.

- **Likely visitors:** chance of a visit, trained on people who got the ad.
- **S learner:** one model that sees the ad as one more input.
- **T learner:** one model for people who got the ad, one for people who didn't. The difference is the uplift.
- **X learner** and **DR learner:** two ways to fix the T learner when one group is much smaller, which it is here (85% got the ad).

The uplift method that does best on the *choose* part goes to the final test. Only that one.

## How it is scored

- **Main score:** extra visits per 1,000 people in the whole audience when the top 30% get the ad. Inside the picked group it's the visit rate of people who got the ad minus the visit rate of people who didn't, times 30%.
- The main result is the difference between the two ways of picking, with a 95% interval from 10,000 bootstrap draws on the same people.
- **Uplift wins** only if the whole interval is above zero. If it includes zero, the answer is "no difference I can show", and I say that at the top.
- Second scores, for detail only: extra purchases, budgets of 10%, 20% and 50%, and the area under the gain curve.

## The money question

The data has no prices. So I show the result as a break-even line: how much a visit must be worth, compared to the cost of one offer, before each way of picking pays.

## Second dataset

The same code runs on [Hillstrom's email test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (64,000 customers, with real spending). It is a second run of the method, not proof that a model from one company works at another. I already read this dataset once in my A/B testing toolkit, so it can't be a surprise test.

## What I expect

On this data other people found that uplift models beat random picking clearly and beat simple response models by a little or not at all. I expect a small difference. A tie is a real result: it would mean the simple way is good enough here.

## Notes added later

- **December 24, 2:15 AM, before the closed part was opened.** Check 1 came out at AUC 0.5102, just above the 0.51 limit. So the ad was almost random but not fully, and the rule above applies: every score is weighted by each person's chance of getting the ad. That chance comes from the model in check 1, trained on the *fit* part and rounded to three decimals. The X and DR learners use the same chance in training. Nothing else changed. The first unweighted run on the *choose* part is kept in `reports/choose_no_weights.json`.
- **December 24, 2:45 AM, before the email test was run and before the closed part's result was read.** How the second dataset is scored. It has two emails, one for men's products and one for women's, so there are two tests of about 42,700 customers each: that email against no email. The data is small, so it isn't cut into three parts. Every customer gets a score from models that never saw them (five folds), and the top 30% is picked inside each fold. The two ways to pick are likely visitors and the S learner, because the S learner won on the *choose* part. There is no new choice to make. The settings stay the same. Main score: extra visits per 1,000 customers, with the same 95% interval. Extra spending in dollars is a detail, because fewer than 1 in 100 customers bought anything.
