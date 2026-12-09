# 04 Evaluation

**Status:** done, using the same model specification as `05_prediction` (see [Models compared](#models-compared)).

Measures how good the logistic regression is: how well it ranks sessions, whether its probabilities can be
trusted, and what it can and can't be used for.

**Business question:** Which product categories experience the highest rates of abandonment? Are there
certain products that are frequently abandoned?

The data has **no product category or product ID field**, and **no add-to-cart flag** (see
[`../05_prediction/README.md`](../05_prediction/README.md)). The target is `Abandon = 1 − Revenue`, which
is strictly *session non-conversion*. So the evaluation judges the model that answers the question with
browsing depth, and says how far its answer can be trusted.

## How to run

```powershell
pip install -r requirements.txt
python 04-evaluation/evaluate.py
```

It reads `data/processed/train.csv`, `test.csv` and `feature_sets.json`, prints 14 numbered sections to the
terminal, and writes tables and charts to `04-evaluation/output/`. The run takes under a minute and is
reproducible (seed 42). Packages: `numpy`, `pandas`, `matplotlib`, `statsmodels`, `scikit-learn` and
`scipy`, all listed in `requirements.txt`.

## Models compared

All are unpenalised logistic regressions, fitted on the training set (9,864 sessions) and scored once on the
test set (2,466 sessions, 382 purchases). Models B and C are exactly the two models reported in
`05_prediction`.

| Model | Features | Parameters |
|:--|:--|--:|
| A | `with_pagevalues` | 51 |
| B | A + `New_Visitor_x_pos_PageValues` (= "with PageValues" in `05_prediction`) | 52 |
| C | `without_pagevalues` (= "without PageValues" in `05_prediction`) | 49 |
| D | C + `Weekend_x_New_Visitor` | 50 |

If the modelling stage settles on a different specification, change the `MODELS` dictionary in section 1 of
`evaluate.py` and rerun.

## Results (test set, 2,466 sessions)

### 1. Ranking sessions

| Model | Test AUC (95% CI) | PR-AUC for purchase | Brier | Calibration slope |
|:--|:--|--:|--:|--:|
| A | 0.916 (0.899 – 0.931) | 0.689 | 0.0733 | 0.975 |
| B | **0.917** (0.900 – 0.932) | 0.696 | 0.0732 | 0.975 |
| C | **0.750** (0.727 – 0.773) | 0.334 | 0.1175 | 0.870 |
| D | 0.751 (0.726 – 0.774) | 0.337 | 0.1173 | 0.872 |

A model with no information has PR-AUC 0.155 (the purchase rate) and a constant-prediction Brier score of
0.131. Adding PageValues raises AUC by 0.166 (95% CI 0.146 – 0.189). Train and test AUC differ by only
0.006 – 0.022, and 5-fold cross-validation gives the same picture (B 0.918 ± 0.008, C 0.760 ± 0.012).
Charts: [ROC and PR](output/01_roc_pr.png), [calibration](output/02_calibration.png).

### 2. Probabilities are well calibrated, so don't use class weights

Hosmer–Lemeshow p-values are 0.14 – 0.98 (10 groups; tested on the held-out set, so 10 degrees of freedom). Balanced class weights leave AUC unchanged but pull the average
predicted abandonment from 84% down to 69% (B) and 58% (C), against 84.5% observed, and raise the Brier score
from 0.073 to 0.112 (B) and from 0.118 to 0.205 (C). To catch more purchasers, move the threshold instead.

### 3. Thresholds and targeting

Purchase is the positive class here. The threshold on P(purchase) is the one that maximises F1 on out-of-fold
training predictions, applied once to the test set.

| Model | Threshold | Purchases found (of 382) | False alarms | Precision | Recall |
|:--|--:|--:|--:|--:|--:|
| B | 0.38 | 274 | 149 | 64.8% | 71.7% |
| C | 0.16 | 272 | 729 | 27.2% | 71.2% |

At a 0.5 cut-off C finds only 22 purchasers and its accuracy (0.847) is the same as always predicting
"abandon". Ranking sessions by predicted purchase probability, the top 20% under B contain **76.7%** of all
purchases (lift 3.8); under C, 44.2% (lift 2.2). Charts: [thresholds](output/03_thresholds.png),
[gain](output/04_gain.png).

`05_prediction` flags a session when P(abandon) is at least the training abandonment rate, 0.845. That rule
and the F1 thresholds above answer different questions, so their flag counts differ; both are valid.

### 4. Subgroups

Predicted abandonment is within 2.4 percentage points of the observed rate for visitor type, weekday/weekend
and every product-browsing quintile. The large gaps are in small groups (September, +6.9 points for B,
n = 81; traffic source 8 for C, −12.2 points, n = 66). Model C ranks poorly among sessions that browsed more
(AUC 0.66 – 0.73 outside the lowest browsing quintile) and for new visitors (0.68). Chart:
[subgroups](output/05_subgroups.png).

| Product pages viewed (quintile) | Sessions | Actual | B predicted | C predicted |
|:--|--:|--:|--:|--:|
| Q1 (fewest) | 494 | 95.1% | 95.8% | 95.7% |
| Q2 | 493 | 87.4% | 88.9% | 88.5% |
| Q3 | 493 | 83.8% | 84.0% | 83.8% |
| Q4 | 493 | 79.1% | 76.8% | 79.9% |
| Q5 (most) | 493 | 77.1% | 75.4% | 75.1% |

### 5. Robustness

- Dropping the 95 duplicate training rows or adding an L2 penalty doesn't change performance
  (B AUC 0.917, C AUC 0.750 in both cases).
- **Unseen months:** trained on Feb – Oct and tested on the November/December sessions (n = 952), model B's
  AUC falls from 0.869 to 0.816 and it over-predicts abandonment by 6.4 – 8.7 points (79.1% observed). The
  range depends on how a month the model hasn't seen is scored: as the reference month May (87.8% predicted)
  or with no month terms at all (85.5%). Either way, Nov/Dec convert better than the other months
  predict. The model describes this year's pattern; it isn't a forecast for a new season.
- No sign of misfit: largest Cook's distance 0.0065, no separation (largest standard error 0.63).

### 6. Model comparison and odds ratios

- Adding `New_Visitor_x_pos_PageValues`: likelihood-ratio χ² = 13.7, p = 0.0002 (OR 0.43, CI 0.27 – 0.68), but
  test AUC rises by only 0.001. It helps interpretation, not prediction.
- Adding `Weekend_x_New_Visitor`: p = 0.020, above the Bonferroni threshold of 0.0125 used in the
  feature-engineering notes, and BIC prefers C. It is optional.
- Key odds ratios (model C): exit rate 1.28 per percentage point, time per product page 0.69, product pages
  0.78, new visitor 0.72, November 0.52, traffic source 13: 2.2, source 8: 0.60. Chart:
  [odds ratios](output/06_odds_ratios.png).
- `zero_dur_with_pages` has OR 0.042 although 99% of those sessions abandon. Read it together with time per
  page, which is set to 0 for them; it isn't interpretable on its own.

## What the evaluation says about the business question

- The model gives **trustworthy probabilities** and ranks sessions well when PageValues is included
  (AUC 0.917). Without it, performance is modest (AUC 0.750).
- It can't name product categories or products. What it supports is a session-level answer: sessions with few
  product pages, short time per page, high exit rates and traffic source 13 abandon most.
- Use the model **without** PageValues to judge what browsing behaviour alone can predict, and the model
  **with** it as an upper bound.

## Limitations

- The target is session non-conversion, not cart abandonment.
- PageValues partly measures the outcome, so model B's results aren't available before a session ends.
- One test split: 382 purchasers, so AUC intervals are about ±0.016 (B) to ±0.023 (C) wide.
- Thresholds are statistical (F1), not business-driven. A real campaign should set them from the cost of an
  intervention and the value of a recovered sale.
- Some feature choices were informed by an EDA run on the full dataset, and 46 test sessions (1.9%) are
  exact copies of training rows. Both slightly favour the test scores.
- Month effects are large and the data covers 10 months only, so the model doesn't transfer to unseen months.

## Files

| File | Contents |
|:--|:--|
| `evaluate.py` | Fits the four models, evaluates them on the test set, writes everything below |
| `report (1).docx` | Written report with the charts and tables integrated |
| `output/model_comparison.csv` | AUC, PR-AUC, Brier, calibration, AIC/BIC, cross-validation and chosen threshold for each model |
| `output/thresholds.csv`, `output/gain_lift.csv` | Section 3 tables |
| `output/class_weights.csv` | Section 2 table |
| `output/subgroups_model_B.csv`, `output/subgroups_model_C.csv`, `output/traffic_type_model_C.csv` | Section 4 tables |
| `output/robustness.csv`, `output/likelihood_ratio_tests.csv` | Sections 5 and 6 tables |
| `output/odds_ratios_model_B.csv`, `output/odds_ratios_model_C.csv` | Estimates, 95% intervals and p-values |
| `output/test_predictions.csv` | Actual outcome and predicted probability of abandoning, for each test session and model |
| `output/01_roc_pr.png` … `06_odds_ratios.png` | Six charts |
| `Evaluation_Section.pptx` | Two presentation slides for this section, with the speaker script in the notes |
