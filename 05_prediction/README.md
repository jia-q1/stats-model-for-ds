# 05 Prediction

**Status:** done, using the two models from [`02_modeling`](../02_modeling/README.md) (see [Model used](#model-used)).

Scores every test session with an estimated probability of ending without a purchase, and answers the
business question about products with the product-browsing features.

**Business question:** Which product categories experience the highest rates of abandonment? Are there
certain products that are frequently abandoned?

The data has **no product category or product ID field**, and **no add-to-cart flag**. So we answer with
what the data does record: how many product pages a session viewed and how long it spent on them. The
target is `Abandon = 1 − Revenue`, which is strictly *session non-conversion*, not cart abandonment
(see [`../data/README.md`](../data/README.md)).

## How to run

```powershell
python 05_prediction/predict.py
```

It reads `data/processed/train.csv`, `test.csv` and `feature_sets.json`, prints 7 numbered sections to
the terminal, and writes tables and charts to `05_prediction/output/`. Each section is a `# %%` cell.
Packages: `numpy`, `pandas`, `matplotlib`.

## Model used

Logistic regression fitted on the training set (9,864 sessions) by maximum likelihood with the
Newton-Raphson algorithm, as in the course. Both models from the feature-engineering handoff are reported,
because PageValues partly measures the outcome [3]:

| Model | Features | Test AUC |
|:--|:--|--:|
| With PageValues | `with_pagevalues` + `New_Visitor_x_pos_PageValues` (52 parameters) | 0.917 |
| Without PageValues | `without_pagevalues` (49 parameters) | 0.750 |

The interaction is the one `02_modeling/README_feature_engineering.md` recommends keeping.
**If the modelling stage settles on a different specification, change the `MODELS` dictionary in
section 1 of `predict.py` and rerun.** Everything below updates automatically.

## Results (test set, 2,466 sessions)

### 1. Classifying sessions

Threshold = the training abandonment rate, 0.8453 (the empirical event probability, as in the course).
A session is flagged as high risk when its predicted probability is at least the threshold.

| Model | Sessions flagged | Share | Abandon rate if flagged | Abandon rate if not flagged |
|:--|--:|--:|--:|--:|
| With PageValues | 1,881 | 76.3% | 96.5% | 46.0% |
| Without PageValues | 1,440 | 58.4% | 92.5% | 73.3% |

### 2. Product browsing and abandonment

All test sessions ([chart](output/abandon_by_product_pages.png)):

| Product pages viewed | Sessions | Actual | Predicted, with PV | Predicted, without PV |
|:--|--:|--:|--:|--:|
| 0–5 | 455 | 94.9% | 95.8% | 95.9% |
| 6–15 | 657 | 87.8% | 88.7% | 87.9% |
| 16–30 | 577 | 80.4% | 80.6% | 82.2% |
| 31–60 | 451 | 81.2% | 78.6% | 80.6% |
| 61+ | 326 | 75.2% | 72.8% | 72.0% |

Overall, sessions that view more product pages are less likely to end without a purchase. Both models
track the actual rates closely in every band.

Sessions that reached a page with value, PageValues > 0 ([chart](output/abandon_by_product_pages_valuable.png)):

| Product pages viewed | Sessions | Actual | Predicted, with PV |
|:--|--:|--:|--:|
| 0–5 | 13 | 15.4% | 27.2% |
| 6–15 | 75 | 24.0% | 33.3% |
| 16–30 | 157 | 34.4% | 40.6% |
| 31–60 | 161 | 52.8% | 47.2% |
| 61+ | 152 | 56.6% | 47.8% |

Among these engaged sessions the pattern reverses: shoppers who view 31 or more product pages abandon
more than twice as often as those who view 15 or fewer (54.6% vs 22.7%). Long comparison browsing without a decision is the
risk signal. The model under-predicts this rise because PageValues is an average over the pages viewed,
so it already falls as browsing grows.

### 3. Example sessions

Typical session: median time per product page and exit rate; the most common value of each 0/1 feature
(at least one administrative page, with median time per administrative page; no informational page; bounce
rate above 0; not near a holiday); May, weekday, returning visitor and the reference levels of the other
categories.

| Session | P(abandon), with PV | P(abandon), without PV |
|:--|--:|--:|
| New visitor, Nov, 10 product pages, reached a page with value | 9.4% | 71.9% |
| Returning visitor, Nov, 10 product pages, reached a page with value | 23.4% | 78.1% |
| Returning visitor, May, 10 product pages, reached a page with value | 57.6% | 87.2% |
| Returning visitor, May, 10 product pages, no page with value | 97.8% | 87.2% |
| Returning visitor, May, 3 product pages, no page with value, exit rate 10 pp | 99.3% | 98.3% |

## Answer to the business question

- We can't name product categories or products: the data doesn't record them.
- Product-browsing depth is still a useful predictor. Sessions with 5 or fewer product pages almost never
  convert (95% abandon).
- Among shoppers who reach a page with value, heavy browsers (31+ product pages) are the most likely to
  leave without buying (53–57%), so they are the best target for reminders, comparison tools or live chat.

## Limitations

- The target is session non-conversion, not cart abandonment.
- The with-PageValues model predicts much better (AUC 0.917 vs 0.750), but PageValues is computed from
  pages viewed before a purchase, so it isn't fully available before the outcome [3]. For real-time
  intervention, the without-PageValues model is the safer choice.
- Month effects partly reflect how the data was sampled (Jan and Apr are missing) [2, 7].

## Files

| File | Contents |
|:--|:--|
| `predict.py` | Fits both models, scores the test set, writes everything below |
| `output/test_predictions.csv` | Each test session: actual outcome, product pages, predicted probabilities and flags for both models |
| `output/flag_summary.csv` | Section 1 table |
| `output/abandon_by_product_pages.csv`, `.png` | Section 2, all sessions |
| `output/abandon_by_product_pages_valuable.csv`, `.png` | Section 2, sessions with PageValues > 0 |
| `output/example_sessions.csv` | Section 3 table |
| `output/predicted_probability_histogram.png` | Distribution of predicted probabilities for both models |
| `output/coefficients_with_pagevalues.csv`, `output/coefficients_without_pagevalues.csv` | Estimates, standard errors and odds ratios |
| `slides/Prediction_Section.pptx` | Presentation slides for this section, with the speaker script in the notes |
