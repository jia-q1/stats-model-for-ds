# Feature engineering

Turns the raw UCI Online Shoppers data into model-ready features. 

Each decision is linked to an EDA finding: [n] refers to finding n in `01_eda/findings.md`.

## How to run

Make sure `online_shoppers_intention.csv` is in `data/`. The notebook looks for the CSV in `../data/`, `data/` or next to the notebook, so it runs on any computer without changing paths. Packages: `numpy`, `pandas`.

## Outputs

All outputs are written to `data/processed/`:

| File | Contents |
|:--|:--|
| `train.csv` | Training set (80%, 9,864 sessions): engineered features + `Abandon` |
| `test.csv` | Test set (20%, 2,466 sessions), same columns |
| `feature_sets.json` | Column lists for each model version (see below) |
| `feature_dictionary.md` | Every feature: source, transformation, reason |

The target is `Abandon = 1 − Revenue` (1 = the session ended without a purchase). Both sets keep the overall abandonment rate of 84.5%.

## Decisions

Set at the top of the notebook:

| Setting | Value | Note |
|:--|:--|:--|
| `SEED` | 42 | Makes the split reproducible |
| `TEST_SIZE` | 0.2 | 80/20 split, stratified by `Abandon` [1] |
| `DROP_DUPLICATES` | False | 125 exact duplicates, all abandoned [2]; kept because there is no session ID to show they are errors |
| `RARE_MIN` | 100 | Category levels with fewer training sessions are grouped into "Other" [13] |

## Steps

1. **Load data and define the target.**
2. **Stratified train/test split** 
3. **Category groupings** 
4. **Build features.**
5. **Dummy encoding.** 
6. **Interaction terms.** 
7. **Feature sets.** 
8. **VIF check and interaction tests**
9. **Feature dictionary.**

## Features

| Feature | From | Transformation | Why |
|:--|:--|:--|:--|
| `log_ProductRelated` | ProductRelated | log(1 + count) | Skewed [11]; more browsing, less abandonment [5] |
| `log_ProductRelated_avg_dur` | ProductRelated, _Duration | log(1 + seconds per page) | Count and duration collinear, r = 0.86 [12] |
| `zero_dur_with_pages` | ProductRelated, _Duration | 1 if pages > 0 but duration = 0 | Time not measured (GA can't time the last page); 99% abandon |
| `any_Administrative` | Administrative | 1 if > 0 | 0 vs 1+ pages is the main difference |
| `log_Administrative_avg_dur` | Administrative, _Duration | log(1 + seconds per page) | Count and duration collinear, r = 0.60 [12] |
| `any_Informational` | Informational | 1 if > 0 | 79% zero [11] |
| `ExitRates_pp` | ExitRates | × 100 (percentage points) | Monotone effect [4]; odds ratio per 1 pp |
| `zero_BounceRates` | BounceRates | 1 if = 0 | Not linear near 0 [4]; r = 0.91 with ExitRates [12] |
| `pos_PageValues` | PageValues | 1 if > 0 | 96% vs 44% abandon [3] |
| `log_PageValues` | PageValues | log(1 + value) | Slope among non-zero values [3] |
| `near_SpecialDay` | SpecialDay | 1 if > 0 | Every non-zero level above 91% abandon [9] |
| `Weekend` | Weekend | 1 if weekend | [8] |
| `New_Visitor` | VisitorType | 1 if New_Visitor ("Other" grouped with returning) | 75% vs 86% [6] |
| `Month_*` | Month | Dummies | [2, 7] |
| `OperatingSystems_*`, `Browser_*`, `Region_*`, `TrafficType_*` | Category codes | Dummies, rare levels → Other | [10, 13] |

Not used directly: BounceRates (replaced by its zero indicator), Informational_Duration, the Administrative count, raw durations (replaced by time per page) and the SpecialDay level.

### Checks

**Skew** (training set). Log transforms removed most of the skew in counts and durations. What remains in `log_PageValues` and `log_ProductRelated_avg_dur` comes from zeros, which have their own indicators; the non-zero values are close to symmetric.

| Feature | Skew before | Skew after | Skew after (non-zero only) |
|:--|--:|--:|--:|
| log_ProductRelated | 4.45 | −0.06 | −0.03 |
| log_ProductRelated_avg_dur | 11.06 | −1.43 | 0.07 |
| log_Administrative_avg_dur | 9.85 | 0.29 | 0.42 |
| log_PageValues | 6.62 | 1.82 | −0.13 |
| ExitRates_pp | 2.15 | 2.15 | 2.14 |

ExitRates is only rescaled: it is bounded (0–20 pp) and already close to linear on the log-odds scale.

**Collinearity.** All VIFs are below 10. The PageValues pair (~7–8) and the Administrative pair (~6.5) are higher only because the second column is always 0 when the first is 0, which is built into the "indicator + log" coding.

## Feature sets for the model

`feature_sets.json` has four lists:

- `with_pagevalues`: all main features
- `without_pagevalues`: the same minus `pos_PageValues` and `log_PageValues`
- `interactions_with_pagevalues`, `interactions_without_pagevalues`: interaction columns that can be added to each

Report both models. PageValues is the strongest predictor, but Google Analytics computes it from pages viewed before a purchase, so it partly measures the outcome [3].

## Interaction terms

Each candidate was added on its own to the base logistic regression (training set) and tested with a likelihood-ratio test. The code is in step 8 of the notebook ("Interaction tests"):

| Interaction | With PageValues | Without PageValues | Recommendation |
|:--|:--|:--|:--|
| `New_Visitor_x_pos_PageValues` | OR 0.43, p = 0.0002 | (n/a) | **Keep** |
| `Weekend_x_New_Visitor` | OR 1.75, p = 0.013 | OR 1.49, p = 0.020 | Optional, weak evidence |
| `pos_PageValues_x_ExitRates_pp` | p = 0.064, and p = 0.35 with the others | (n/a) | Drop |
| `New_Visitor_x_log_ProductRelated` | p = 0.053 | p = 0.52 | Drop |

`New_Visitor_x_pos_PageValues`: reaching a valuable page lowers the odds of abandoning for everyone, and even more for new visitors. With four tests, `Weekend_x_New_Visitor` is borderline after a Bonferroni correction (0.05 / 4 = 0.0125). Adding the interactions raises test AUC only slightly (0.916 → 0.918), so their value is mainly for interpretation.

## Notes and limitations

- **The target is "no purchase", not strictly cart abandonment.** The data doesn't record cart abandonment.
- **SpecialDay and Month overlap.** SpecialDay is non-zero only in Feb and May (Valentine's Day, Mother's Day), so `near_SpecialDay` partly reflects those months.
- **Light leakage from the EDA.** Some design choices (e.g. the PageValues coding) were informed by an EDA run on the full dataset, including the test set.
- **Anonymised codes.** OperatingSystems, Browser, Region and TrafficType are codes, so their effects can't be tied to named sources.
