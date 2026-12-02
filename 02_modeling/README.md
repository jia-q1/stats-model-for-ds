# 02 Modelling

**Status:** not started. Put the modelling code here.

## Goal

Estimate **P(Abandon = 1 | session features)** with a **logistic regression**. The Analysis Challenge
allows only regression models, with no time series and no neural networks. Logistic regression fits
because the target is binary; Poisson regression is for counts and doesn't apply here.

Quantities to report:
- **Predicted abandonment probability** for a session, including example sessions for the presentation
- **Odds ratios with confidence intervals** for each feature. For example: "a new visitor has X times
  the odds of abandoning compared with a returning visitor"
- **Model performance** on a held-out test set: AUC, precision/recall, and a calibration check
  (do predicted probabilities match observed rates?)

## Handoff from EDA

Details and numbers are in [`../01_eda/findings.md`](../01_eda/findings.md); the finding numbers are in brackets.

- **Imbalanced target (84.5% abandon) [1].** Accuracy is misleading, so use AUC and precision/recall,
  and consider class weights. Use a stratified train/test split.
- **PageValues is the strongest predictor (r = −0.49), but it partly reflects the outcome [3].**
  Fit models with and without it and compare.
- **Collinear pairs [12]:** BounceRates ~ ExitRates (r = 0.91) and ProductRelated ~ ProductRelated_Duration
  (r = 0.86). Keep one from each pair, or use regularisation. Check VIFs.
- **Skewed features [11]:** apply log(1 + x) to the counts and durations. It does little for
  BounceRates, ExitRates and SpecialDay; consider binning those or using a zero indicator.
  BounceRates' effect is U-shaped [4], so a single linear term won't capture it.
- **Categoricals [9, 13]:** dummy-encode Month, VisitorType, OperatingSystems, Browser, Region and
  TrafficType, and group rare levels (for example, TrafficType levels with fewer than 100 sessions).
- **Duplicates [2]:** 125 exact duplicate rows, all abandoned. Decide whether to keep or drop them, and say which.


## Handoff from feature engineering

Most of the EDA handoff above is already done. See `README_feature_engineering.md` for details.

**Use these files**, all in `../data/processed/` (created by `feature_engineering.ipynb`):

- `train.csv`, `test.csv`: stratified 80/20 split (seed 42), features + `Abandon`. Already transformed: don't log-transform or dummy-encode again.
- `feature_sets.json`: column lists for the models **with and without PageValues**, plus interaction terms.
- `feature_dictionary.md`: what each feature means, for interpreting odds ratios.

**Already handled:**

- Collinearity: BounceRates replaced by a zero indicator; counts and durations replaced by log count + log time per page. All VIFs < 10.
- Skew: log(1 + x) and zero indicators. BounceRates' non-linearity is handled by its zero indicator.
- Categoricals: dummy-encoded with rare levels grouped. Reference levels: Month = May, OperatingSystems = 2, Browser = 2, Region = 1, TrafficType = 2.
- Duplicates: kept (`DROP_DUPLICATES = False`).

**Still to do in modelling:**

- Class weights and evaluation metrics (AUC, precision/recall, calibration).
- Interactions: a preliminary likelihood-ratio test supports `New_Visitor_x_pos_PageValues` (p = 0.0002); `Weekend_x_New_Visitor` is borderline. Confirm in the final model.

## Suggested packages

`statsmodels` (logit summaries with p-values and confidence intervals) and `scikit-learn`
(train/test split, AUC, regularised logistic regression). Add them to `../requirements.txt`.
