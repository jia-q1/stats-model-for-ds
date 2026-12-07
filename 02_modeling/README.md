# 02 Modeling

We estimate the probability that an online shopping session ends without a purchase. The outcome is `Abandon = 1 - Revenue`. The source data records completed purchases and has no add-to-cart indicator. See the [UCI dataset](https://doi.org/10.24432/C5F88Q) and the [team's data notes](../data/README.md).

## Run the models

From the repository root, run the following. The first line installs the dependencies for this step.

```bash
python -m pip install numpy pandas statsmodels
python 02_modeling/fit_models.py
```

The script reads `train.csv`, `test.csv`, and `feature_sets.json` from `data/processed/`. To rebuild those inputs, place the UCI CSV in `data/` and run all cells in [the feature engineering notebook](feature_engineering.ipynb). The notebook uses an 80/20 split stratified by outcome with seed 42.

Both models use unweighted maximum likelihood with Newton–Raphson. The script fits them on 9,864 training sessions and evaluates them on the same 2,466 test sessions as the [evaluation](../04-evaluation/) and [prediction](../05_prediction/) sections. It writes `model_summary.csv` and a coefficient table for each model to `02_modeling/output/`. Each coefficient table includes standard errors, odds ratios, 95% Wald confidence intervals, and p-values. `--processed-dir` and `--output-dir` support alternate input and output locations.

## Model comparison

| Feature set | Parameters including intercept | Test ROC-AUC | Test Brier score |
|---|---:|---:|---:|
| Without PageValues | 49 | 0.750 | 0.1175 |
| With PageValues and its indicator interaction with new visitor status | 52 | 0.917 | 0.0732 |

Use the first model to interpret browsing signals. The second is a retrospective comparison because `PageValues` incorporates transaction information and this dataset cannot establish whether the feature was available at an intervention point. Both models use session summaries. Performance for a score computed earlier in a session still needs its own validation. Some feature choices drew on the full-dataset exploratory analysis, as documented in [evaluation](../04-evaluation/README.md#limitations).

## Sensitivity to matching predictors

```bash
python 02_modeling/fit_models.py --check-overlap
```

On the original split, 46 test rows share an exact predictor vector with at least one training row. For the sensitivity check, we removed all 79 matching training rows, based on the predictors common to the two models. The match ignores the outcome. We then refit both models on the remaining 9,785 training rows and scored the original 2,466 test rows. The original results remain in `model_summary.csv`. The refit results go to `overlap_sensitivity.csv`.

| Model | Original ROC-AUC | ROC-AUC after matching training rows were removed |
|---|---:|---:|
| Without PageValues | 0.7497 | 0.7498 |
| With PageValues and interaction | 0.9168 | 0.9169 |

Removing the overlapping training rows had little effect on either model's rankings. For the model without PageValues, the adjusted odds ratios changed from 1.282 to 1.281 for a 1 percentage point increase in exit rate, and stayed at 0.854 for 20 versus 10 product pages, to three decimal places.

## Interpreting the model without PageValues

| Comparison, with the other model terms held fixed | Adjusted odds ratio | 95% CI |
|---|---:|---:|
| Average exit rate of viewed pages is 1 percentage point higher | 1.282 | 1.222–1.344 |
| Session includes 20 product pages versus 10 | 0.854 | 0.808–0.903 |

The odds ratio for an increase of `delta` in an input is `exp(beta * delta)`. For product browsing, the model input is `log(1 + pages)`, so changing from 10 to 20 pages gives `delta = log(21 / 11)`. An odds ratio of 0.854 corresponds to about 15% lower odds of ending the session without a purchase. The results describe adjusted associations.

The two editable slides in [Modeling_Section.pptx](Modeling_Section.pptx) cover model specification and coefficient interpretation. Place them before the evaluation slides. Speaker notes include the interpretation and a transition to evaluation.
