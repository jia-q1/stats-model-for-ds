"""Fit the team's two logistic models for sessions that end without a purchase.

Run after feature_engineering.ipynb. In the team repository, run
``python 02_modeling/fit_models.py``. For a separate checkout, use
``--processed-dir`` to point to the notebook's output directory.

Dependencies: numpy, pandas, statsmodels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


SCRIPT_DIR = Path(__file__).resolve().parent
TARGET = "Abandon"
PAGEVALUE_INTERACTION = "New_Visitor_x_pos_PageValues"


def fit_model(name, features, train, test):
    """Fit by maximum likelihood and score the existing holdout split."""
    if TARGET in features:
        raise ValueError(f"{name} includes the outcome in its feature list.")

    train_design = sm.add_constant(train[features], has_constant="add")
    test_design = sm.add_constant(test[features], has_constant="add")
    result = sm.Logit(train[TARGET], train_design).fit(
        method="newton", maxiter=200, disp=False
    )
    if not result.mle_retvals["converged"]:
        raise RuntimeError(f"The {name} model did not converge.")

    test_probability = result.predict(test_design)
    event = test[TARGET].eq(1)
    n_events = int(event.sum())
    n_non_events = len(test) - n_events

    # Rank-sum ROC AUC, with average ranks for ties as in predict.py.
    event_rank_sum = test_probability.rank(method="average")[event].sum()
    auc = (event_rank_sum - n_events * (n_events + 1) / 2) / (n_events * n_non_events)

    metrics = {
        "model": name,
        "train_sessions": len(train),
        "test_sessions": len(test),
        "parameters_including_intercept": len(result.params),
        "train_log_likelihood": result.llf,
        "train_aic": result.aic,
        "train_bic": result.bic,
        "test_roc_auc": auc,
        "test_brier_score": ((test_probability - test[TARGET]) ** 2).mean(),
        "test_mean_predicted_abandonment": test_probability.mean(),
        "test_observed_abandonment": test[TARGET].mean(),
    }

    confidence_interval = np.exp(result.conf_int(alpha=0.05))
    coefficients = pd.DataFrame(
        {
            "coefficient": result.params,
            "std_error": result.bse,
            "odds_ratio": np.exp(result.params),
            "or_ci_95_lower": confidence_interval.iloc[:, 0],
            "or_ci_95_upper": confidence_interval.iloc[:, 1],
            "p_value": result.pvalues,
        }
    ).rename(index={"const": "Intercept"})
    coefficients.index.name = "term"
    return metrics, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=SCRIPT_DIR.parent / "data" / "processed",
        help="directory containing train.csv, test.csv and feature_sets.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "output",
        help="destination for the model summary and coefficient tables",
    )
    args = parser.parse_args()

    input_files = [args.processed_dir / name for name in ("train.csv", "test.csv", "feature_sets.json")]
    missing = [str(path) for path in input_files if not path.is_file()]
    if missing:
        parser.error("Run feature_engineering.ipynb or set --processed-dir. Missing: " + ", ".join(missing))

    train_path, test_path, feature_path = input_files
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    feature_sets = json.loads(feature_path.read_text(encoding="utf-8"))
    model_features = {
        "without_pagevalues": feature_sets["without_pagevalues"],
        "with_pagevalues": feature_sets["with_pagevalues"] + [PAGEVALUE_INTERACTION],
    }

    for path, split in ((train_path, train), (test_path, test)):
        if TARGET not in split or set(split[TARGET].unique()) != {0, 1}:
            parser.error(f"{path} must contain both 0 and 1 in {TARGET}, with no other values.")

    fits = {
        name: fit_model(name, features, train, test)
        for name, features in model_features.items()
    }
    summary = pd.DataFrame([metrics for metrics, _ in fits.values()])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    for name, (_, coefficients) in fits.items():
        coefficients.to_csv(args.output_dir / f"coefficients_{name}.csv")

    print(summary.round(4).to_string(index=False))
    print(f"\nWrote aggregate results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
