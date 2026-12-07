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


def load_split(path, features):
    """Reject incomplete predictors before a model can fit or score the split."""
    frame = pd.read_csv(path)
    missing = [column for column in [TARGET, *features] if column not in frame]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}.")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError(f"{path} must contain both 0 and 1 in {TARGET}, with no other values.")

    predictors = frame[features].apply(pd.to_numeric, errors="coerce")
    invalid = predictors.columns[~np.isfinite(predictors).all(axis=0)]
    if len(invalid):
        raise ValueError(f"{path} has missing or non-finite predictors: {', '.join(invalid)}.")
    return predictors.assign(**{TARGET: frame[TARGET]})


def fit_model(name, features, train, test):
    """Fit by maximum likelihood and score the existing holdout split."""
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
    if not np.isfinite(coefficients).all(axis=None):
        raise RuntimeError(f"The {name} model produced non-finite coefficient estimates or intervals.")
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
    parser.add_argument(
        "--check-overlap",
        action="store_true",
        help="also refit after removing training rows that match a test predictor vector",
    )
    args = parser.parse_args()

    input_files = [args.processed_dir / name for name in ("train.csv", "test.csv", "feature_sets.json")]
    missing = [str(path) for path in input_files if not path.is_file()]
    if missing:
        parser.error("Run feature_engineering.ipynb or set --processed-dir. Missing: " + ", ".join(missing))

    train_path, test_path, feature_path = input_files
    feature_sets = json.loads(feature_path.read_text(encoding="utf-8"))
    model_features = {
        "without_pagevalues": feature_sets["without_pagevalues"],
        "with_pagevalues": feature_sets["with_pagevalues"] + [PAGEVALUE_INTERACTION],
    }
    features = list(dict.fromkeys(
        model_features["without_pagevalues"] + model_features["with_pagevalues"]
    ))
    if TARGET in features:
        parser.error(f"{TARGET} cannot be a model predictor.")
    try:
        train = load_split(train_path, features)
        test = load_split(test_path, features)
    except ValueError as error:
        parser.error(str(error))

    fits = {
        name: fit_model(name, features, train, test)
        for name, features in model_features.items()
    }
    summary = pd.DataFrame([metrics for metrics, _ in fits.values()])

    if args.check_overlap:
        common_features = model_features["without_pagevalues"]
        train_vectors = pd.MultiIndex.from_frame(train[common_features])
        test_vectors = pd.MultiIndex.from_frame(test[common_features])
        overlap = train_vectors.isin(test_vectors)
        reduced_train = train.loc[~overlap]
        if reduced_train[TARGET].nunique() != 2:
            parser.error("Removing matching training rows leaves fewer than two outcome classes.")
        overlap_summary = pd.DataFrame([
            fit_model(name, columns, reduced_train, test)[0]
            for name, columns in model_features.items()
        ])
        overlap_summary.insert(1, "matching_train_rows_removed", int(overlap.sum()))
        overlap_summary.insert(
            2, "test_rows_with_original_train_match", int(test_vectors.isin(train_vectors).sum())
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    for name, (_, coefficients) in fits.items():
        coefficients.to_csv(args.output_dir / f"coefficients_{name}.csv")
    if args.check_overlap:
        overlap_summary.to_csv(args.output_dir / "overlap_sensitivity.csv", index=False)

    print(summary.round(4).to_string(index=False))
    if args.check_overlap:
        print("\nSensitivity with matching training rows excluded")
        print(overlap_summary.round(4).to_string(index=False))
    print(f"\nWrote aggregate results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
