# Prediction: estimated probability that a session ends without a purchase.
# Abandon = 1 - Revenue (session non-conversion; the data has no add-to-cart flag).
#
# Fits the logistic regression on data/processed/train.csv, scores data/processed/test.csv,
# and answers the product question with product-browsing features (the data has no product
# category field). Prints to the terminal and writes tables and charts to 05_prediction/output/.
# Each section is a # %% cell, so you can step through it in VS Code's interactive window.

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 25)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
OUT = Path(__file__).resolve().parent / 'output'
OUT.mkdir(exist_ok=True)

# %% 1. Load the processed data and the feature lists
print('\n1. Load the processed data')
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')
feature_sets = json.loads((DATA / 'feature_sets.json').read_text())
print(f'Train: {len(train):,} sessions ({train["Abandon"].mean():.1%} abandon)   '
      f'Test: {len(test):,} sessions ({test["Abandon"].mean():.1%} abandon)')

# Model specifications. PageValues partly measures the outcome (EDA finding 3), so we report
# both models. The interaction is the one the feature-engineering stage recommends keeping.
# If the modelling stage settles on different columns, change these two lists only.
MODELS = {
    'with_pagevalues': feature_sets['with_pagevalues'] + ['New_Visitor_x_pos_PageValues'],
    'without_pagevalues': feature_sets['without_pagevalues'],
}
for name, cols in MODELS.items():
    print(f'{name}: {len(cols)} features + Intercept')


# %% 2. Fit the logistic regressions by Newton-Raphson
print('\n2. Fit the logistic regressions (Newton-Raphson with step-halving)')


def fit_logistic(X, y, max_iter=100, tol=1e-10):
    """Maximum likelihood logistic regression. X must not include the intercept column.
    Returns the estimates (intercept first), their standard errors and the log-likelihood."""
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(y.mean() / (1.0 - y.mean()))          # start from the intercept-only model

    def loglik(b):
        eta = X @ b
        return np.sum(y * eta - np.logaddexp(0.0, eta))

    llk = loglik(beta)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        gradient = X.T @ (y - p)
        hessian = X.T @ (X * (p * (1.0 - p))[:, None])    # negative of the Hessian
        delta = np.linalg.solve(hessian, gradient)
        step = 1.0
        for _ in range(10):                                # step-halving keeps the likelihood rising
            beta_new = beta + step * delta
            llk_new = loglik(beta_new)
            if llk_new >= llk - 1e-9:
                break
            step /= 2.0
        beta, llk = beta_new, llk_new
        if np.max(np.abs(step * delta)) < tol:
            break
    else:
        warnings.warn(f'Newton-Raphson did not converge in {max_iter} iterations')
    se = np.sqrt(np.diag(np.linalg.inv(hessian)))
    return beta, se, llk


def predict_prob(beta, X):
    return 1.0 / (1.0 + np.exp(-(beta[0] + X @ beta[1:])))


def auc(y, p):
    """Area under the ROC curve from the rank-sum formula."""
    ranks = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


y_train = train['Abandon'].to_numpy(dtype=float)
y_test = test['Abandon'].to_numpy()
fits = {}
for name, cols in MODELS.items():
    beta, se, llk = fit_logistic(train[cols].to_numpy(dtype=float), y_train)
    fits[name] = pd.DataFrame({'estimate': beta, 'std_error': se}, index=['Intercept'] + cols)
    test[f'p_{name}'] = predict_prob(beta, test[cols].to_numpy(dtype=float))
    print(f'{name}: log-likelihood {llk:,.1f}, test AUC {auc(y_test, test[f"p_{name}"].to_numpy()):.3f}')


# %% 3. Classify the test sessions
# As in the course, the threshold is the empirical event probability: the training abandonment rate.
print('\n3. Classify the test sessions')
THRESHOLD = train['Abandon'].mean()
print(f'Threshold = training abandonment rate = {THRESHOLD:.4f}')

flag_rows = []
for name in MODELS:
    flag = test[f'p_{name}'] >= THRESHOLD
    test[f'flag_{name}'] = flag.astype(int)
    flag_rows.append({'model': name,
                      'sessions_flagged': int(flag.sum()),
                      'share_flagged': round(flag.mean(), 4),
                      'abandon_rate_if_flagged': round(test.loc[flag, 'Abandon'].mean(), 4),
                      'abandon_rate_if_not_flagged': round(test.loc[~flag, 'Abandon'].mean(), 4)})
flag_table = pd.DataFrame(flag_rows)
print(flag_table.to_string(index=False))


# %% 4. Product question: predicted vs actual abandonment by product pages viewed
# The data has no product category, so product-browsing depth stands in for "which products".
print('\n4. Abandonment by product pages viewed (test set)')
test['product_pages'] = np.rint(np.expm1(test['log_ProductRelated'])).astype(int)
BANDS = [-1, 5, 15, 30, 60, np.inf]
LABELS = ['0-5', '6-15', '16-30', '31-60', '61+']
test['page_band'] = pd.cut(test['product_pages'], BANDS, labels=LABELS)


def band_table(d):
    t = d.groupby('page_band', observed=True).agg(
        sessions=('Abandon', 'size'),
        actual=('Abandon', 'mean'),
        predicted_with_pv=('p_with_pagevalues', 'mean'),
        predicted_without_pv=('p_without_pagevalues', 'mean'))
    return t.round(4)


band_all = band_table(test)
band_valuable = band_table(test[test['pos_PageValues'] == 1])
band_no_value = band_table(test[test['pos_PageValues'] == 0])
print('All test sessions:\n', band_all)
print('\nSessions that reached a page with value (PageValues > 0):\n', band_valuable)
print('\nSessions that never reached a page with value:\n', band_no_value)


# %% 5. Example sessions for the presentation
# A typical training session: medians for the continuous features, the most common value for the
# 0/1 indicators (so it views at least one administrative page, as 53% of sessions do), and reference
# levels for the dummies (May, OS 2, Browser 2, Region 1, TrafficType 2, weekday, returning visitor).
print('\n5. Example sessions')
cols_all = MODELS['with_pagevalues']
base = pd.Series(0.0, index=cols_all)
for c in ['log_ProductRelated_avg_dur', 'ExitRates_pp']:
    base[c] = train[c].median()
for c in ['any_Administrative', 'any_Informational', 'zero_BounceRates', 'zero_dur_with_pages',
          'near_SpecialDay', 'Weekend']:
    base[c] = float(train[c].mode()[0])
if base['any_Administrative'] == 1:
    # time per administrative page: median among sessions that viewed one
    base['log_Administrative_avg_dur'] = train.loc[train['any_Administrative'] == 1, 'log_Administrative_avg_dur'].median()
typical_log_pv = train.loc[train['pos_PageValues'] == 1, 'log_PageValues'].median()


def session(pages, valuable, new_visitor, month=None, exit_pp=None):
    s = base.copy()
    s['log_ProductRelated'] = np.log1p(pages)
    s['pos_PageValues'] = int(valuable)
    s['log_PageValues'] = typical_log_pv if valuable else 0.0
    s['New_Visitor'] = int(new_visitor)
    s['New_Visitor_x_pos_PageValues'] = int(valuable) * int(new_visitor)
    if month:
        s[f'Month_{month}'] = 1
    if exit_pp is not None:
        s['ExitRates_pp'] = exit_pp
    return s


EXAMPLES = [
    ('New visitor, Nov, 10 product pages, reached a page with value', session(10, True, True, 'Nov')),
    ('Returning visitor, Nov, 10 product pages, reached a page with value', session(10, True, False, 'Nov')),
    ('Returning visitor, May, 10 product pages, reached a page with value', session(10, True, False)),
    ('Returning visitor, May, 10 product pages, no page with value', session(10, False, False)),
    ('Returning visitor, May, 3 product pages, no page with value, exit rate 10 pp', session(3, False, False, exit_pp=10.0)),
]
example_rows = []
for label, s in EXAMPLES:
    row = {'session': label}
    for name, cols in MODELS.items():
        beta = fits[name]['estimate'].to_numpy()
        row[f'p_{name}'] = round(float(predict_prob(beta, s[cols].to_numpy(dtype=float)[None, :])[0]), 4)
    example_rows.append(row)
examples = pd.DataFrame(example_rows)
print(examples.to_string(index=False))


# %% 6. Charts
print('\n6. Charts')
x = np.arange(len(LABELS))

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
ax.plot(x, band_all['actual'] * 100, marker='o', color='black', label='Actual')
ax.plot(x, band_all['predicted_with_pv'] * 100, marker='s', linestyle='--', color='#E4572E', label='Predicted, with PageValues')
ax.plot(x, band_all['predicted_without_pv'] * 100, marker='^', linestyle=':', color='#1F2A44', label='Predicted, without PageValues')
ax.set_xticks(x, LABELS)
ax.set_xlabel('Product pages viewed in the session')
ax.set_ylabel('Abandonment rate (%)')
ax.set_ylim(60, 100)
ax.grid(axis='y', linestyle=':')
ax.legend()
ax.set_title('Test set: abandonment falls as shoppers view more product pages')
fig.tight_layout()
fig.savefig(OUT / 'abandon_by_product_pages.png')

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
w = 0.38
ax.bar(x - w / 2, band_valuable['actual'] * 100, width=w, color='#8FA3BF', label='Actual')
ax.bar(x + w / 2, band_valuable['predicted_with_pv'] * 100, width=w, color='#E4572E', label='Predicted, with PageValues')
for i, n in enumerate(band_valuable['sessions']):
    ax.text(i, 2, f'n={n}', ha='center', fontsize=8, color='white')
ax.set_xticks(x, LABELS)
ax.set_xlabel('Product pages viewed in the session')
ax.set_ylabel('Abandonment rate (%)')
ax.grid(axis='y', linestyle=':')
ax.legend()
ax.set_title('Test sessions that reached a page with value: more browsing, more abandonment')
fig.tight_layout()
fig.savefig(OUT / 'abandon_by_product_pages_valuable.png')

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
bins = np.arange(0, 1.01, 0.02)
ax.hist(test['p_with_pagevalues'], bins=bins, alpha=0.7, color='#E4572E', label='With PageValues')
ax.hist(test['p_without_pagevalues'], bins=bins, alpha=0.6, color='#1F2A44', label='Without PageValues')
ax.axvline(THRESHOLD, color='black', linestyle='--', label=f'Threshold {THRESHOLD:.3f}')
ax.set_xlabel('Predicted probability of abandoning')
ax.set_ylabel('Number of test sessions')
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'predicted_probability_histogram.png')
plt.close('all')
print('Saved 3 charts to', OUT)


# %% 7. Save tables
test_out = test[['Abandon', 'product_pages', 'page_band', 'pos_PageValues',
                 'p_with_pagevalues', 'flag_with_pagevalues',
                 'p_without_pagevalues', 'flag_without_pagevalues']]
test_out.to_csv(OUT / 'test_predictions.csv', index_label='test_row')
flag_table.to_csv(OUT / 'flag_summary.csv', index=False)
band_all.to_csv(OUT / 'abandon_by_product_pages.csv')
band_valuable.to_csv(OUT / 'abandon_by_product_pages_valuable.csv')
examples.to_csv(OUT / 'example_sessions.csv', index=False)
for name, table in fits.items():
    table.assign(odds_ratio=np.exp(table['estimate'])).round(4).to_csv(OUT / f'coefficients_{name}.csv')
print('Saved tables to', OUT)
