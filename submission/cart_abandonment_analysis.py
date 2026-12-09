import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
pd.set_option('display.width', 170)
pd.set_option('display.max_columns', 30)

SEED = 42         # used for the split, the CV folds and the bootstrap
TEST_SIZE = 0.2
RARE_MIN = 100    # category levels with fewer training sessions than this go into "Other"
N_BOOT = 1000


# ---------------------------------------------------------------------------------------------
# 0. Load the data
# The csv is not part of the submission. Put online_shoppers_intention.csv next to this
# script (or in a data/ folder), or run: python cart_abandonment_analysis.py --data path/to/file
# ---------------------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=None, help='path to online_shoppers_intention.csv')
args, _ = parser.parse_known_args()

try:
    script_dir = Path(__file__).resolve().parent
except NameError:   # running cell by cell in an editor
    script_dir = Path.cwd()

if args.data:
    data_path = args.data
else:
    places_to_look = [script_dir / 'online_shoppers_intention.csv',
                      script_dir / 'data' / 'online_shoppers_intention.csv',
                      script_dir.parent / 'data' / 'online_shoppers_intention.csv']
    data_path = next((p for p in places_to_look if p.exists()), places_to_look[0])

if not data_path.exists():
    sys.exit(f"Couldn't find {data_path}.\nDownload the data from "
             "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset")

raw = pd.read_csv(data_path)
df = raw.copy()
df['Revenue'] = df['Revenue'].astype(str).str.upper() == 'TRUE'
df['Weekend'] = df['Weekend'].astype(str).str.upper() == 'TRUE'
df['Abandon'] = (~df['Revenue']).astype(int)    # our target: 1 = left without buying


# ---------------------------------------------------------------------------------------------
# 1. EDA (full dataset) - slides 6 to 8
# ---------------------------------------------------------------------------------------------
print('1. EXPLORATORY DATA ANALYSIS')

NUMERIC = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
           'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues',
           'SpecialDay']
QLABELS = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']


def abandon_by(groups, data=None):
    # number of sessions and % abandoned in each group
    if data is None:
        data = df
    table = data.groupby(groups, observed=True)['Abandon'].agg(sessions='size', abandon_pct='mean')
    table['abandon_pct'] = (table['abandon_pct'] * 100).round(1)
    return table


def quintiles(col, data=None):
    # rank first so qcut doesn't fail on ties. Ties get split by row order though (and the file
    # is roughly sorted by month), so don't use this on columns with lots of repeated values
    if data is None:
        data = df
    return pd.qcut(data[col].rank(method='first'), 5, labels=QLABELS).rename(col)


def z_test(mask):
    # two-proportion z-test: abandonment rate inside mask vs outside it
    a = df.loc[mask, 'Abandon']
    b = df.loc[~mask, 'Abandon']
    p = df['Abandon'].mean()
    z = (a.mean() - b.mean()) / math.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
    p_value = math.erfc(abs(z) / math.sqrt(2))
    if p_value < 0.0001:
        return '< 0.0001'
    return round(p_value, 4)


print('\n1.1 Data quality')
print(f'{raw.shape[0]:,} sessions x {raw.shape[1]} columns, missing values: {raw.isna().sum().sum()}')
dups = df.duplicated()
print(f'Exact duplicate rows: {dups.sum()} ({dups.mean():.1%}), of which abandoned: '
      f'{df.loc[dups, "Abandon"].sum()}')
print('We keep the duplicates - there is no session ID, so we cannot tell if they are errors.')

print('\n1.2 Outcome balance')
print(df['Abandon'].value_counts().rename({1: 'Abandoned', 0: 'Purchased'}).to_string())
print(f'Abandonment rate: {df["Abandon"].mean():.1%}. Predicting "abandon" for everyone is already '
      'this accurate, so we compare models with AUC instead of accuracy.')

print('\n1.3 Numeric features')
summary = pd.DataFrame({
    'mean': df[NUMERIC].mean(),
    'median': df[NUMERIC].median(),
    'max': df[NUMERIC].max(),
    'skew': df[NUMERIC].skew(),
    'share_zero': (df[NUMERIC] == 0).mean(),
    'mean_if_purchased': df.loc[df['Abandon'] == 0, NUMERIC].mean(),
    'mean_if_abandoned': df.loc[df['Abandon'] == 1, NUMERIC].mean(),
})
print(summary.round(3).to_string())

print('\n1.4 PageValues')
zero_pv = df['PageValues'] == 0
print(f'PageValues is 0 for {zero_pv.mean():.1%} of sessions. Abandonment is '
      f'{df.loc[zero_pv, "Abandon"].mean():.1%} when it is 0 and {df.loc[~zero_pv, "Abandon"].mean():.1%} '
      f'when it is > 0 (p {z_test(zero_pv)})')
nonzero_pv = df[~zero_pv]
pv_quartile = pd.qcut(nonzero_pv['PageValues'], 4, labels=QLABELS[:4]).rename('PageValues quartile (non-zero)')
print(abandon_by(pv_quartile, nonzero_pv).to_string())
print('Note: Google Analytics builds PageValues from the pages viewed before a purchase, '
      'so it partly measures the outcome itself.')

print('\n1.5 Exit and bounce rates')
print(abandon_by(quintiles('ExitRates')).to_string())
# 45% of BounceRates are exactly 0, so look at zero vs non-zero first, then split the non-zero ones
zero_br = df['BounceRates'] == 0
print(f'\nBounceRates is 0 for {zero_br.mean():.1%} of sessions: {df.loc[zero_br, "Abandon"].mean():.1%} '
      f'abandon vs {df.loc[~zero_br, "Abandon"].mean():.1%} when > 0 (p {z_test(zero_br)})')
br_quintile = quintiles('BounceRates', df[~zero_br]).rename('BounceRates quintile (non-zero)')
print(abandon_by(br_quintile, df[~zero_br]).to_string())

print('\n1.6 Product browsing')
print(abandon_by(quintiles('ProductRelated')).to_string())
print()
print(abandon_by(quintiles('ProductRelated_Duration')).to_string())

print('\n1.7 Visitor type, month, weekend, special day, traffic source')
print(abandon_by('VisitorType').to_string())
print('New vs other visitors: p', z_test(df['VisitorType'] == 'New_Visitor'))

months = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
print()
print(abandon_by('Month').reindex(months).to_string())
print('(no Jan or Apr sessions in the data)')

print()
print(abandon_by('Weekend').to_string())
print('Weekend vs weekday: p', z_test(df['Weekend']))

print()
print(abandon_by('SpecialDay').to_string())
special_months = sorted(df.loc[df['SpecialDay'] > 0, 'Month'].unique())
print('SpecialDay > 0 vs 0: p', z_test(df['SpecialDay'] > 0), '- only happens in', special_months)

traffic = abandon_by('TrafficType')
print('\nTraffic types with at least 100 sessions:')
print(traffic[traffic['sessions'] >= 100].sort_values('abandon_pct').to_string())

print('\n1.8 Correlations')
corr = df[NUMERIC + ['Abandon']].corr()
print('Correlation with Abandon:')
print(corr['Abandon'].drop('Abandon').sort_values(key=abs, ascending=False).round(3).to_string())
pairs = corr.drop(index='Abandon', columns='Abandon')
pairs = pairs.where(np.triu(np.ones(pairs.shape, dtype=bool), k=1)).stack()   # each pair once
print('\nFeature pairs with |r| > 0.6:')
print(pairs[pairs.abs() > 0.6].sort_values(key=abs, ascending=False).round(3).to_string())

print('\n1.9 Skew before and after log(1 + x)')
skew_table = pd.DataFrame({'raw': df[NUMERIC].skew(), 'log1p': np.log1p(df[NUMERIC]).skew()})
print(skew_table.round(2).to_string())
CAT_CODES = ['OperatingSystems', 'Browser', 'Region', 'TrafficType']
print('\nThese are category codes, not quantities. Number of levels:',
      {c: df[c].nunique() for c in CAT_CODES})


# ---------------------------------------------------------------------------------------------
# 2. Feature engineering - slides 10 and 11
# ---------------------------------------------------------------------------------------------
print('\n\n2. FEATURE ENGINEERING')

# Stratified 80/20 split. From here on, anything learned from the data uses the training set only.
print('\n2.1 Train/test split')
rng_split = np.random.default_rng(SEED)
test_idx = []
for _, grp in df.groupby('Abandon'):
    n_test = round(len(grp) * TEST_SIZE)
    test_idx.extend(rng_split.choice(grp.index.to_numpy(), size=n_test, replace=False))
is_test = df.index.isin(test_idx)
train_raw = df[~is_test].copy()
test_raw = df[is_test].copy()
print(f'Train: {len(train_raw):,} sessions ({train_raw["Abandon"].mean():.1%} abandon), '
      f'test: {len(test_raw):,} sessions ({test_raw["Abandon"].mean():.1%} abandon)')

# which levels of each category code are common enough to get their own dummy
keep_levels = {}
for c in CAT_CODES:
    counts = train_raw[c].value_counts()
    keep_levels[c] = sorted(counts[counts >= RARE_MIN].index)

# Feb and June are small, so merge them with their neighbours
MONTH_MAP = {'Feb': 'Feb_Mar', 'Mar': 'Feb_Mar', 'June': 'Jun_Jul', 'Jul': 'Jun_Jul'}


def avg_per_page(d, page):
    # time per page; 0 when no pages of that type were viewed
    count = d[page]
    duration = d[f'{page}_Duration']
    return (duration / count.where(count > 0)).fillna(0.0)


def build_features(d):
    f = pd.DataFrame(index=d.index)
    f['log_ProductRelated'] = np.log1p(d['ProductRelated'])                          # very skewed
    f['log_ProductRelated_avg_dur'] = np.log1p(avg_per_page(d, 'ProductRelated'))    # count/duration r = 0.86
    f['any_Administrative'] = (d['Administrative'] > 0).astype(int)
    f['log_Administrative_avg_dur'] = np.log1p(avg_per_page(d, 'Administrative'))    # count/duration r = 0.60
    f['any_Informational'] = (d['Informational'] > 0).astype(int)                    # 79% zeros
    f['ExitRates_pp'] = d['ExitRates'] * 100                                         # per percentage point
    f['zero_BounceRates'] = (d['BounceRates'] == 0).astype(int)                      # r = 0.91 with ExitRates
    f['pos_PageValues'] = (d['PageValues'] > 0).astype(int)                          # 78% zeros
    f['log_PageValues'] = np.log1p(d['PageValues'])
    f['zero_dur_with_pages'] = ((d['ProductRelated'] > 0)
                                & (d['ProductRelated_Duration'] == 0)).astype(int)
    f['near_SpecialDay'] = (d['SpecialDay'] > 0).astype(int)                         # all levels > 91% abandon
    f['Weekend'] = d['Weekend'].astype(int)
    f['New_Visitor'] = (d['VisitorType'] == 'New_Visitor').astype(int)

    cats = pd.DataFrame(index=d.index)
    cats['Month'] = d['Month'].replace(MONTH_MAP)
    for c in CAT_CODES:
        cats[c] = d[c].where(d[c].isin(keep_levels[c]), 'Other').astype(str)
    return f, cats


f_train, c_train = build_features(train_raw)
f_test, c_test = build_features(test_raw)

print('\n2.2 Skew after the transformations (training set)')
before = {'log_ProductRelated': train_raw['ProductRelated'],
          'log_ProductRelated_avg_dur': avg_per_page(train_raw, 'ProductRelated'),
          'log_Administrative_avg_dur': avg_per_page(train_raw, 'Administrative'),
          'log_PageValues': train_raw['PageValues']}
skew_after = pd.DataFrame({
    'before': {k: v.skew() for k, v in before.items()},
    'after': {k: f_train[k].skew() for k in before},
    'after, non-zero only': {k: f_train.loc[f_train[k] > 0, k].skew() for k in before},
})
print(skew_after.round(2).to_string())

print('\n2.3 Dummy variables (reference level = most common level in training)')
dummy_cols = []
reference = {}
for col in c_train.columns:
    reference[col] = c_train[col].value_counts().idxmax()
    for level in sorted(c_train[col].unique()):
        if level == reference[col]:
            continue
        name = f'{col}_{level}'
        f_train[name] = (c_train[col] == level).astype(int)
        f_test[name] = (c_test[col] == level).astype(int)
        dummy_cols.append(name)
print('Reference levels:', reference)

# interactions we tested: name -> (column a, column b, only makes sense with PageValues in the model)
INTERACTIONS = {
    'New_Visitor_x_pos_PageValues': ('pos_PageValues', 'New_Visitor', True),
    'New_Visitor_x_log_ProductRelated': ('log_ProductRelated', 'New_Visitor', False),
    'Weekend_x_New_Visitor': ('Weekend', 'New_Visitor', False),
    'pos_PageValues_x_ExitRates_pp': ('ExitRates_pp', 'pos_PageValues', True),
}
for name, (a, b, _) in INTERACTIONS.items():
    f_train[name] = f_train[a] * f_train[b]
    f_test[name] = f_test[a] * f_test[b]

f_train['Abandon'] = train_raw['Abandon']
f_test['Abandon'] = test_raw['Abandon']

PV_COLS = ['pos_PageValues', 'log_PageValues']
MAIN = [c for c in f_train.columns if c not in INTERACTIONS and c != 'Abandon']
FEATURES = {'with_pagevalues': MAIN,
            'without_pagevalues': [c for c in MAIN if c not in PV_COLS]}
print(f'Main features: {len(FEATURES["with_pagevalues"])} with PageValues, '
      f'{len(FEATURES["without_pagevalues"])} without')

print('\n2.4 VIF (non-dummy features, under 10 is fine)')
vif_cols = [c for c in MAIN if c not in dummy_cols]
X_vif = f_train[vif_cols].to_numpy(dtype=float)
vif = {}
for j, name in enumerate(vif_cols):
    # regress feature j on all the others and use 1 / (1 - R^2)
    others = np.column_stack([np.ones(len(X_vif)), np.delete(X_vif, j, axis=1)])
    beta, *_ = np.linalg.lstsq(others, X_vif[:, j], rcond=None)
    r2 = 1 - (X_vif[:, j] - others @ beta).var() / X_vif[:, j].var()
    vif[name] = 1 / (1 - r2)
print(pd.Series(vif).sort_values(ascending=False).round(2).to_string())


def logit_fit(X, y):
    # plain (unpenalised) logistic regression, maximum likelihood via Newton-Raphson
    X = sm.add_constant(X, has_constant='add')
    res = sm.Logit(y, X).fit(method='newton', maxiter=200, disp=0)
    if not res.mle_retvals['converged']:
        raise RuntimeError('logistic regression did not converge')
    return res


def predict(model, X):
    return np.asarray(model.predict(sm.add_constant(X, has_constant='add')))


ytr = f_train['Abandon'].to_numpy()
yte = f_test['Abandon'].to_numpy()

print('\n2.5 Interaction terms - likelihood-ratio tests on the training set')
print('(4 tests, so Bonferroni threshold = 0.05 / 4 = 0.0125)')
rows = []
for base, has_pv in [('with_pagevalues', True), ('without_pagevalues', False)]:
    cols = FEATURES[base]
    to_test = [name for name, (_, _, needs_pv) in INTERACTIONS.items() if has_pv or not needs_pv]
    ll_base = logit_fit(f_train[cols], ytr).llf
    for inter in to_test:
        lr = 2 * (logit_fit(f_train[cols + [inter]], ytr).llf - ll_base)
        rows.append({'base model': base, 'interaction': inter, 'p': stats.chi2.sf(lr, 1)})
    if has_pv:
        # also test pos_PageValues x ExitRates with the other interactions already in
        without_it = [c for c in to_test if c != 'pos_PageValues_x_ExitRates_pp']
        ll_full = logit_fit(f_train[cols + to_test], ytr).llf
        ll_reduced = logit_fit(f_train[cols + without_it], ytr).llf
        rows.append({'base model': base,
                     'interaction': 'pos_PageValues_x_ExitRates_pp (with the others)',
                     'p': stats.chi2.sf(2 * (ll_full - ll_reduced), 1)})
print(pd.DataFrame(rows).round(4).to_string(index=False))
print('Only New_Visitor_x_pos_PageValues is below the threshold, so it is the only one we keep.')


# ---------------------------------------------------------------------------------------------
# 3. Modeling - slides 13 to 15
#    logit P(Abandon = 1 | x) = b0 + b1 x1 + ... + bk xk, odds ratio for feature k = exp(bk)
# ---------------------------------------------------------------------------------------------
print('\n\n3. MODELING')

# B and C are the two models we report. A and D are only there to test the interactions.
MODELS = {
    'A': FEATURES['with_pagevalues'],
    'B': FEATURES['with_pagevalues'] + ['New_Visitor_x_pos_PageValues'],
    'C': FEATURES['without_pagevalues'],
    'D': FEATURES['without_pagevalues'] + ['Weekend_x_New_Visitor'],
}
NAMES = {'A': 'A  with PageValues',
         'B': 'B  with PageValues + New_Visitor x pos_PageValues',
         'C': 'C  without PageValues',
         'D': 'D  without PageValues + Weekend x New_Visitor'}

fits = {}
p_test = {}
p_train = {}
for k, cols in MODELS.items():
    fits[k] = logit_fit(f_train[cols], ytr)
    p_test[k] = predict(fits[k], f_test[cols])
    p_train[k] = predict(fits[k], f_train[cols])

print('\n3.1 Model summary')
model_summary = {}
for k in 'BC':
    model_summary[NAMES[k]] = {'parameters': len(fits[k].params),
                               'train log-likelihood': fits[k].llf,
                               'AIC': fits[k].aic,
                               'BIC': fits[k].bic,
                               'test AUC': roc_auc_score(yte, p_test[k])}
print(pd.DataFrame(model_summary).T.round(3).to_string())


def odds_ratio_table(model):
    ci = model.conf_int()
    table = pd.DataFrame({'coef': model.params,
                          'OR': np.exp(model.params),
                          'CI_low': np.exp(ci[0]),
                          'CI_high': np.exp(ci[1]),
                          'p': model.pvalues})
    return table.drop(index='const')


or_B = odds_ratio_table(fits['B'])
or_C = odds_ratio_table(fits['C'])

print('\n3.2 Model C (without PageValues) - odds ratios with 95% CIs')
print(or_C.round(3).to_string())

print('\n3.3 Model B (with PageValues) - odds ratios with 95% CIs, only terms with p < 0.05')
print(or_B[or_B['p'] < 0.05].sort_values('p').round(3).to_string())

print('\n3.4 Effects shown on slide 15, as % change in the odds of abandoning (Model C)')
bC = fits['C'].params
slide_effects = {
    'Traffic source 13 (vs 2)': bC['TrafficType_13'],
    'Near a special day': bC['near_SpecialDay'],
    'Feb/Mar (vs May)': bC['Month_Feb_Mar'],
    'Exit rate, per +1 percentage point': bC['ExitRates_pp'],
    'Product pages, 20 vs 10': bC['log_ProductRelated'] * np.log(21 / 11),
    'New visitor (vs returning)': bC['New_Visitor'],
    'Time per product page, 60 vs 30 s': bC['log_ProductRelated_avg_dur'] * np.log(61 / 31),
    'Viewed any administrative page': bC['any_Administrative'],
    'Traffic source 8 (vs 2)': bC['TrafficType_8'],
    'November (vs May)': bC['Month_Nov'],
}
pct_change = {k: (np.exp(v) - 1) * 100 for k, v in slide_effects.items()}
print(pd.Series(pct_change).round(1).to_string())

# pos_PageValues and log_PageValues always move together, so read them as one effect:
# going from PageValues = 0 to the median non-zero value
bB = fits['B'].params
median_log_pv = f_train.loc[f_train['pos_PageValues'] == 1, 'log_PageValues'].median()
pv_effect = bB['pos_PageValues'] + bB['log_PageValues'] * median_log_pv
pv_effect_new = pv_effect + bB['New_Visitor_x_pos_PageValues']
print(f'\nModel B: reaching a page with the median non-zero PageValue ({np.expm1(median_log_pv):.1f}) '
      f'gives OR {np.exp(pv_effect):.3f} for returning visitors and {np.exp(pv_effect_new):.3f} '
      'for new visitors.')
print(f'(pos_PageValues on its own, OR {np.exp(bB["pos_PageValues"]):.3f}, is the effect at PageValues = 0, '
      'which can never happen when pos_PageValues = 1.)')


# ---------------------------------------------------------------------------------------------
# 4. Evaluation on the held-out test set - slides 17 to 19
# ---------------------------------------------------------------------------------------------
print('\n\n4. EVALUATION')
print(f'Test set: {len(yte):,} sessions, {(yte == 0).sum()} purchases')

rng = np.random.default_rng(SEED)


def boot_ci(y, p, metric):
    idx = rng.integers(0, len(y), (N_BOOT, len(y)))
    values = [metric(y[i], p[i]) for i in idx]
    return np.percentile(values, [2.5, 97.5])


def boot_diff(y, p1, p2, metric):
    # paired bootstrap: same resamples for both models
    idx = rng.integers(0, len(y), (N_BOOT, len(y)))
    diffs = np.array([metric(y[i], p1[i]) - metric(y[i], p2[i]) for i in idx])
    return diffs.mean(), np.percentile(diffs, [2.5, 97.5])


def pr_auc(y, p):
    # average precision, treating purchase (the rare class) as the positive class
    return average_precision_score(1 - y, 1 - p)


def calib_bins(y, p, bins=10):
    d = pd.DataFrame({'y': y, 'p': p})
    d['bin'] = pd.qcut(d['p'].rank(method='first'), bins, labels=False)
    return d.groupby('bin').agg(n=('y', 'size'), obs=('y', 'mean'), pred=('p', 'mean'))


def hosmer_lemeshow(y, p, bins=10):
    # on held-out data nothing is estimated from these rows, so df = bins rather than bins - 2
    g = calib_bins(y, p, bins)
    obs1 = g['obs'] * g['n']
    exp1 = g['pred'] * g['n']
    obs0 = g['n'] - obs1
    exp0 = g['n'] - exp1
    chi2 = ((obs1 - exp1) ** 2 / exp1 + (obs0 - exp0) ** 2 / exp0).sum()
    return stats.chi2.sf(chi2, bins)


def calibration_slope(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    log_odds = np.log(p / (1 - p))
    return np.asarray(sm.Logit(y, sm.add_constant(log_odds)).fit(disp=0).params)[1]


print('\n4.1 Discrimination and calibration (95% bootstrap CIs from 1,000 resamples)')
rows = []
for k in MODELS:
    auc_lo, auc_hi = boot_ci(yte, p_test[k], roc_auc_score)
    pr_lo, pr_hi = boot_ci(yte, p_test[k], pr_auc)
    rows.append({'model': NAMES[k],
                 'AUC': roc_auc_score(yte, p_test[k]),
                 'AUC 95% CI': f'{auc_lo:.3f} - {auc_hi:.3f}',
                 'train AUC': roc_auc_score(ytr, p_train[k]),
                 'PR-AUC (purchase)': pr_auc(yte, p_test[k]),
                 'PR-AUC 95% CI': f'{pr_lo:.3f} - {pr_hi:.3f}',
                 'Brier': brier_score_loss(yte, p_test[k]),
                 'calibration slope': calibration_slope(yte, p_test[k]),
                 'Hosmer-Lemeshow p': hosmer_lemeshow(yte, p_test[k])})
print(pd.DataFrame(rows).set_index('model').round(3).to_string())
constant_brier = brier_score_loss(yte, np.full(len(yte), ytr.mean()))
print(f'For comparison, a model with no skill gets PR-AUC {1 - yte.mean():.3f} (the purchase rate) '
      f'and Brier {constant_brier:.3f}')

print('\nDifference in test AUC (paired bootstrap):')
for a, b in [('B', 'A'), ('A', 'C'), ('D', 'C')]:
    mean_diff, (lo, hi) = boot_diff(yte, p_test[a], p_test[b], roc_auc_score)
    print(f'  {a} - {b}: {mean_diff:+.4f}  [{lo:+.4f}, {hi:+.4f}]')

print('\n4.2 5-fold stratified cross-validation (training set)')
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = {}   # out-of-fold predictions, used below to pick the threshold
for k, cols in MODELS.items():
    X = f_train[cols].reset_index(drop=True)
    preds = np.zeros(len(X))
    aucs = []
    for train_i, val_i in skf.split(X, ytr):
        model = logit_fit(X.iloc[train_i], ytr[train_i])
        preds[val_i] = predict(model, X.iloc[val_i])
        aucs.append(roc_auc_score(ytr[val_i], preds[val_i]))
    oof[k] = preds
    print(f'  {NAMES[k]:52s} CV AUC {np.mean(aucs):.3f} +/- {np.std(aucs, ddof=1):.3f}')

print('\n4.3 Class weights vs moving the threshold')
for k in 'BC':
    for weights in [None, 'balanced']:
        clf = LogisticRegression(C=np.inf, class_weight=weights, max_iter=5000)   # C=inf means no penalty
        clf.fit(f_train[MODELS[k]], ytr)
        p = clf.predict_proba(f_test[MODELS[k]])[:, 1]
        print(f'  Model {k}, class weights {str(weights):8s}: AUC {roc_auc_score(yte, p):.3f}, '
              f'mean predicted abandonment {p.mean():.1%} (actual {yte.mean():.1%}), '
              f'Brier {brier_score_loss(yte, p):.3f}')
print('Balanced weights hardly change the AUC but make the probabilities wrong, '
      'so we keep the weights off and choose a threshold instead.')


def confusion_at(y_purchase, p_purchase, t):
    pred = p_purchase >= t
    tp = int((pred & (y_purchase == 1)).sum())
    fp = int((pred & (y_purchase == 0)).sum())
    fn = int((~pred & (y_purchase == 1)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else np.nan
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if tp > 0 else 0.0
    return {'threshold': t, 'purchases found': tp, 'false alarms': fp,
            'precision': precision, 'recall': recall, 'F1': f1}


# threshold on P(purchase) that maximises F1 on the out-of-fold predictions,
# then applied once to the test set
print('\nBest-F1 threshold on P(purchase), picked using CV predictions, then used on the test set:')
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
rows = []
for k in 'BC':
    cv_f1 = [confusion_at(1 - ytr, 1 - oof[k], t)['F1'] for t in grid]
    best_t = float(grid[np.argmax(cv_f1)])
    rows.append({'model': k, **confusion_at(1 - yte, 1 - p_test[k], best_t)})
print(pd.DataFrame(rows).set_index('model').round(3).to_string())

print('\nLift: what share of all test purchases are in the sessions with the highest P(purchase)')
for k in 'BC':
    ranked = pd.DataFrame({'purchase': 1 - yte, 'p_purchase': 1 - p_test[k]})
    ranked = ranked.sort_values('p_purchase', ascending=False)
    for frac in [0.1, 0.2, 0.3]:
        top = ranked.head(int(round(len(ranked) * frac)))
        share = top['purchase'].sum() / ranked['purchase'].sum()
        lift = top['purchase'].mean() / ranked['purchase'].mean()
        print(f'  Model {k}, top {frac:.0%}: {share:.1%} of purchases (lift {lift:.2f})')

print('\n4.4 Calibration within subgroups')
groups = {
    'Visitor': f_test['New_Visitor'].map({1: 'New', 0: 'Returning/Other'}),
    'Weekend': f_test['Weekend'].map({1: 'Weekend', 0: 'Weekday'}),
    'Product pages (quintile)': pd.qcut(f_test['log_ProductRelated'].rank(method='first'), 5, labels=QLABELS),
    'Month': c_test['Month'],
}
rows = []
for group_name, g in groups.items():
    for level in sorted(g.unique(), key=str):
        m = (g == level).to_numpy()
        if m.sum() < 30:   # too small to say anything
            continue
        rows.append({'group': group_name, 'level': level, 'n': int(m.sum()),
                     'observed': yte[m].mean(),
                     'pred B': p_test['B'][m].mean(),
                     'pred C': p_test['C'][m].mean()})
subgroups = pd.DataFrame(rows)
subgroups['gap B (pts)'] = (subgroups['pred B'] - subgroups['observed']) * 100
subgroups['gap C (pts)'] = (subgroups['pred C'] - subgroups['observed']) * 100
print(subgroups.round(3).to_string(index=False))

print('\n4.5 Robustness checks')
dup = f_train.duplicated(keep='first').to_numpy()
for k in 'BC':
    cols = MODELS[k]
    no_dups = logit_fit(f_train.loc[~dup, cols], ytr[~dup])
    auc_no_dups = roc_auc_score(yte, predict(no_dups, f_test[cols]))
    ridge = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    ridge.fit(f_train[cols], ytr)
    auc_ridge = roc_auc_score(yte, ridge.predict_proba(f_test[cols])[:, 1])
    print(f'  Model {k}: without the {dup.sum()} duplicate training rows AUC {auc_no_dups:.3f}, '
          f'with an L2 penalty (C = 0.1) AUC {auc_ridge:.3f}')

# How well does the model handle months it has never seen? Train on Feb-Oct, test on Nov/Dec.
# Without the Nov/Dec dummies those sessions get scored as the reference month (May);
# the second version drops the month terms altogether.
train_feb_oct = ~((f_train['Month_Nov'] == 1) | (f_train['Month_Dec'] == 1)).to_numpy()
test_nov_dec = ((f_test['Month_Nov'] == 1) | (f_test['Month_Dec'] == 1)).to_numpy()
actual = yte[test_nov_dec].mean()
print(f'\n  Unseen months: train on Feb-Oct, test on the {test_nov_dec.sum()} Nov/Dec test sessions '
      f'(actual abandonment {actual:.1%})')
for k in 'BC':
    cols = MODELS[k]
    p_all = predict(fits[k], f_test.loc[test_nov_dec, cols])
    print(f'  Model {k}, trained on all months:       AUC {roc_auc_score(yte[test_nov_dec], p_all):.3f}, '
          f'mean predicted {p_all.mean():.1%}')
    versions = [('scored as May', [c for c in cols if c not in ('Month_Nov', 'Month_Dec')]),
                ('no month terms', [c for c in cols if not c.startswith('Month_')])]
    for label, keep in versions:
        model = logit_fit(f_train.loc[train_feb_oct, keep], ytr[train_feb_oct])
        p = predict(model, f_test.loc[test_nov_dec, keep])
        print(f'  Model {k}, trained Feb-Oct, {label:14s}: AUC {roc_auc_score(yte[test_nov_dec], p):.3f}, '
              f'mean predicted {p.mean():.1%} ({(p.mean() - actual) * 100:+.1f} points)')

cooks = fits['B'].get_influence().cooks_distance[0]
print(f"\n  Model B: largest Cook's distance {cooks.max():.4f}, largest coefficient SE "
      f'{fits["B"].bse.max():.2f} (huge SEs would mean separation)')
overlap = f_test.merge(f_train.drop_duplicates(), on=list(f_train.columns), how='left', indicator=True)
print(f'  Test sessions that are identical to a training session: {(overlap["_merge"] == "both").sum()}')

print('\n4.6 Likelihood-ratio tests between nested models (training set)')
for small, big in [('A', 'B'), ('C', 'D'), ('C', 'A')]:
    lr = 2 * (fits[big].llf - fits[small].llf)
    extra = int(fits[big].df_model - fits[small].df_model)
    print(f'  {NAMES[small]}  ->  {NAMES[big]}: chi2 = {lr:.2f}, df = {extra}, '
          f'p = {stats.chi2.sf(lr, extra):.4g}')


# ---------------------------------------------------------------------------------------------
# 5. Prediction - slides 21 to 23
# ---------------------------------------------------------------------------------------------
print('\n\n5. PREDICTION')

# flag a session as high risk if P(abandon) is above the overall training abandonment rate
THRESHOLD = ytr.mean()
print(f'\n5.1 High risk = P(abandon) >= {THRESHOLD:.4f} (the training abandonment rate)')
for k in 'BC':
    flag = p_test[k] >= THRESHOLD
    print(f'  Model {k}: {flag.mean():.1%} of sessions flagged. Abandonment is {yte[flag].mean():.1%} '
          f'for flagged sessions and {yte[~flag].mean():.1%} for the rest')

print('\n5.2 Abandonment by number of product pages viewed (the data has no product categories)')
bands = pd.cut(test_raw['ProductRelated'], [-1, 5, 15, 30, 60, np.inf],
               labels=['0-5', '6-15', '16-30', '31-60', '61+'])
scored = pd.DataFrame({'band': bands, 'actual': yte, 'pred B': p_test['B'], 'pred C': p_test['C'],
                       'reached page with value': f_test['pos_PageValues']}, index=test_raw.index)


def by_band(d):
    return d.groupby('band', observed=True).agg(sessions=('actual', 'size'),
                                                actual=('actual', 'mean'),
                                                pred_B=('pred B', 'mean'),
                                                pred_C=('pred C', 'mean')).round(3)


print('All test sessions:')
print(by_band(scored).to_string())
print('\nOnly sessions that reached a page with value (PageValues > 0):')
print(by_band(scored[scored['reached page with value'] == 1]).to_string())
print("Careful: a buyer's own pages earn page value, so short sessions here are often buyers almost "
      'by definition. The rise with browsing is something to test, not a finding.')

print('\n5.3 Example sessions - how the predicted risk changes')
# Start from a typical training session: median for continuous features, most common value for
# the 0/1 features, and the reference level for every dummy (May, OS 2, Browser 2, Region 1,
# TrafficType 2, weekday, returning visitor).
typical = pd.Series(0.0, index=MODELS['B'])
for c in ['log_ProductRelated_avg_dur', 'ExitRates_pp']:
    typical[c] = f_train[c].median()
for c in ['any_Administrative', 'any_Informational', 'zero_BounceRates', 'zero_dur_with_pages',
          'near_SpecialDay', 'Weekend']:
    typical[c] = float(f_train[c].mode()[0])
if typical['any_Administrative'] == 1:
    viewed_admin = f_train['any_Administrative'] == 1
    typical['log_Administrative_avg_dur'] = f_train.loc[viewed_admin, 'log_Administrative_avg_dur'].median()


def make_session(pages, valuable, new_visitor, month=None, exit_pp=None):
    s = typical.copy()
    s['log_ProductRelated'] = np.log1p(pages)
    s['pos_PageValues'] = int(valuable)
    s['log_PageValues'] = median_log_pv if valuable else 0.0
    s['New_Visitor'] = int(new_visitor)
    s['New_Visitor_x_pos_PageValues'] = int(valuable) * int(new_visitor)
    if month:
        s[f'Month_{month}'] = 1
    if exit_pp is not None:
        s['ExitRates_pp'] = exit_pp
    return s


examples = {
    'New visitor, Nov, 10 product pages, reached a page with value': make_session(10, True, True, 'Nov'),
    'Returning visitor, Nov, 10 product pages, reached a page with value': make_session(10, True, False, 'Nov'),
    'Returning visitor, May, 10 product pages, reached a page with value': make_session(10, True, False),
    'Returning visitor, May, 10 product pages, no page with value': make_session(10, False, False),
    'Returning visitor, May, 3 product pages, no page with value, exit rate 10 pp':
        make_session(3, False, False, exit_pp=10.0),
}
rows = []
for label, s in examples.items():
    rows.append({'session': label,
                 'P(abandon), Model B': predict(fits['B'], s[MODELS['B']].to_frame().T)[0],
                 'P(abandon), Model C': predict(fits['C'], s[MODELS['C']].to_frame().T)[0]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
