# Evaluation: cart abandonment logistic regression (UCI Online Shoppers)
# Fits the candidate models on train.csv and evaluates them on test.csv.
# Prints 14 numbered sections to the terminal and writes tables and charts to 04-evaluation/output/.

import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')
pd.set_option('display.width', 170)
pd.set_option('display.max_columns', 30)

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parent / 'output'
FIG.mkdir(exist_ok=True)
SEED = 42
N_BOOT = 1000
rng = np.random.default_rng(SEED)


# ---------- helpers ----------
def logit_fit(X, y):
    return sm.Logit(y, sm.add_constant(X, has_constant='add')).fit(disp=0, maxiter=200)


def predict(model, X):
    return model.predict(sm.add_constant(X, has_constant='add'))


def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins (y = 1 for the predicted event)."""
    d = pd.DataFrame({'y': y, 'p': p})
    d['b'] = pd.qcut(d['p'].rank(method='first'), bins, labels=False)
    g = d.groupby('b').agg(n=('y', 'size'), obs=('y', 'mean'), pred=('p', 'mean'))
    return float((g['n'] * (g['obs'] - g['pred']).abs()).sum() / g['n'].sum()), g


def hosmer_lemeshow(y, p, bins=10):
    """Hosmer-Lemeshow test on a held-out set. No parameters are estimated from these data, so the
    reference distribution is chi-square with `bins` degrees of freedom (bins - 2 applies only in-sample)."""
    _, g = ece(y, p, bins)
    obs1, exp1 = g['obs'] * g['n'], g['pred'] * g['n']
    obs0, exp0 = g['n'] - obs1, g['n'] - exp1
    chi2 = (((obs1 - exp1) ** 2 / exp1) + ((obs0 - exp0) ** 2 / exp0)).sum()
    return float(chi2), float(1 - stats.chi2.cdf(chi2, bins))


def calib_slope_intercept(y, p):
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    m = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
    # intercept at slope fixed at 1 ("calibration-in-the-large")
    off = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit()
    return float(np.asarray(m.params)[1]), float(np.asarray(off.params)[0])


def boot_ci(y, ps, fn, n=N_BOOT):
    """Bootstrap 95% CI of fn(y, p) for one prediction vector."""
    idx = rng.integers(0, len(y), (n, len(y)))
    vals = [fn(y[i], ps[i]) for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def boot_diff(y, p1, p2, fn, n=N_BOOT):
    idx = rng.integers(0, len(y), (n, len(y)))
    d = np.array([fn(y[i], p1[i]) - fn(y[i], p2[i]) for i in idx])
    return d.mean(), np.percentile(d, [2.5, 97.5])


def confusion_at(y_purchase, p_purchase, t):
    pred = p_purchase >= t
    tp = int(((pred) & (y_purchase == 1)).sum())
    fp = int(((pred) & (y_purchase == 0)).sum())
    fn = int(((~pred) & (y_purchase == 1)).sum())
    tn = int(((~pred) & (y_purchase == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    spec = tn / (tn + fp) if tn + fp else np.nan
    return dict(threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, specificity=spec,
                F1=f1, accuracy=(tp + tn) / len(y_purchase))


# ---------- 1. load ----------
print('\n1. Load data, feature sets and define models')
train = pd.read_csv(ROOT / 'data' / 'processed' / 'train.csv')
test = pd.read_csv(ROOT / 'data' / 'processed' / 'test.csv')
fs = json.load(open(ROOT / 'data' / 'processed' / 'feature_sets.json'))
ytr, yte = train['Abandon'].values, test['Abandon'].values
print('Train:', train.shape, f'abandon = {ytr.mean():.3%}')
print('Test :', test.shape, f'abandon = {yte.mean():.3%}')
print('Majority-class accuracy on test:', round(yte.mean(), 3))

MODELS = {
    'A  with PV':               fs['with_pagevalues'],
    'B  with PV + interaction': fs['with_pagevalues'] + ['New_Visitor_x_pos_PageValues'],
    'C  without PV':            fs['without_pagevalues'],
    'D  without PV + Wkd x New': fs['without_pagevalues'] + ['Weekend_x_New_Visitor'],
}
print(pd.Series({k: len(v) for k, v in MODELS.items()}, name='n_features'))

# ---------- 2. fit ----------
print('\n2. Fit (statsmodels Logit, no penalty, no class weights)')
fits, p_test, p_train = {}, {}, {}
for name, cols in MODELS.items():
    fits[name] = logit_fit(train[cols], ytr)
    p_test[name] = predict(fits[name], test[cols]).values
    p_train[name] = predict(fits[name], train[cols]).values
    print(f'{name:28s} converged={fits[name].mle_retvals["converged"]}  '
          f'AIC={fits[name].aic:,.1f}  BIC={fits[name].bic:,.1f}  pseudo-R2={fits[name].prsquared:.3f}')

# ---------- 3. discrimination ----------
print(f'\n3. Discrimination on the test set (95% bootstrap CIs, {N_BOOT} resamples)')
auc = lambda y, p: roc_auc_score(y, p)
# Purchase is the minority class, so PR-AUC treats Purchase (= 1 - Abandon) as the positive class.
prauc = lambda y, p: average_precision_score(1 - y, 1 - p)
rows = []
for name in MODELS:
    p = p_test[name]
    lo, hi = boot_ci(yte, p, auc)
    plo, phi = boot_ci(yte, p, prauc)
    rows.append(dict(model=name, AUC=roc_auc_score(yte, p), AUC_lo=lo, AUC_hi=hi,
                     train_AUC=roc_auc_score(ytr, p_train[name]),
                     PR_AUC_purchase=prauc(yte, p), PR_lo=plo, PR_hi=phi))
disc = pd.DataFrame(rows).set_index('model')
print(disc.round(3))
print('PR-AUC of a model that ignores the features (= purchase rate):', round(1 - yte.mean(), 3))

print('\nPaired bootstrap differences in test AUC (row - column):')
pairs = [('B  with PV + interaction', 'A  with PV'), ('A  with PV', 'C  without PV'),
         ('D  without PV + Wkd x New', 'C  without PV')]
for a, b in pairs:
    m, (lo, hi) = boot_diff(yte, p_test[a], p_test[b], auc)
    print(f'  {a} - {b}: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]')

# ---------- 4. cross-validation ----------
print('\n4. 5-fold stratified cross-validation on the training set')
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_rows, oof = [], {}
for name, cols in MODELS.items():
    X = train[cols].reset_index(drop=True)
    o = np.zeros(len(train))
    aucs, briers = [], []
    for tr_i, va_i in skf.split(X, ytr):
        m = logit_fit(X.iloc[tr_i], ytr[tr_i])
        o[va_i] = predict(m, X.iloc[va_i]).values
        aucs.append(roc_auc_score(ytr[va_i], o[va_i]))
        briers.append(brier_score_loss(ytr[va_i], o[va_i]))
    oof[name] = o
    cv_rows.append(dict(model=name, cv_AUC_mean=np.mean(aucs), cv_AUC_sd=np.std(aucs, ddof=1),
                        cv_Brier_mean=np.mean(briers), test_AUC=roc_auc_score(yte, p_test[name])))
cv = pd.DataFrame(cv_rows).set_index('model')
print(cv.round(4))

# ---------- 5. calibration ----------
print('\n5. Calibration on the test set')
base_brier = brier_score_loss(yte, np.full(len(yte), ytr.mean()))
cal_rows = []
for name in MODELS:
    p = p_test[name]
    slope, citl = calib_slope_intercept(yte, p)
    e, _ = ece(yte, p)
    hl, hl_p = hosmer_lemeshow(yte, p)
    cal_rows.append(dict(model=name, Brier=brier_score_loss(yte, p), skill=1 - brier_score_loss(yte, p) / base_brier,
                         logloss=log_loss(yte, p), ECE=e, cal_slope=slope, cal_in_large=citl, HL_chi2=hl, HL_p=hl_p))
cal = pd.DataFrame(cal_rows).set_index('model')
print(cal.round(4))
print('Brier of a constant prediction (train abandonment rate):', round(base_brier, 4))
print('(skill = 1 - Brier / constant Brier; cal_slope 1 and cal_in_large 0 are ideal)')

# ---------- 6. class weights ----------
print('\n6. Effect of class weights (model B and C features)')
cw_rows = []
for tag, cols in [('B', MODELS['B  with PV + interaction']), ('C', MODELS['C  without PV'])]:
    for cwn, cw in [('none', None), ('balanced', 'balanced')]:
        lr = LogisticRegression(C=np.inf, class_weight=cw, max_iter=5000)   # C = inf: no penalty
        lr.fit(train[cols], ytr)
        p = lr.predict_proba(test[cols])[:, 0 + 1]
        slope, citl = calib_slope_intercept(yte, p)
        pa = 1 - p
        cw_rows.append(dict(model=tag, weights=cwn, AUC=roc_auc_score(yte, p), Brier=brier_score_loss(yte, p),
                            mean_pred_abandon=p.mean(), cal_slope=slope, cal_in_large=citl,
                            recall_purchase_at_0_5=((p < 0.5) & (yte == 0)).sum() / (yte == 0).sum(),
                            precision_purchase_at_0_5=((p < 0.5) & (yte == 0)).sum() / max((p < 0.5).sum(), 1)))
cw = pd.DataFrame(cw_rows)
print(cw.round(4).to_string(index=False))
print('Observed test abandonment:', round(yte.mean(), 4))

# ---------- 7. thresholds ----------
print('\n7. Decision thresholds (Purchase is the positive class; p_purchase = 1 - P(abandon))')
# Pick the threshold on out-of-fold training predictions, then apply it once to the test set.
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
chosen = {}
for name in MODELS:
    yp = 1 - ytr
    f1s = [confusion_at(yp, 1 - oof[name], t)['F1'] for t in grid]
    chosen[name] = float(grid[int(np.argmax(f1s))])
    print(f'{name:28s} F1-optimal p_purchase threshold (CV on train): {chosen[name]:.2f}')

thr_rows = []
for name in MODELS:
    for label, t in [('0.50', 0.5), ('F1-optimal', chosen[name])]:
        r = confusion_at(1 - yte, 1 - p_test[name], t)
        r.update(model=name, rule=label)
        thr_rows.append(r)
thr = pd.DataFrame(thr_rows).set_index(['model', 'rule'])
print(thr[['threshold', 'TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'F1', 'accuracy']].round(3))

# ---------- 8. gain / lift ----------
print('\n8. Gain and lift for finding purchasers (model C vs B, test set)')
gain_rows = []
for name in ['B  with PV + interaction', 'C  without PV']:
    d = pd.DataFrame({'purchase': 1 - yte, 'pp': 1 - p_test[name]}).sort_values('pp', ascending=False)
    n = len(d)
    for frac in [0.05, 0.10, 0.20, 0.30, 0.50]:
        top = d.head(int(round(n * frac)))
        gain_rows.append(dict(model=name, top_share=frac, purchase_rate_in_top=top['purchase'].mean(),
                              lift=top['purchase'].mean() / d['purchase'].mean(),
                              share_of_all_purchases_captured=top['purchase'].sum() / d['purchase'].sum()))
gain = pd.DataFrame(gain_rows).set_index(['model', 'top_share'])
print(gain.round(3))

# ---------- 9. subgroups ----------
print('\n9. Performance and calibration by subgroup (test set)')
# Subgroups are rebuilt from the processed features (the processed files do not keep the raw columns).
q = pd.qcut(test['log_ProductRelated'].rank(method='first'), 5, labels=['Q1 (fewest)', 'Q2', 'Q3', 'Q4', 'Q5 (most)'])
month_cols = ['Month_Aug', 'Month_Dec', 'Month_Feb_Mar', 'Month_Jun_Jul', 'Month_Nov', 'Month_Oct', 'Month_Sep']
month = pd.Series('May', index=test.index)
for c in month_cols:
    month[test[c] == 1] = c.replace('Month_', '')
traffic_cols = [c for c in test.columns if c.startswith('TrafficType_')]
traffic = pd.Series('2', index=test.index)
for c in traffic_cols:
    traffic[test[c] == 1] = c.replace('TrafficType_', '')

groups = {
    'VisitorType': test['New_Visitor'].map({1: 'New', 0: 'Returning/Other'}),
    'Weekend': test['Weekend'].map({1: 'Weekend', 0: 'Weekday'}),
    'Product pages viewed (quintile)': q,
    'Month': month,
}
sub_tables = {}
for mname in ['B  with PV + interaction', 'C  without PV']:
    p = p_test[mname]
    out = []
    for gname, g in groups.items():
        for lvl in sorted(g.unique(), key=str):
            m = (g == lvl).values
            if m.sum() < 30:
                continue
            a = roc_auc_score(yte[m], p[m]) if 0 < yte[m].mean() < 1 and (1 - yte[m]).sum() >= 5 else np.nan
            out.append(dict(group=gname, level=lvl, n=int(m.sum()), observed=yte[m].mean(), predicted=p[m].mean(),
                            gap=p[m].mean() - yte[m].mean(), AUC=a))
    sub_tables[mname] = pd.DataFrame(out)
    print('\n' + mname)
    print(sub_tables[mname].round(3).to_string(index=False))

print('\nTrafficType (test sessions >= 60), model C:')
p = p_test['C  without PV']
tt = []
for lvl in sorted(traffic.unique(), key=lambda s: (len(s), s)):
    m = (traffic == lvl).values
    if m.sum() >= 60:
        tt.append(dict(TrafficType=lvl, n=int(m.sum()), observed=yte[m].mean(), predicted=p[m].mean(),
                       gap=p[m].mean() - yte[m].mean()))
tt = pd.DataFrame(tt).sort_values('observed')
print(tt.round(3).to_string(index=False))

# ---------- 10. robustness ----------
print('\n10. Robustness checks (model B and C features)')
rb = []
# (a) drop duplicate rows from the training set
dup = train.duplicated(keep='first').values
for tag, cols in [('B', MODELS['B  with PV + interaction']), ('C', MODELS['C  without PV'])]:
    m = logit_fit(train.loc[~dup, cols], ytr[~dup])
    p = predict(m, test[cols]).values
    rb.append(dict(check='drop 95 duplicate train rows', model=tag, AUC=roc_auc_score(yte, p), Brier=brier_score_loss(yte, p)))
# (b) out-of-period: train on sessions outside Nov/Dec, test on Nov/Dec sessions.
# Without Month_Nov and Month_Dec, a Nov/Dec session has every month dummy at 0, so the model scores it
# as the reference month (May, 89% abandonment). A second version drops all month terms, so unseen months
# get the average month instead; comparing the two shows how much of the gap comes from that choice.
out_per = ~((train['Month_Nov'] == 1) | (train['Month_Dec'] == 1))
te_nd = ((test['Month_Nov'] == 1) | (test['Month_Dec'] == 1)).values
for tag, cols in [('B', MODELS['B  with PV + interaction']), ('C', MODELS['C  without PV'])]:
    base = predict(logit_fit(train[cols], ytr), test.loc[te_nd, cols]).values
    variants = [
        ('train Feb-Oct, test Nov/Dec (scored as May)', [c for c in cols if c not in ('Month_Nov', 'Month_Dec')]),
        ('train Feb-Oct, test Nov/Dec (no month terms)', [c for c in cols if not c.startswith('Month_')]),
    ]
    for label, cols2 in variants:
        m = logit_fit(train.loc[out_per, cols2], ytr[out_per])
        p = predict(m, test.loc[te_nd, cols2]).values
        rb.append(dict(check=label, model=tag, AUC=roc_auc_score(yte[te_nd], p),
                       Brier=brier_score_loss(yte[te_nd], p), mean_pred=p.mean(), observed=yte[te_nd].mean()))
    rb.append(dict(check='  same test rows, trained on all months', model=tag, AUC=roc_auc_score(yte[te_nd], base),
                   Brier=brier_score_loss(yte[te_nd], base), mean_pred=base.mean(), observed=yte[te_nd].mean()))
# (c) regularised fit
for tag, cols in [('B', MODELS['B  with PV + interaction']), ('C', MODELS['C  without PV'])]:
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))   # L2 is the default penalty
    pipe.fit(train[cols], ytr)
    p = pipe.predict_proba(test[cols])[:, 1]
    rb.append(dict(check='L2 penalty (C = 0.1)', model=tag, AUC=roc_auc_score(yte, p), Brier=brier_score_loss(yte, p)))
rb = pd.DataFrame(rb)
print(rb.round(4).to_string(index=False))

# overlap of test rows with training rows
merged = test.merge(train.drop_duplicates(), on=list(train.columns), how='left', indicator=True)
print('\nTest rows that also appear exactly in train:', int((merged['_merge'] == 'both').sum()),
      f'({(merged["_merge"] == "both").mean():.1%})')

# ---------- 11. model comparison tests ----------
print('\n11. Likelihood-ratio tests between nested models (fit on the training set)')
def lr_test(small, big):
    d = 2 * (fits[big].llf - fits[small].llf)
    k = fits[big].df_model - fits[small].df_model
    return d, int(k), 1 - stats.chi2.cdf(d, k)
lr_rows = []
for s, b in [('A  with PV', 'B  with PV + interaction'), ('C  without PV', 'D  without PV + Wkd x New')]:
    d, k, pv = lr_test(s, b)
    lr_rows.append(dict(small=s, big=b, chi2=d, df=k, p=pv))
    print(f'  {s} -> {b}: chi2 = {d:.2f}, df = {k}, p = {pv:.4f}')
# Dropping the two PageValues terms from A is a nested test too
cols_nopv = MODELS['C  without PV']
d = 2 * (fits['A  with PV'].llf - fits['C  without PV'].llf)
lr_rows.append(dict(small='C  without PV', big='A  with PV', chi2=d, df=2, p=1 - stats.chi2.cdf(d, 2)))
print(f'  C without PV -> A with PV: chi2 = {d:.1f}, df = 2, p = {1 - stats.chi2.cdf(d, 2):.2e}')

# ---------- 12. influence and separation ----------
print('\n12. Influence and separation (model B, training set)')
mB = fits['B  with PV + interaction']
infl = mB.get_influence()
cooks = infl.cooks_distance[0]
lev = infl.hat_matrix_diag
print('Max Cook\'s distance:', round(float(cooks.max()), 4), '; sessions above 4/n:', int((cooks > 4 / len(train)).sum()))
print('Max leverage:', round(float(lev.max()), 3), '; sessions with leverage > 3p/n:',
      int((lev > 3 * (len(mB.params)) / len(train)).sum()))
print('Largest coefficient standard error:', round(float(mB.bse.abs().max()), 2),
      '(very large SEs would signal separation)')
std_res = mB.resid_pearson
print('Pearson residuals beyond +/-3:', int((np.abs(std_res) > 3).sum()))

# ---------- 13. odds ratios ----------
print('\n13. Odds ratios for abandonment (training fit, 95% CI)')
def or_table(m):
    ci = m.conf_int()
    t = pd.DataFrame({'OR': np.exp(m.params), 'lo': np.exp(ci[0]), 'hi': np.exp(ci[1]), 'p': m.pvalues})
    return t.drop(index='const')
orB, orC = or_table(fits['B  with PV + interaction']), or_table(fits['C  without PV'])
for tag, t in [('Model B (with PageValues + interaction)', orB), ('Model C (without PageValues)', orC)]:
    print('\n' + tag + ': terms with p < 0.05')
    print(t[t['p'] < 0.05].sort_values('p').round(3))

# ---------- 14. save tables ----------
print('\n14. Save tables')
summary = disc.join(cv.drop(columns='test_AUC')).join(cal).join(pd.Series({k: fits[k].aic for k in MODELS}, name='AIC')) \
    .join(pd.Series({k: fits[k].bic for k in MODELS}, name='BIC')).join(pd.Series(chosen, name='F1_threshold_p_purchase'))
summary.round(4).to_csv(FIG / 'model_comparison.csv', index_label='model')
thr.round(4).to_csv(FIG / 'thresholds.csv')
gain.round(4).to_csv(FIG / 'gain_lift.csv')
cw.round(4).to_csv(FIG / 'class_weights.csv', index=False)
rb.round(4).to_csv(FIG / 'robustness.csv', index=False)
pd.DataFrame(lr_rows).round(6).to_csv(FIG / 'likelihood_ratio_tests.csv', index=False)
for tag, t in sub_tables.items():
    t.round(4).to_csv(FIG / f'subgroups_model_{tag[0]}.csv', index=False)
tt.round(4).to_csv(FIG / 'traffic_type_model_C.csv', index=False)
orB.round(4).to_csv(FIG / 'odds_ratios_model_B.csv', index_label='term')
orC.round(4).to_csv(FIG / 'odds_ratios_model_C.csv', index_label='term')
preds = pd.DataFrame({'Abandon': yte})
for name in MODELS:
    preds['p_' + name[0]] = p_test[name]
preds.round(5).to_csv(FIG / 'test_predictions.csv', index_label='test_row')
print('Saved tables to', FIG)

# ---------- charts ----------
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'A  with PV': '#1f77b4', 'B  with PV + interaction': '#17becf',
       'C  without PV': '#d62728', 'D  without PV + Wkd x New': '#ff7f0e'}

# 01 ROC + PR
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for name in MODELS:
    fpr, tpr, _ = roc_curve(yte, p_test[name])
    ax[0].plot(fpr, tpr, color=COL[name], label=f'{name} (AUC {disc.loc[name, "AUC"]:.3f})')
    pr, rc, _ = precision_recall_curve(1 - yte, 1 - p_test[name])
    ax[1].plot(rc, pr, color=COL[name], label=f'{name} (AP {disc.loc[name, "PR_AUC_purchase"]:.3f})')
ax[0].plot([0, 1], [0, 1], 'k:', lw=1)
ax[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC (test set)')
ax[1].axhline(1 - yte.mean(), color='k', ls=':', lw=1, label='No-skill (15.5%)')
ax[1].set(xlabel='Recall (purchase)', ylabel='Precision (purchase)', title='Precision-recall, purchase = positive class')
ax[0].legend(loc='lower right', fontsize=8); ax[1].legend(loc='upper right', fontsize=8)
fig.tight_layout(); fig.savefig(FIG / '01_roc_pr.png', dpi=150); plt.close(fig)

# 02 calibration
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for name, a in [('B  with PV + interaction', ax[0]), ('C  without PV', ax[1])]:
    _, g = ece(yte, p_test[name], 10)
    a.plot([0, 1], [0, 1], 'k:', lw=1)
    a.plot(g['pred'], g['obs'], 'o-', color=COL[name])
    for _, r in g.iterrows():
        se = math.sqrt(r['obs'] * (1 - r['obs']) / r['n'])
        a.errorbar(r['pred'], r['obs'], yerr=1.96 * se, color=COL[name], alpha=.4, capsize=2)
    a.set(xlabel='Mean predicted P(abandon)', ylabel='Observed abandonment rate', xlim=(0, 1.02), ylim=(0, 1.02),
          title=f'{name}\nslope {cal.loc[name, "cal_slope"]:.2f}, ECE {cal.loc[name, "ECE"]:.3f}')
fig.tight_layout(); fig.savefig(FIG / '02_calibration.png', dpi=150); plt.close(fig)

# 03 thresholds
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for name, a in [('B  with PV + interaction', ax[0]), ('C  without PV', ax[1])]:
    rows_ = [confusion_at(1 - yte, 1 - p_test[name], t) for t in grid]
    d = pd.DataFrame(rows_)
    a.plot(d['threshold'], d['precision'], label='Precision', color='#2ca02c')
    a.plot(d['threshold'], d['recall'], label='Recall', color='#1f77b4')
    a.plot(d['threshold'], d['F1'], label='F1', color='k')
    a.axvline(chosen[name], color='grey', ls='--', lw=1)
    a.set(xlabel='Threshold on P(purchase)', title=f'{name} (dashed: CV-chosen {chosen[name]:.2f})')
ax[0].set_ylabel('Purchase class'); ax[0].legend()
fig.tight_layout(); fig.savefig(FIG / '03_thresholds.png', dpi=150); plt.close(fig)

# 04 cumulative gain
fig, ax = plt.subplots(figsize=(5.6, 4.6))
for name in ['B  with PV + interaction', 'C  without PV']:
    d = pd.DataFrame({'purchase': 1 - yte, 'pp': 1 - p_test[name]}).sort_values('pp', ascending=False)
    ax.plot(np.arange(1, len(d) + 1) / len(d), d['purchase'].cumsum() / d['purchase'].sum(), color=COL[name], label=name)
ax.plot([0, 1], [0, 1], 'k:', lw=1, label='Random')
ax.set(xlabel='Share of sessions contacted (highest P(purchase) first)', ylabel='Share of purchasers reached',
       title='Cumulative gain (test set)')
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / '04_gain.png', dpi=150); plt.close(fig)

# 05 subgroup observed vs predicted (model C)
st = sub_tables['C  without PV'].copy()
st['label'] = st['group'].str.split(' ').str[0] + ': ' + st['level'].astype(str)
st = st.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 6))
y_ = np.arange(len(st))
ax.scatter(st['observed'] * 100, y_, color='k', label='Observed', zorder=3)
ax.scatter(st['predicted'] * 100, y_, color=COL['C  without PV'], marker='D', label='Predicted (model C)', zorder=3)
for i, (o, pr_) in enumerate(zip(st['observed'] * 100, st['predicted'] * 100)):
    ax.plot([o, pr_], [i, i], color='grey', lw=1)
ax.set_yticks(y_); ax.set_yticklabels(st['label'], fontsize=8)
ax.set(xlabel='Abandonment rate (%)', title='Observed vs predicted by subgroup (test set)')
ax.legend()
fig.tight_layout(); fig.savefig(FIG / '05_subgroups.png', dpi=150); plt.close(fig)

# 06 odds-ratio forest (key terms)
key = ['New_Visitor', 'zero_dur_with_pages', 'any_Administrative', 'any_Informational', 'zero_BounceRates', 'near_SpecialDay',
       'Weekend', 'ExitRates_pp', 'log_ProductRelated', 'log_ProductRelated_avg_dur', 'pos_PageValues', 'log_PageValues',
       'Month_Nov', 'Month_Dec']
fig, ax = plt.subplots(figsize=(7.5, 6))
for off, (tag, t, c) in zip([-0.15, 0.15], [('B (with PV)', orB, COL['B  with PV + interaction']), ('C (without PV)', orC, COL['C  without PV'])]):
    ks = [k for k in key if k in t.index]
    for i, k in enumerate(key):
        if k in t.index:
            ax.errorbar(t.loc[k, 'OR'], i + off, xerr=[[t.loc[k, 'OR'] - t.loc[k, 'lo']], [t.loc[k, 'hi'] - t.loc[k, 'OR']]],
                        fmt='o', color=c, capsize=2, label=tag if i == 0 or (k == ks[0]) else None)
ax.axvline(1, color='k', ls=':')
ax.set_xscale('log'); ax.set_yticks(range(len(key))); ax.set_yticklabels(key, fontsize=8); ax.invert_yaxis()
h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), fontsize=8)
ax.set(xlabel='Odds ratio for abandonment (log scale, 95% CI)', title='Key odds ratios (training fit)')
fig.tight_layout(); fig.savefig(FIG / '06_odds_ratios.png', dpi=150); plt.close(fig)

print('Saved charts to', FIG)
