# EDA: cart abandonment (UCI Online Shoppers Purchasing Intention)
# Abandon = 1 - Revenue (the session ended without a purchase).
# Prints to the terminal only; no files are written.

import math
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 25)


def abandon_by(groups, data=None):
    """Sessions and abandonment rate (%) for each group (a column name or a Series of labels)."""
    data = df if data is None else data
    t = data.groupby(groups, observed=True)['Abandon'].agg(sessions='size', abandon_pct='mean')
    t['abandon_pct'] = (t['abandon_pct'] * 100).round(1)
    return t


def quintiles(col):
    """Label each session Q1-Q5 by its value of col (ties broken by row order)."""
    return pd.qcut(df[col].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']).rename(col)


def z_test(mask):
    """Two-proportion z-test of the abandonment rate in df[mask] vs df[~mask]. Returns the p-value as text."""
    a, b = df.loc[mask, 'Abandon'], df.loc[~mask, 'Abandon']
    p = df['Abandon'].mean()
    se = math.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
    z = (a.mean() - b.mean()) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return '< 0.0001' if p_value < 0.0001 else round(p_value, 4)


# %% 1. Load the data
print('\n1. Load the data')
df = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'online_shoppers_intention.csv')
print('Shape:', df.shape)
print(df.head())
print()
print(df.dtypes)

# Revenue and Weekend are read as text; turn them into booleans and add the target.
df['Revenue'] = df['Revenue'].astype(str).str.upper().eq('TRUE')
df['Weekend'] = df['Weekend'].astype(str).str.upper().eq('TRUE')
df['Abandon'] = (~df['Revenue']).astype(int)

# %% 2. Missing values and duplicates
print('\n2. Missing values and duplicates')
print('Missing values:', df.isna().sum().sum())
print('Exact duplicate rows:', df.duplicated().sum())
print('Duplicate rows that are abandoned sessions:', df[df.duplicated()]['Abandon'].sum())

# %% 3. Outcome balance
print('\n3. Outcome balance')
print(df['Abandon'].value_counts().rename({1: 'Abandoned', 0: 'Purchased'}))
print('Abandonment rate (%):', round(df['Abandon'].mean() * 100, 1))
print('Abandoned per purchase:', round(df['Abandon'].sum() / df['Revenue'].sum(), 1))

# %% 4. Numeric features
print('\n4. Numeric features')
numeric = ['Administrative', 'Administrative_Duration', 'Informational', 'Informational_Duration',
           'ProductRelated', 'ProductRelated_Duration', 'BounceRates', 'ExitRates',
           'PageValues', 'SpecialDay']
print(df[numeric].describe().T.round(2))

summary = pd.DataFrame({
    'skew': df[numeric].skew(),
    'share_zero': (df[numeric] == 0).mean(),
    'mean_purchased': df[df['Abandon'] == 0][numeric].mean(),
    'mean_abandoned': df[df['Abandon'] == 1][numeric].mean(),
})
print()
print(summary.round(3))

# %% 5. Abandonment by month
print('\n5. Abandonment by month')
months = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
print('Months in data:', [m for m in months if m in set(df['Month'])])
print(abandon_by('Month').reindex(months))

# %% 6. Abandonment by visitor type
print('\n6. Abandonment by visitor type')
print(abandon_by('VisitorType'))
print('New vs other visitors, p-value:', z_test(df['VisitorType'] == 'New_Visitor'))

# %% 7. Weekend vs weekday
print('\n7. Weekend vs weekday')
print(abandon_by('Weekend'))
print('p-value:', z_test(df['Weekend']))

# %% 8. Special days
print('\n8. Special days')
# SpecialDay is how close the visit is to a holiday, allowing for delivery time (0 = not close,
# 1 = the peak, about a week before; e.g. Valentine's Day: non-zero Feb 2-12, 1 on Feb 8).
print(abandon_by('SpecialDay'))
print('SpecialDay > 0 vs 0, p-value:', z_test(df['SpecialDay'] > 0))

# %% 9. Coded categorical columns
print('\n9. Coded categorical columns')
# These are integer codes for categories, not quantities.
for col in ['OperatingSystems', 'Browser', 'Region', 'TrafficType']:
    print(col, 'levels:', df[col].nunique())

print()
traffic = abandon_by('TrafficType')
print('Traffic types with at least 100 sessions:')
print(traffic[traffic['sessions'] >= 100].sort_values('abandon_pct'))

# %% 10. PageValues
print('\n10. PageValues')
zero = df['PageValues'] == 0
print('Sessions with PageValues = 0 (%):', round(zero.mean() * 100, 1))
print('Abandonment when PageValues = 0 (%):', round(df[zero]['Abandon'].mean() * 100, 1))
print('Abandonment when PageValues > 0 (%):', round(df[~zero]['Abandon'].mean() * 100, 1))
print('p-value:', z_test(zero))

# Split the non-zero values into quartiles.
nonzero = df[~zero]
quartile = pd.qcut(nonzero['PageValues'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).rename('PageValues quartile (non-zero only)')
print(abandon_by(quartile, nonzero))

# %% 11. Exit and bounce rates
print('\n11. Exit and bounce rates')
print(abandon_by(quintiles('ExitRates')))
print()

# 45% of sessions have BounceRates = 0. Quintiles of all sessions would split those ties by row order
# (the file is roughly sorted by month), so treat zero separately, as for PageValues.
zero_bounce = df['BounceRates'] == 0
print('Sessions with BounceRates = 0 (%):', round(zero_bounce.mean() * 100, 1))
print('Abandonment when BounceRates = 0 (%):', round(df[zero_bounce]['Abandon'].mean() * 100, 1))
print('Abandonment when BounceRates > 0 (%):', round(df[~zero_bounce]['Abandon'].mean() * 100, 1))
print('p-value:', z_test(zero_bounce))
nonzero_bounce = df[~zero_bounce]
bounce_q = pd.qcut(nonzero_bounce['BounceRates'].rank(method='first'), 5,
                   labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']).rename('BounceRates quintile (non-zero only)')
print(abandon_by(bounce_q, nonzero_bounce))
print()

# %% 12. Product browsing
print('\n12. Product browsing (quintiles)')
for col in ['ProductRelated', 'ProductRelated_Duration']:
    print(abandon_by(quintiles(col)))
    print()

# %% 13. Correlation with abandonment
print('\n13. Correlation with abandonment')
corr = df[numeric + ['Abandon']].corr()
print(corr['Abandon'].drop('Abandon').sort_values(key=abs, ascending=False).round(3))

# %% 14. Correlated feature pairs
print('\n14. Correlated feature pairs')
# Keep each pair once (upper triangle) and show those with |r| > 0.6.
upper = corr.drop(index='Abandon', columns='Abandon')
upper = upper.where(np.triu(np.ones(upper.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(key=abs, ascending=False)
print(pairs[pairs.abs() > 0.6].round(3))

# %% 15. Skew before and after a log transform
print('\n15. Skew before and after log(1 + x)')
print(pd.DataFrame({
    'raw': df[numeric].skew(),
    'log1p': np.log1p(df[numeric]).skew(),
}).round(2))
