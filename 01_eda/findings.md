# Key findings: cart abandonment EDA

Numbers come from `eda_ca.py`; the full tables are in `eda_summary.md`. Section references (§) match the script.

1. **84.5% of sessions end without a purchase** (§3)  
   10,422 abandoned vs 1,908 purchased out of 12,330 sessions, about 5.5 to 1. A model that always predicts "abandon" would already be 84.5% accurate, so judge models with AUC, precision/recall or F1 rather than accuracy, and consider class weighting.

2. **Data is complete with 125 exact duplicate rows (1.0%)** (§2, §5)  
   No column has missing values. All 125 duplicates are abandoned sessions. There is no session ID, so they may be separate sessions that happen to look the same (most likely short, one-page visits) rather than errors; say in the report whether they were kept or dropped. Jan and Apr are missing, and month sizes are very uneven (Feb has 184 sessions, May has 3,364), so month effects partly reflect how the data was sampled.

3. **PageValues is the clearest signal: 96.1% abandon when PageValues = 0 vs 43.7% when it is above 0** (§10, §13)  
   78% of sessions have PageValues = 0 (p < 0.0001). Among non-zero values, abandonment falls steadily from 63.7% in the lowest quartile to 22.0% in the highest. It has the strongest correlation with Abandon of any numeric feature (r = −0.49). Caveat: Google Analytics calculates PageValues from the pages visited before a purchase, so it partly measures the outcome itself; report models with and without it.

4. **High exit rates go with abandonment: 72.8% in the lowest ExitRates quintile vs 97.8% in the highest** (§11, §13)  
   The rise is steady across all five quintiles (r = +0.21). BounceRates is 0 for 45% of sessions, which abandon 81.2% of the time vs 87.2% above 0 (p < 0.0001). Among non-zero values, abandonment rises steadily from 75.6% in the lowest quintile to 98.6% in the highest, so the lowest non-zero bounce rates abandon less than zero does. A single straight-line term won't capture that; consider a zero indicator alongside the rate. (An earlier version reported a dip in the middle quintiles; that came from splitting the tied zeros by row order, not from the data.)

5. **More product browsing goes with fewer abandons: 95.9% in the shortest ProductRelated_Duration quintile vs 74.7% in the longest** (§12, §13)  
   The pattern is the same by number of product pages viewed: 95.8% for the fewest vs 75.3% for the most. The correlations are modest (r = −0.15 and −0.16), so browsing matters but is far from decisive.

6. **New visitors abandon less often than returning visitors (75.1% vs 86.1%)** (§6)  
   New visitors make up 14% of sessions (1,694) and returning visitors 10,551. New vs all others: p < 0.0001. The "Other" group is small (85 sessions, 81.2%).

7. **Abandonment varies by month: lowest in Nov (74.6%), highest in Feb (98.4%)** (§5)  
   A spread of 23.7 percentage points. Feb rests on only 184 sessions, so treat it with caution; Nov (2,998 sessions) is the more reliable result. Include Month as a categorical factor.

8. **Weekend sessions abandon slightly less often than weekday sessions (82.6% vs 85.1%)** (§7)  
   2,868 weekend vs 9,462 weekday sessions. The 2.5-point gap is statistically significant (p = 0.0011) but small in practical terms.

9. **Sessions near a special day abandon more often (93.8% vs 83.5% otherwise)** (§8)  
   Only 10% of sessions (1,251) have SpecialDay above 0 (p < 0.0001). Every non-zero level is above 91%, against the intuition that holidays drive purchases. Caveat: SpecialDay is non-zero only in Feb (79 sessions) and May (1,172), both high-abandonment months (98.4% and 89.1%), so this partly reflects month. Model it alongside Month rather than reading it on its own. SpecialDay accounts for delivery time: it peaks about a week before the holiday, not on the day.

10. **Traffic source matters: code 8 has the lowest abandonment (72.3%) and code 13 the highest (94.2%)** (§9)  
   Among the 11 traffic codes with at least 100 sessions (343 and 738 sessions respectively). The codes are anonymised, so the sources can't be named in the report.

11. **9 of 10 numeric features are heavily right-skewed (skew above 2), and log(1 + x) only fixes some of them** (§4, §15)  
   It works well for the counts and durations: Administrative_Duration goes from 5.62 to 0.26, and ProductRelated from 4.34 to −0.05. It barely changes BounceRates (2.95 → 2.88), ExitRates (2.15 → 2.06) or SpecialDay (3.30 → 3.12), because their values lie between 0 and 1 where log(1 + x) is nearly a straight line. For those, and for the mostly-zero columns (Informational, PageValues), consider a zero indicator or binning instead.

12. **4 feature pairs are strongly correlated (|r| > 0.6)** (§14)  
   BounceRates ~ ExitRates (r = 0.91); ProductRelated ~ ProductRelated_Duration (r = 0.86); Informational ~ Informational_Duration (r = 0.62); Administrative ~ Administrative_Duration (r = 0.60). Keep one from each pair or use regularisation to avoid unstable coefficients.

13. **OperatingSystems, Browser, Region and TrafficType are category codes, not quantities** (§9)  
   They have 8, 13, 9 and 20 levels. Encode them as dummy variables and group rare levels; don't use them as numeric predictors.
