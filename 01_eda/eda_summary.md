# EDA summary: cart abandonment (UCI Online Shoppers)

Abandon = 1 − Revenue (the session ended without a purchase). Section numbers match `eda_ca.py`.

## 1. The data

- 12,330 sessions and 18 columns, plus the derived `Abandon` column
- 10 numeric columns: page counts and durations for Administrative, Informational and ProductRelated pages, plus BounceRates, ExitRates, PageValues and SpecialDay
- Text columns: Month and VisitorType. Boolean columns: Weekend and Revenue
- OperatingSystems, Browser, Region and TrafficType are stored as integers but are category codes

## 2. Missing values and duplicates

- Missing values: 0
- Exact duplicate rows: 125 (1.0%)
- All 125 duplicate rows are abandoned sessions

## 3. Outcome balance

| Outcome   | Sessions | Share |
|:----------|---------:|------:|
| Abandoned |   10,422 | 84.5% |
| Purchased |    1,908 | 15.5% |

About 5.5 abandoned sessions for every purchase.

## 4. Numeric features

| Feature                 |    Mean | Median |       Max | Skew | Share zero | Mean if purchased | Mean if abandoned |
|:------------------------|--------:|-------:|----------:|-----:|-----------:|------------------:|------------------:|
| Administrative          |    2.32 |   1.00 |     27.00 | 1.96 |      46.8% |              3.39 |              2.12 |
| Administrative_Duration |   80.82 |   7.50 |  3,398.75 | 5.62 |      47.9% |            119.48 |             73.74 |
| Informational           |    0.50 |   0.00 |     24.00 | 4.04 |      78.7% |              0.79 |              0.45 |
| Informational_Duration  |   34.47 |   0.00 |  2,549.38 | 7.58 |      80.5% |             57.61 |             30.24 |
| ProductRelated          |   31.73 |  18.00 |    705.00 | 4.34 |       0.3% |             48.21 |             28.72 |
| ProductRelated_Duration | 1,194.75 | 598.94 | 63,973.52 | 7.26 |       6.1% |          1,876.21 |          1,069.99 |
| BounceRates             |   0.022 |  0.003 |      0.20 | 2.95 |      44.8% |             0.005 |             0.025 |
| ExitRates               |   0.043 |  0.025 |      0.20 | 2.15 |       0.6% |             0.020 |             0.047 |
| PageValues              |    5.89 |   0.00 |    361.76 | 6.38 |      77.9% |             27.27 |              1.98 |
| SpecialDay              |    0.06 |   0.00 |      1.00 | 3.30 |      89.9% |             0.023 |             0.068 |

## 5. Abandonment by month

Jan and Apr are not in the data.

| Month | Sessions | Abandon % |
|:------|---------:|----------:|
| Feb   |      184 |      98.4 |
| Mar   |    1,907 |      89.9 |
| May   |    3,364 |      89.1 |
| June  |      288 |      89.9 |
| Jul   |      432 |      84.7 |
| Aug   |      433 |      82.4 |
| Sep   |      448 |      80.8 |
| Oct   |      549 |      79.1 |
| Nov   |    2,998 |      74.6 |
| Dec   |    1,727 |      87.5 |

## 6. Abandonment by visitor type

| Visitor type      | Sessions | Abandon % |
|:------------------|---------:|----------:|
| New_Visitor       |    1,694 |      75.1 |
| Other             |       85 |      81.2 |
| Returning_Visitor |   10,551 |      86.1 |

New vs other visitors: p < 0.0001

## 7. Weekend vs weekday

| Day type | Sessions | Abandon % |
|:---------|---------:|----------:|
| Weekday  |    9,462 |      85.1 |
| Weekend  |    2,868 |      82.6 |

p = 0.0011

## 8. Special days

SpecialDay measures how close the visit is to a holiday, allowing for delivery time (0 = not close, 1 = the peak, about a week before the holiday). For Valentine's Day it is non-zero from Feb 2 to Feb 12 and reaches 1 on Feb 8. In this data it is non-zero only in Feb and May.

| SpecialDay | Sessions | Abandon % |
|-----------:|---------:|----------:|
|        0.0 |   11,079 |      83.5 |
|        0.2 |      178 |      92.1 |
|        0.4 |      243 |      94.7 |
|        0.6 |      351 |      91.7 |
|        0.8 |      325 |      96.6 |
|        1.0 |      154 |      93.5 |

SpecialDay > 0 vs 0: p < 0.0001

## 9. Coded categorical columns

| Column           | Levels |
|:-----------------|-------:|
| OperatingSystems |      8 |
| Browser          |     13 |
| Region           |      9 |
| TrafficType      |     20 |

Traffic types with at least 100 sessions, sorted by abandonment:

| TrafficType | Sessions | Abandon % |
|------------:|---------:|----------:|
|           8 |      343 |      72.3 |
|          20 |      198 |      74.7 |
|           2 |    3,913 |      78.4 |
|           5 |      260 |      78.5 |
|          10 |      450 |      80.0 |
|          11 |      247 |      81.0 |
|           4 |    1,069 |      84.6 |
|           6 |      444 |      88.1 |
|           1 |    2,451 |      89.3 |
|           3 |    2,052 |      91.2 |
|          13 |      738 |      94.2 |

## 10. PageValues

- Sessions with PageValues = 0: 77.9%
- Abandonment when PageValues = 0: 96.1%
- Abandonment when PageValues > 0: 43.7% (p < 0.0001)

Non-zero PageValues split into quartiles:

| Quartile | Sessions | Abandon % |
|:---------|---------:|----------:|
| Q1       |      683 |      63.7 |
| Q2       |      682 |      51.3 |
| Q3       |      682 |      37.7 |
| Q4       |      683 |      22.0 |

## 11. Exit and bounce rates

ExitRates quintiles (2,466 sessions each):

| Quintile | Abandon % |
|:---------|----------:|
| Q1       |      72.8 |
| Q2       |      77.7 |
| Q3       |      83.0 |
| Q4       |      91.4 |
| Q5       |      97.8 |

BounceRates is 0 for 44.8% of sessions, so zero is treated separately (as for PageValues). Quintiles of all sessions would split those ties by row order, and the file is roughly sorted by month.

- Abandonment when BounceRates = 0: 81.2%
- Abandonment when BounceRates > 0: 87.2% (p < 0.0001)

Non-zero BounceRates split into quintiles (1,362–1,363 sessions each):

| Quintile | Abandon % |
|:---------|----------:|
| Q1       |      75.6 |
| Q2       |      80.8 |
| Q3       |      87.7 |
| Q4       |      93.3 |
| Q5       |      98.6 |

## 12. Product browsing (quintiles, 2,466 sessions each)

| Quintile | ProductRelated abandon % | ProductRelated_Duration abandon % |
|:---------|-------------------------:|----------------------------------:|
| Q1       |                     95.8 |                              95.9 |
| Q2       |                     89.0 |                              90.6 |
| Q3       |                     82.5 |                              82.5 |
| Q4       |                     80.1 |                              79.0 |
| Q5       |                     75.3 |                              74.7 |

## 13. Correlation with abandonment

| Feature                 |      r |
|:------------------------|-------:|
| PageValues              | −0.493 |
| ExitRates               | +0.207 |
| ProductRelated          | −0.159 |
| ProductRelated_Duration | −0.152 |
| BounceRates             | +0.151 |
| Administrative          | −0.139 |
| Informational           | −0.095 |
| Administrative_Duration | −0.094 |
| SpecialDay              | +0.082 |
| Informational_Duration  | −0.070 |

## 14. Correlated feature pairs (|r| > 0.6)

| Pair                                     |     r |
|:-----------------------------------------|------:|
| BounceRates ~ ExitRates                  | 0.913 |
| ProductRelated ~ ProductRelated_Duration | 0.861 |
| Informational ~ Informational_Duration   | 0.619 |
| Administrative ~ Administrative_Duration | 0.602 |

## 15. Skew before and after log(1 + x)

| Feature                 |  Raw | log1p |
|:------------------------|-----:|------:|
| Administrative          | 1.96 |  0.57 |
| Administrative_Duration | 5.62 |  0.26 |
| Informational           | 4.04 |  2.03 |
| Informational_Duration  | 7.58 |  1.92 |
| ProductRelated          | 4.34 | −0.05 |
| ProductRelated_Duration | 7.26 | −1.42 |
| BounceRates             | 2.95 |  2.88 |
| ExitRates               | 2.15 |  2.06 |
| PageValues              | 6.38 |  1.81 |
| SpecialDay              | 3.30 |  3.12 |
