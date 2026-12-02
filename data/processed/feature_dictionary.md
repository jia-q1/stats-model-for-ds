# Feature dictionary

| Feature | From | Transformation | Why |
|:--|:--|:--|:--|
| log_ProductRelated | ProductRelated | log(1 + count) | Skewed [11]; more browsing, less abandon [5] |
| log_ProductRelated_avg_dur | ProductRelated, _Duration | log(1 + seconds per page) | Count ~ duration r = 0.86 [12] |
| any_Administrative | Administrative | 1 if > 0 | 0 vs 1+ pages is the main difference |
| log_Administrative_avg_dur | Administrative, _Duration | log(1 + seconds per page) | Count ~ duration r = 0.60 [12] |
| any_Informational | Informational | 1 if > 0 | 79% zero [11] |
| ExitRates_pp | ExitRates | x 100 (percentage points) | Monotone effect [4]; OR per 1 pp |
| zero_BounceRates | BounceRates | 1 if = 0 | Not linear near 0 [4]; r = 0.91 with ExitRates [12] |
| pos_PageValues | PageValues | 1 if > 0 | 96% vs 44% abandon [3] |
| log_PageValues | PageValues | log(1 + value) | Slope among non-zero values [3] |
| near_SpecialDay | SpecialDay | 1 if > 0 | All non-zero levels > 91% abandon [9] |
| Weekend | Weekend | 1 if weekend | [8] |
| New_Visitor | VisitorType | 1 if New_Visitor | 75% vs 86% [6] |
| Month_* | Month | Dummies, ref = May; Feb+Mar, June+Jul merged | [2, 7] |
| OperatingSystems_* | OperatingSystems | Dummies, ref = 2; rare -> Other | [13] |
| Browser_* | Browser | Dummies, ref = 2; rare -> Other | [13] |
| Region_* | Region | Dummies, ref = 1 | [13] |
| TrafficType_* | TrafficType | Dummies, ref = 2; rare -> Other | [10, 13] |
| zero_dur_with_pages | ProductRelated, _Duration | 1 if pages > 0 but duration = 0 | Time not measured; 99% abandon; separates 'unmeasured' from 'short' |
| New_Visitor_x_pos_PageValues | interaction | pos_PageValues x New_Visitor | Candidate, test in model |
| New_Visitor_x_log_ProductRelated | interaction | log_ProductRelated x New_Visitor | Candidate, test in model |
| Weekend_x_New_Visitor | interaction | Weekend x New_Visitor | Candidate, test in model |
| pos_PageValues_x_ExitRates_pp | interaction | ExitRates_pp x pos_PageValues | Candidate, test in model |

Split 80%/20% stratified, seed 42. Duplicates kept. Rare-level threshold: 100.
