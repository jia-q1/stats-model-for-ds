# Data

## Source

**Online Shoppers Purchasing Intention Dataset**, UCI Machine Learning Repository  
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers'
purchasing intention using multilayer perceptron and LSTM recurrent neural networks.
*Neural Computing and Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0

File: `online_shoppers_intention.csv`. It holds 12,330 rows and 18 columns, with no missing values.

## How it connects to the business problem

Each row is one browsing session on an e-commerce site, collected over one year. According to the
dataset authors, each session belongs to a different user, so that no single campaign, special day,
user profile or period dominates. `Revenue` records whether the session ended in a purchase.

We define the target as **Abandon = 1 − Revenue**: the session ended without a purchase.

Strictly speaking, this is *session non-conversion*. The data has no add-to-cart flag, so we can't
separate visitors who put items in a cart from those who only browsed. The presentation should state
this definition plainly.

## Data dictionary

| Column | Type | Meaning |
|:--|:--|:--|
| Administrative, Informational, ProductRelated | count | Number of pages of each type visited in the session |
| Administrative_Duration, Informational_Duration, ProductRelated_Duration | seconds | Total time spent on each page type |
| BounceRates | 0–0.2 | Average bounce rate of the pages visited: the share of visitors who entered on that page and left without another request (Google Analytics) |
| ExitRates | 0–0.2 | Average exit rate of the pages visited: the share of that page's views that were the last in a session (Google Analytics) |
| PageValues | ≥ 0 | Average value of the pages visited, based on pages viewed before completing a transaction (Google Analytics). Partly reflects the outcome; see `01_eda/findings.md` |
| SpecialDay | 0–1 | How close the visit was to a special day such as Valentine's or Mother's Day, allowing for order-to-delivery time. 0 = not close; peaks at 1 |
| Month | category | Month of the session. Jan and Apr are absent |
| OperatingSystems, Browser, Region, TrafficType | category code | Anonymised integer codes. Treat as categories, not numbers |
| VisitorType | category | New_Visitor, Returning_Visitor or Other |
| Weekend | boolean | Session took place at the weekend |
| Revenue | boolean | Session ended in a purchase. **Target source** |
