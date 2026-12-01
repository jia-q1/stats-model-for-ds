# Estimating the probability of cart abandonment

Team project for the Statistical Models for Data Science course.

## Business problem

Most visits to an online store end without a purchase. If we can estimate **the probability that a
session will be abandoned** from how the visitor is browsing, the business can target interventions
such as discounts, reminders or live chat at the sessions most at risk, and learn which factors drive
abandonment.

**Statistical quantities we estimate**
- P(Abandon = 1 | session features), the probability a session ends without a purchase
- Odds ratios: how much each factor (visitor type, month, browsing behaviour, traffic source, …)
  changes the odds of abandoning

**How we meet the Analysis Challenge:** the prediction comes from a **logistic regression**, a
regression model covered in the course, with no time series and no neural networks. The data is a
public, peer-reviewed dataset from the UCI Machine Learning Repository.

## Project stages

| Stage | Folder | Status | What it contains |
|:--|:--|:--|:--|
| Data | [`data/`](data/) | Done | Raw CSV, source URLs, citation, data dictionary, link to the business problem |
| 1. Exploratory analysis | [`01_eda/`](01_eda/) | Done | `eda_ca.py` (prints to terminal), [`findings.md`](01_eda/findings.md), [`eda_summary.md`](01_eda/eda_summary.md), figures |
| 2. Logistic regression model | [`02_modeling/`](02_modeling/) | Next | Brief and EDA handoff notes in its README |
| 3. Presentation | — | To do | |

**Start here if you're picking up the next stage:** read [`01_eda/findings.md`](01_eda/findings.md),
then [`02_modeling/README.md`](02_modeling/README.md).

## Data at a glance

- 12,330 sessions; 84.5% end without a purchase (10,422 abandoned vs 1,908 purchased)
- Target: Abandon = 1 − Revenue. The data has no add-to-cart flag, so this is strictly *session
  non-conversion*; see [`data/README.md`](data/README.md)
- Source: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the EDA

```powershell
python 01_eda/eda_ca.py
```

It prints 15 numbered sections to the terminal and writes no files. Each section is also a `# %%`
cell, so you can step through it in VS Code's interactive window.

`findings.md` and `eda_summary.md` were written by hand from that output. The charts in
`01_eda/figures/` came from an earlier version of the script and show the same data; they may be
useful for the presentation.

## Repository layout

```
.
├── README.md               ← this file
├── requirements.txt
├── data/
│   ├── README.md           source, URLs, data dictionary
│   └── online_shoppers_intention.csv
├── 01_eda/
│   ├── eda_ca.py           exploratory analysis (terminal output)
│   ├── findings.md         13 key findings for the report
│   ├── eda_summary.md      all result tables
│   └── figures/            charts (abandonment rates, distributions, correlations)
└── 02_modeling/
    └── README.md           modelling brief + handoff from EDA
```
