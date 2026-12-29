# Credit Card Fraud Detection

Fraud detection on the ULB credit card dataset, where 492 of 284,807 transactions
(0.173%) are fraudulent. The goal was to build a classifier that catches as many
frauds as possible while keeping false alerts inside a realistic review budget, and
to evaluate it with precision, recall and PR-AUC rather than accuracy.

Everything lives in one notebook: `credit_card_fraud_detection.ipynb`.

## The data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
collected by the Machine Learning Group at ULB in 2013.

- 284,807 transactions, 30 features, 2 days of traffic
- 492 frauds (0.173%)
- `V1` to `V28` are PCA components. The bank could not release the raw fields, so
  these are the projections plus `Time` and `Amount`
- No missing values. 1,081 duplicate rows, which I did not remove (see Notes)

The CSV is about 150 MB, so it is not in this repository. Download it from Kaggle and
put it wherever your environment can reach it.

## Why not accuracy

A model that predicts "legitimate" for every row scores 99.83% and catches nothing.
I fit that model on purpose as a baseline and it returned exactly 0.00 recall on the
test set, which is the whole argument for using PR-AUC here. ROC-AUC is also a weak
signal at this level of imbalance, so most of the reporting below is on the
precision-recall curve.

## Approach

1. EDA: class distribution, transaction volume by hour, amount distributions, and the
   correlation of each feature with `Class`.
2. Split first, then preprocess. Stratified 80/20 split with `random_state=42`, then
   `RobustScaler` fit on the training set only and applied to `Time` and `Amount`.
3. Baselines: a most-frequent dummy classifier, then logistic regression.
4. Imbalance handling: no handling, `class_weight="balanced"`, SMOTE, and random
   undersampling, compared through 5-fold CV. All resampling sits inside
   `imblearn.pipeline.Pipeline`, so synthetic rows are only ever created from the
   training fold. Doing this before the split is the most common way these projects
   leak test data.
5. Model comparison: logistic regression, random forest, XGBoost and LightGBM, scoring
   `average_precision` over 5 stratified folds.
6. Tuning: `RandomizedSearchCV` on XGBoost, 15 candidates over 3 folds.
7. Threshold and alert budget: rank the test set by predicted probability and ask how
   many frauds land in the top N alerts.

## Results

### Cross-validated PR-AUC on the training set

| Model | Mean PR-AUC | Std | Fit time |
|---|---|---|---|
| Logistic regression | 0.7607 | 0.0416 | 19 s |
| Random forest, 100 trees, depth 12 | 0.8342 | 0.0286 | 874 s |
| XGBoost | 0.8385 | 0.0149 | 47 s |
| LightGBM, defaults | 0.2655 | 0.1920 | 110 s |

XGBoost won on both score and cost. LightGBM with its default settings fell apart, and
its fold scores swung widely; the default `min_child_samples=20` is too coarse to
isolate the small fraud clusters in this data. I left that run in the table because the
failure is more informative than hiding it.

### Imbalance handling, logistic regression on the test set

| Strategy | PR-AUC | Precision | Recall |
|---|---|---|---|
| No handling | 0.7430 | 0.821 | 0.653 |
| Class weights | 0.7205 | 0.061 | 0.918 |
| SMOTE | 0.7292 | 0.057 | 0.918 |
| Undersampling | 0.6944 | 0.039 | 0.918 |

This is the part of the project I would point someone to. Resampling lifted recall to
0.918 and destroyed precision along the way, roughly 1,400 false alerts to catch 90 of
98 frauds. Ranking quality never improved, so nothing was gained. Better to leave the
training distribution alone and move the decision threshold instead.

### Tuned XGBoost on the held-out test set

56,962 transactions, 98 frauds. Best parameters: 232 trees, depth 6, learning rate
0.203, subsample 0.748, colsample 0.646, `min_child_weight=2`,
`scale_pos_weight=100`. Cross-validated PR-AUC came out at 0.8521.

| Operating point | PR-AUC | Precision | Recall | Frauds caught |
|---|---|---|---|---|
| Threshold 0.5 | 0.8787 | 0.890 | 0.827 | 81 / 98 |
| Top 100 by score | 0.8787 | 0.830 | 0.847 | 83 / 98 |
| Dummy classifier | 0.002 | - | 0.000 | 0 / 98 |

Because `scale_pos_weight=100` inflates predicted probabilities, the raw score is not a
probability you can threshold at 0.5 and hand to a review team. Ranking the queue is
closer to how the work actually happens, so I picked the operating point by rank.

### Alert budget

| Alerts reviewed | Frauds caught | Precision | Recall |
|---|---|---|---|
| 25 | 25 | 1.000 | 0.255 |
| 50 | 50 | 1.000 | 0.510 |
| 100 | 83 | 0.830 | 0.847 |
| 200 | 88 | 0.440 | 0.898 |
| 500 | 89 | 0.178 | 0.908 |
| 1000 | 91 | 0.091 | 0.929 |

The chosen point is the top 100 alerts, which is 0.18% of the test traffic: 83 of 98
frauds caught, 17 false alerts. Going to 200 alerts buys 5 more frauds and more than
triples the false positives, which is a bad trade for an analyst's time. Seven frauds
never rank high enough to be reached at any budget I looked at.

## Running it

Budget a while for a full run: 874 seconds for the random forest's 5-fold CV alone,
plus 45 fits in the tuning search, which is why the model comparison cell is the slow
one.

**Colab** (how it was originally run). Upload `creditcard.csv` to your Drive, open the
notebook with the link below, run the cells top to bottom. Cell 2 mounts Drive and
cell 4 reads from `/content/drive/MyDrive/Dataset/creditcard.csv`; change that path if
your file is elsewhere.

[Open in Colab](https://colab.research.google.com/github/Prabhav-sys/Credit-Card-Fraud-Detection/blob/main/credit_card_fraud_detection.ipynb)

The notebook also runs `!pip install imbalanced-learn` and `!pip install lightgbm`
mid-way. `requirements.txt` covers everything if you would rather install up front.

**Local.** Two cells to change: delete cell 2 (it imports `google.colab.drive` and will
raise outside Colab), and point `pd.read_csv` at your local copy of the CSV, for example

```python
df = pd.read_csv("data/creditcard.csv")
```

then

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook credit_card_fraud_detection.ipynb
```

## Repository contents

```
.
├── credit_card_fraud_detection.ipynb   the analysis, start to finish
├── docs/
│   ├── class_distribution.png
│   └── correlation_heatmap.png
├── requirements.txt
└── README.md
```

## Notes and honest gaps

- **Duplicates were not removed.** 1,081 rows are duplicated and I found them early but
  never dropped them. With a random split some of those rows land in both train and
  test, so the test score is probably a little optimistic. `drop_duplicates()` before
  the split would be the correct fix and would cost a re-run of the final cells.
- **No calibration.** The probabilities are uncalibrated by construction, which is why
  the operating point is chosen by rank and not by threshold.
- **No saved model.** The tuned XGBoost is not persisted, so the notebook is the only
  artefact; there is no `models/` file and no inference script.
- **One split, one seed.** All test numbers come from a single stratified split at
  `random_state=42`. Repeated splits would give an error bar.
- **The hour analysis is descriptive only.** Fraud transactions average hour 22.4
  against 26.3 for legitimate ones, but that is a volume-weighted mean and not the same
  as the fraud rate per hour. I would redo it as frauds divided by transactions in each
  hour bucket before drawing a conclusion about when fraudsters operate.
- `Hour` is derived from `Time` during EDA and ends up in the feature matrix as a 31st
  column, which the preprocessing section does not mention.
- A threshold sweep table at 0.05 steps is in the notebook and is not reproduced here;
  it is mostly interesting for showing how flat the precision-recall trade-off is
  between thresholds 0.35 and 0.65.

## References

- Dataset: [Kaggle, Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Dal Pozzolo et al., *Learned lessons in credit card fraud detection from a practitioner perspective*, 2015
- [scikit-learn: precision, recall and F-measures](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [imbalanced-learn: SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- Built alongside the freeCodeCamp 10-hour machine learning course
