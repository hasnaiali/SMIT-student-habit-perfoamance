# Classification Assignment — Heart Disease Prediction

This submission contains two complete, end-to-end classification pipelines, since
two datasets were provided for the assignment.

## Contents

| File | Description |
|---|---|
| `heart_failure_classification.ipynb` | Full pipeline on the Heart Failure Clinical Records dataset (predicts `DEATH_EVENT`) |
| `framingham_classification.ipynb` | Full pipeline on the Framingham Heart Study dataset (predicts `TenYearCHD`) |
| `heart_failure_clinical_records_dataset.csv` | Source dataset for notebook 1 (299 patients, 13 columns) |
| `framingham.csv` | Source dataset for notebook 2 (4,238 patients, 16 columns) |
| `README.md` | This file |

## What each notebook does

Both notebooks follow the same required pipeline:

1. **Data loading & exploration** — shape, dtypes, statistical summary
2. **Missing value handling**
   - Heart Failure dataset: no missing values (verified and documented)
   - Framingham dataset: missing values in `education`, `cigsPerDay`, `BPMeds`,
     `totChol`, `BMI`, `heartRate`, `glucose` — imputed with mode (categorical) /
     median (numeric)
3. **Encoding** — both datasets are already fully numeric, so no additional
   categorical encoding was required (documented explicitly in the notebooks)
4. **Feature scaling** — `StandardScaler` applied (fit on train, applied to test)
5. **Class balancing** — both target classes are imbalanced
   (Heart Failure: ~68/32, Framingham: ~85/15). Training data was balanced via
   **random oversampling of the minority class** (`sklearn.utils.resample`),
   applied only to the training split so the test set stays representative
6. **Model training** — 7 classifiers trained and compared:
   Logistic Regression, K-Nearest Neighbors, SVM, Decision Tree, Random Forest,
   Gradient Boosting, Naive Bayes
7. **Evaluation** — Accuracy, Precision, Recall, F1-Score, full classification
   report, and confusion matrices for every model
8. **Best model selection** — chosen by highest F1-Score (more meaningful than
   accuracy on imbalanced medical data)
9. **Hyperparameter tuning** — `GridSearchCV` (5-fold CV) applied to the best
   model to further optimize performance
10. **Final evaluation** — tuned model re-evaluated on the untouched test set,
    with a before/after comparison table

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook heart_failure_classification.ipynb
jupyter notebook framingham_classification.ipynb
```

Both notebooks are already executed end-to-end with all outputs (tables, metrics,
and charts) visible, so they can also simply be opened and read without re-running.

## Key findings

- **Heart Failure dataset:** `time` (follow-up duration), `serum_creatinine`,
  `ejection_fraction`, and `age` were the strongest predictors of death.
- **Framingham dataset:** `age`, `sysBP`, `prevalentHyp`, `diaBP`, and `glucose`
  were the strongest predictors of developing CHD within 10 years — consistent
  with known cardiovascular risk factors.
- In both notebooks, the ensemble tree-based models (Random Forest / Gradient
  Boosting) tended to perform best, and hyperparameter tuning further improved
  their F1-Score on the test set (see Section 11 of each notebook for exact
  numbers).

## Notes on approach

- `imbalanced-learn` (SMOTE) was not used; instead balancing was done with
  `sklearn.utils.resample` (random oversampling), which achieves the same goal
  using only scikit-learn.
- Scaling and balancing were always fit/derived from the **training set only**,
  to avoid data leakage into the test set.
