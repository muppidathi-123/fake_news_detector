# Classical model comparison

These metrics were generated from the executed training run. The test split must not be used for tuning.

| Model | Validation F1 | Test F1 | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|
| logreg_tfidf | 0.9901 | 0.9893 | 0.9991 | 0.9994 |
| naive_bayes_tfidf | 0.9616 | 0.9599 | 0.9915 | 0.9917 |
| random_forest_tfidf | 0.9922 | 0.9903 | 0.9994 | 0.9996 |

## Interpretation rules

- Select the production candidate using validation performance and operational constraints.
- Use the test metrics once for final reporting; do not tune against them.
- The API uses `inconclusive` when the highest class probability is between 0.50 and 0.60. This is a starting policy and must be calibrated using validation coverage and error analysis.
- High ISOT scores may reflect publisher and formatting leakage; they are not real-world truth accuracy.
