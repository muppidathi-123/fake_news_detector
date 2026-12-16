# Model card: TF-IDF + Logistic Regression baseline

## Model identity

- Model name: `logreg_tfidf`
- Type: supervised binary text classifier
- Current serving model: `models/classical/logreg_tfidf.joblib`
- Version exposed by the API: `0.1.0`

## Intended use

This model is intended to identify language patterns associated with the
training labels in the ISOT-style news dataset. It is suitable for research,
prototyping, and triage workflows where a human reviews the original article
and its sources.

The prediction is not a fact check and must not be treated as proof that an
article is true or false.

## Training data and method

The pipeline combines article title and body text, removes duplicate normalized
content, creates reproducible stratified train/validation/test splits, and uses
TF-IDF features with balanced Logistic Regression. The split seed is `42`.

The training command writes model comparison metrics to
`reports/generated/classical_comparison.json`.

## Evaluation

The evaluation reports accuracy, macro precision, macro recall, macro F1,
ROC-AUC, PR-AUC, Brier score, and a fixed-order confusion matrix. Metrics must
be generated from the repository's locked test split; no performance values are
hard-coded in this document.

For deployment decisions, also evaluate on articles from publishers and topics
that were not represented in training. The ISOT-style dataset can contain
publisher and formatting leakage, so an in-distribution score may overstate
real-world performance.

## Explainability

The API exposes the highest-contribution TF-IDF tokens for the Logistic
Regression decision. These tokens describe model behavior and are not causal
evidence. The UI must keep this explanation separate from the evidence
verification result.

## External validation and monitoring artifacts

The repository includes repeatable diagnostics for data and deployment review:

- `src/evaluation/evaluate_external.py` evaluates an independently supplied CSV.
- `src/evaluation/external_error_analysis.py` lists false-positive and
  false-negative examples for human review.
- `src/evaluation/drift_analysis.py` compares text length, token counts, and
  vocabulary overlap with the training data.
- `src/evaluation/calibration_report.py` measures confidence calibration using
  expected calibration error.
- `src/evaluation/threshold_analysis.py` compares thresholds without changing
  the production decision policy.

The generated reports under `reports/generated/` are dataset-specific evidence,
not permanent model guarantees. A release should record the dataset identity,
labeling process, model artifact hash, and evaluation date.

## Release gates

Before presenting this model as a production capability:

1. Evaluate on independently labeled, recent articles from unseen publishers.
2. Review false positives and false negatives with a domain expert.
3. Check calibration and drift on the intended serving population.
4. Keep model prediction, evidence retrieval, and source credibility as
   separate signals in the user interface.
5. Require human review for inconclusive, high-impact, or temporally conflicting
   claims.
6. Do not change the threshold or retrain using the external test set.

## Limitations and risks

- English-language training data does not establish Tamil support.
- The model can learn source, formatting, topic, or time-period artifacts.
- Confidence is a model score and is not automatically a calibrated factual
  probability.
- Evidence quality depends on the configured provider. Missing sources or
  passages are reported as unavailable rather than generated.
- The optional semantic reranker is not enabled unless its dependency and model
  are explicitly configured.
- Human review and independent sources are required for consequential claims.
