# Model card: TF-IDF Logistic Regression baseline

## Intended use

This model is an educational baseline for identifying writing-pattern signals in English news articles. It is not a fact-checker and must not be used as proof that an article is true or false.

## Training data

The model uses the local ISOT `True.csv` and `Fake.csv` files. Dataset analysis is recorded in [dataset_analysis.md](dataset_analysis.md). ISOT contains publisher and formatting differences that can inflate scores.

## Input and output

- Input: English news text, optionally with a headline.
- Output: `likely_fake`, `likely_reliable`, or `inconclusive`, plus probabilities and local TF-IDF feature weights.
- An inconclusive result is returned when the highest probability is between 0.50 and 0.60.

## Limitations

- Performance may not transfer to current or out-of-distribution news.
- The model does not retrieve evidence or verify claims.
- Token importance explains model behavior, not truth.
- Tamil and other languages are unsupported in this baseline.

## Evaluation

See [ml_comparison.md](ml_comparison.md) and [error_analysis.md](error_analysis.md) after running the evaluation commands. Test results must be reported once and must not be used for tuning.

