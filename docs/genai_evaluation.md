# GenAI evaluation checklist

The GenAI layer is an extraction and evidence-synthesis assistant. It is not a
truth oracle and must be evaluated separately from the TF-IDF classifier.

## Required checks

- Every extracted claim must occur in the submitted article.
- Every cited URL must come from the configured evidence provider.
- No-source cases must return `insufficient_evidence`.
- Provider failures must preserve source records and avoid a confident verdict.
- JSON responses must pass application-level validation, not only JSON parsing.
- The ML prediction must not be passed to the evidence synthesizer.

## Evaluation dataset

Create a manually reviewed set of articles containing factual claims, opinions,
questions, satire, mixed evidence, and breaking-news language. Record expected
claims and evidence verdicts before testing the LLM.

Track claim extraction precision, unsupported-claim rate, citation validity,
evidence relevance, verdict accuracy, refusal/error rate, latency, and cost.

Run the automated guardrail tests with:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest -p pytest_asyncio tests/test_summarizer.py -q
```
