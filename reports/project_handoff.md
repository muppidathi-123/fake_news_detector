# Fake News Detector — Project Handoff

## Current status

The MVP is operational. It includes dataset preparation, classical machine-learning training, optional LSTM and transformer experiments, a FastAPI backend, a Streamlit frontend, SQLite prediction history, explanations, and evaluation reports.

## How to run the application

From the repository root, start the services in separate terminals:

```powershell
python -m uvicorn backend.main:app
python -m streamlit run frontend/app.py
```

Check the API at `http://127.0.0.1:8000/health` and open the UI at `http://localhost:8501`.

## Demonstration flow

1. Paste an article containing at least 20 characters.
2. Optionally enter a headline.
3. Select **Analyze**.
4. Review the label, confidence, probabilities, explanation, and disclaimer.
5. Open **History** to confirm the prediction was saved.

## Implemented components

- Dataset loading, duplicate removal, stratified splitting, and analysis.
- TF-IDF Logistic Regression production baseline.
- Naive Bayes and Random Forest comparison models.
- Optional LSTM training and evaluation.
- Optional DistilBERT transformer training and test evaluation in Colab.
- FastAPI endpoints: `/health`, `/predict`, `/history`, `/verify`, and `/model-info`.
- Streamlit analysis and history interface.
- Model explanations based on influential linear-model tokens.

## Results and interpretation

Classical model results are recorded in [ml_comparison.md](./ml_comparison.md). The transformer evaluation reached approximately 99.91% accuracy and 99.92% F1 on the locked ISOT test split.

These results must not be presented as real-world truth-detection accuracy. The dataset contains publisher, subject, formatting, and duplicate-related leakage. External, out-of-distribution validation is still required.

## Important limitation

The classifier detects statistical patterns in text. It does not verify claims against reliable sources and must not be treated as a factual authority.

## Recommended future work

1. Add retrieval-based evidence collection and claim verification.
2. Evaluate on an external dataset and recent real-world articles.
3. Add authentication, rate limiting, structured logging, and monitoring.
4. Version model artifacts and create a reproducible deployment image.
5. Add human review for high-impact or inconclusive predictions.
