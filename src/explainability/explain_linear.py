"""Local explanations for TF-IDF linear classifiers."""


def explain_pipeline(model, text: str, limit: int = 10) -> list[dict[str, float | str]]:
    if not hasattr(model[-1], "coef_"):
        return []
    vectorizer = model["tfidf"]
    features = vectorizer.get_feature_names_out()
    weights = model[-1].coef_[0]
    values = vectorizer.transform([text]).toarray()[0]
    ranked = sorted(
        ((abs(values[i] * weights[i]), features[i], values[i] * weights[i]) for i in range(len(features)) if values[i]),
        reverse=True,
    )[:limit]
    return [
        {"token": token, "weight": round(float(weight), 4), "direction": "reliable" if weight > 0 else "fake"}
        for _, token, weight in ranked
    ]

