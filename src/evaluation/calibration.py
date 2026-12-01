"""Shared confidence policy for model predictions."""


def classify_probability(prob_fake: float, prob_reliable: float, lower: float = 0.50, upper: float = 0.60) -> tuple[str, float]:
    """Return the user-facing label and confidence from binary probabilities."""
    confidence = max(float(prob_fake), float(prob_reliable))
    if lower <= confidence <= upper:
        return "inconclusive", confidence
    return ("likely_reliable" if prob_reliable > prob_fake else "likely_fake"), confidence

