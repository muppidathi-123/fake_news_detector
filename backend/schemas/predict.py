from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator


class PredictRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20_000)
    headline: str | None = Field(default=None, max_length=500)
    source_url: HttpUrl | None = None
    language: Literal["auto", "en", "ta"] = "auto"
    explain: bool = True

    @field_validator("text")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


class PredictionResponse(BaseModel):
    analysis_id: int
    label: Literal["likely_fake", "likely_reliable", "inconclusive"]
    confidence: float
    probabilities: dict[str, float]
    language: str
    model: dict[str, str]
    explanation: list[dict[str, float | str]]
    explainability: dict[str, dict[str, object]]
    disclaimer: str
    created_at: datetime

