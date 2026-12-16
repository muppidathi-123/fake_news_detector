"""Conservative temporal consistency checks for claim reports."""

import re
from typing import Any


_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
_ISO_DATE_PATTERN = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")


def analyze_temporal_context(claim: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    claim_dates = _dates(claim)
    source_dates = [str(source.get("publication_date", ""))[:10] for source in sources if source.get("publication_date")]
    claim_years = [int(value[:4]) for value in claim_dates]
    source_years = [int(value[:4]) for value in source_dates if value[:4].isdigit()]
    conflict = bool(claim_years and source_years and max(source_years) < min(claim_years))
    if conflict:
        note = "All available review dates predate the explicitly dated event; human review is required."
    elif claim_dates and source_dates:
        note = "Claim and review dates are available; no conservative date conflict was detected."
    else:
        note = "Insufficient explicit dates for temporal conflict analysis."
    return {
        "claim_dates": claim_dates,
        "source_dates": source_dates,
        "temporal_conflict": conflict,
        "note": note,
    }


def _dates(text: str) -> list[str]:
    values = _ISO_DATE_PATTERN.findall(text)
    existing_years = {value[:4] for value in values}
    values.extend(f"{year}-01-01" for year in _YEAR_PATTERN.findall(text) if year not in existing_years)
    return list(dict.fromkeys(values))
