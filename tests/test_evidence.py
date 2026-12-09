from evidence_engine.claims import extract_claims
from evidence_engine.claims import validate_claims
from evidence_engine.service import _normalize_sources


def test_extract_claims_skips_questions_and_limits_results():
    text = (
        "The council approved the plan on Tuesday. "
        "Is this announcement confirmed? "
        "The project will add electric buses next year."
    )
    assert extract_claims(text) == [
        "The council approved the plan on Tuesday.",
        "The project will add electric buses next year.",
    ]


def test_normalize_sources_discards_invalid_urls_and_keeps_review_metadata():
    sources = _normalize_sources(
        [{
            "text": "A claim",
            "claimReview": [
                {
                    "url": "https://example.com/review",
                    "title": "Review",
                    "reviewDate": "2025-01-02",
                    "textualRating": "False",
                    "publisher": {"name": "Example Check", "site": "example.com"},
                },
                {"url": "javascript:alert(1)"},
            ],
        }]
    )
    assert len(sources) == 1
    assert sources[0]["rating"] == "False"


def test_validate_claims_rejects_claims_not_present_in_article():
    article = "The council approved the plan on Tuesday."
    assert validate_claims(article, ["The council approved the plan on Tuesday.", "The mayor resigned."], 5) == [
        "The council approved the plan on Tuesday."
    ]
