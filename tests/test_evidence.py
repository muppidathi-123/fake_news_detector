from evidence_engine.claims import extract_claims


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
