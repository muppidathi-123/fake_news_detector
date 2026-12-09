from evidence_engine.summarizer import summarize_evidence


def test_summarizer_returns_insufficient_evidence_without_sources():
    result = summarize_evidence("The council approved the plan.", [])
    assert result["status"] == "insufficient_evidence"
    assert result["source_urls"] == []


def test_summarizer_does_not_accept_unknown_citation(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "content": '{"verdict":"supported","summary":"Supported.","source_urls":["https://not-returned.example/review"]}'
                    }
                }]
            }

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr("evidence_engine.summarizer.httpx.post", lambda *args, **kwargs: FakeResponse())
    result = summarize_evidence(
        "The council approved the plan.",
        [{"url": "https://verified.example/review", "title": "Review", "rating": "True"}],
    )
    assert result["status"] == "provider_error"
    assert result["verdict"] == "insufficient_evidence"
    assert result["source_urls"] == ["https://verified.example/review"]


def test_summarizer_accepts_only_returned_citations(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "content": '{"verdict":"supported","summary":"The review rates the claim as true.","source_urls":["https://verified.example/review"]}'
                    }
                }]
            }

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr("evidence_engine.summarizer.httpx.post", lambda *args, **kwargs: FakeResponse())
    result = summarize_evidence(
        "The council approved the plan.",
        [{"url": "https://verified.example/review", "title": "Review", "rating": "True"}],
    )
    assert result["status"] == "available"
    assert result["verdict"] == "supported"
