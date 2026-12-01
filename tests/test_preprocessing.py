from src.preprocessing.cleaner import clean_text
from src.evaluation.metrics import confusion_matrix_values


def test_clean_text_removes_urls_html_and_reuters_prefix():
    result = clean_text("WASHINGTON (Reuters) - <b>Breaking</b> news https://example.com")
    assert result == "breaking news"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""


def test_confusion_matrix_has_fixed_binary_order():
    assert confusion_matrix_values([0, 0, 1, 1], [0, 1, 1, 1]) == [[1, 1], [0, 2]]

