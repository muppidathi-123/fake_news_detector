from src.models.lstm import PAD_TOKEN, UNK_TOKEN, build_vocab, encode_text


def test_vocab_and_padding_are_reproducible():
    vocabulary = build_vocab(["real news", "real report"], min_frequency=1)
    encoded = encode_text("real unknown", vocabulary, max_length=4)
    assert encoded[0] == vocabulary["real"]
    assert encoded[1] == vocabulary[UNK_TOKEN]
    assert encoded[-1] == vocabulary[PAD_TOKEN]

