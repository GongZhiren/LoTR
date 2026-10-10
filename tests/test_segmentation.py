from lotr.segmentation import delimiter_token_ids, sentence_spans


class ToyTokenizer:
    vocab = {"\n": [10], ".": [11], ".\n": [12]}

    def encode(self, text, add_special_tokens=False):
        return self.vocab[text]


def test_delimiters_are_first_tokens_in_order():
    assert delimiter_token_ids(ToyTokenizer()) == [10, 11, 12]


def test_spans_close_on_delimiters_and_drop_the_trailing_fragment():
    completion = [1, 2, 11, 3, 12, 4, 5]
    assert sentence_spans(completion, [10, 11, 12]) == [(0, 3), (3, 5)]


def test_completion_without_delimiter_is_one_sentence():
    assert sentence_spans([1, 2, 3], [11]) == [(0, 3)]
    assert sentence_spans([], [11]) == []
