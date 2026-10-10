"""Token-level sentence segmentation shared by offline compilation and online routing."""

from __future__ import annotations

from collections.abc import Sequence


def delimiter_token_ids(tokenizer) -> list[int]:
    """Token ids that close a reasoning sentence.

    These are the first tokens of ``"\\n"``, ``"."`` and ``".\\n"``, deduplicated in
    order. The same ids end a sentence during compilation and trigger a routing
    update during generation.
    """
    ids: list[int] = []
    for delimiter in ("\n", ".", ".\n"):
        encoded = tokenizer.encode(delimiter, add_special_tokens=False)
        if encoded:
            ids.append(int(encoded[0]))
    return list(dict.fromkeys(ids))


def sentence_spans(
    completion_ids: Sequence[int], delimiters: Sequence[int]
) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` sentence spans over a completion.

    Every span ends with (and includes) a delimiter token. Tokens after the last
    delimiter do not form a sentence; a completion without any delimiter is
    treated as a single sentence.
    """
    if not completion_ids:
        return []
    closing = {int(token) for token in delimiters}
    ends = [i + 1 for i, token in enumerate(completion_ids) if int(token) in closing]
    if not ends:
        return [(0, len(completion_ids))]
    starts = [0] + ends[:-1]
    return list(zip(starts, ends))
