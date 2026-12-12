"""Locate LLM evidence quotes in the source text and compute character offsets.

LLMs cannot count characters, so the model only quotes and this code finds the quote.
Matching runs in two steps (both enforcing word boundaries so short tokens like "C", "Go",
"R" cannot match inside unrelated words such as "algorithms"):

1. exact: `source.find(quote)` at valid word boundaries.
2. relaxed: compare lowercased letters, digits, and skill-significant symbols (`+`, `#`).
   This tolerates small copying slips ("German (A-2)" for "German (A2)", "machine learning"
   for "machine-learning", or case/space shifts) while keeping C++ / C# distinct from C.

On a relaxed match, the evidence text is replaced with the real slice of the source, so the
invariant `evidence.text == raw_text[char_start:char_end]` always holds. A quote that is not
found either way returns None: the model paraphrased or invented it, and the caller drops the item.
"""

_KEEP_SYMBOLS = frozenset("+#")


def _norm_index(text: str) -> tuple[str, list[int]]:
    """Lowercased letters/digits/`+`/`#` of `text` plus each char's index in `text`."""
    chars, positions = [], []
    for i, ch in enumerate(text):
        if ch.isalnum() or ch in _KEEP_SYMBOLS:
            chars.append(ch.lower())
            positions.append(i)
    return "".join(chars), positions


def _has_word_boundaries(source: str, start: int, end: int, check_words: bool = True) -> bool:
    """Prevent single-token matches from splitting words, and always protect C++/C# symbols."""
    first, last = source[start], source[end - 1]
    if start > 0:
        prev = source[start - 1]
        if check_words and first.isalnum() and prev.isalnum():
            return False
        if first in _KEEP_SYMBOLS and (prev.isalnum() or prev in _KEEP_SYMBOLS):
            return False
    if end < len(source):
        nxt = source[end]
        if check_words and last.isalnum() and nxt.isalnum():
            return False
        if (last.isalnum() or last in _KEEP_SYMBOLS) and nxt in _KEEP_SYMBOLS:
            return False
    return True


def _find_exact(quote: str, source: str, check_words: bool) -> tuple[int, int] | None:
    pos = 0
    while True:
        hit = source.find(quote, pos)
        if hit < 0:
            return None
        end = hit + len(quote)
        if _has_word_boundaries(source, hit, end, check_words):
            return hit, end
        pos = hit + 1


def _find_relaxed(quote: str, source: str, check_words: bool) -> tuple[int, int] | None:
    needle, _ = _norm_index(quote)
    if not needle:
        return None
    haystack, positions = _norm_index(source)
    pos = 0
    while True:
        hit = haystack.find(needle, pos)
        if hit < 0:
            return None
        start = positions[hit]
        end = positions[hit + len(needle) - 1] + 1
        if _has_word_boundaries(source, start, end, check_words):
            return start, end
        pos = hit + 1


def locate(quote: str | None, source: str, source_field: str) -> dict | None:
    """Return a contract Evidence dict for `quote`, or None if it is not in `source`."""
    if not quote or not quote.strip():
        return None
    quote = quote.strip()
    check_words = len(quote.split()) == 1

    span = _find_exact(quote, source, check_words) or _find_relaxed(quote, source, check_words)
    if span is None:
        return None
    start, end = span
    return {
        "text": source[start:end],
        "source_field": source_field,
        "char_start": start,
        "char_end": end,
    }
