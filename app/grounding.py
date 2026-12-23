"""Keeping the Repurposer to the source: every post's quote must be in the source text."""

import re

from app.schemas import Cut, CutList

MAX_QUOTE_WORDS = 25


def _words(text: str) -> str:
    """Lower-case words only, so quotes, dashes and spacing don't matter but wording does."""
    return " ".join(re.findall(r"\w+", text.lower()))


def clip_quote(quote: str) -> str:
    """At most 25 words. The start of a real quote is still in the source."""
    return " ".join(quote.split()[:MAX_QUOTE_WORDS])


def quote_in_source(quote: str, source: str) -> bool:
    wanted = _words(quote)
    return bool(wanted) and f" {wanted} " in f" {_words(source)} "


def ground_cuts(cuts: CutList, source: str) -> tuple[CutList, list[Cut]]:
    """Split the cuts into those whose quote is in the source (quotes clipped to 25 words)
    and those whose quote is not."""
    kept, dropped = [], []
    for cut in cuts.cuts:
        quote = clip_quote(cut.source_quote)
        if quote_in_source(quote, source):
            kept.append(cut.model_copy(update={"source_quote": quote}))
        else:
            dropped.append(cut)
    return CutList(cuts=kept, note=cuts.note), dropped


def thin_source_note(requested: int, returned: int) -> str:
    return (
        f"You asked for {requested} posts, but the source only had material for {returned} "
        "distinct, self-contained moments, so that is what you got."
    )
