"""The creator's brand voice: the prompt text for the crews, and checks on their output."""

import re

from app.schemas import BrandVoice, PostDraft

NO_VOICE = "No brand voice set: write in a friendly, clear, direct tone."


def has_voice(voice: BrandVoice | None) -> bool:
    return bool(voice and (voice.tone or voice.samplePhrases or voice.wordsToAvoid))


def voice_brief(voice: BrandVoice | None) -> str:
    """Fills {voice} in every task description of both crews."""
    if not has_voice(voice):
        return NO_VOICE
    lines = []
    if voice.tone:
        lines.append(f"- Tone: {voice.tone}")
    if voice.samplePhrases:
        phrases = "; ".join(f'"{p}"' for p in voice.samplePhrases)
        lines.append(
            "- Phrases the creator uses (match this style; don't paste them into every post): "
            + phrases
        )
    if voice.wordsToAvoid:
        lines.append(
            "- Never use these words or phrases anywhere, hashtags included: "
            + ", ".join(voice.wordsToAvoid)
        )
    return "\n".join(lines)


def _pattern(word: str) -> re.Pattern:
    # Whole word or phrase, any case; lookarounds also work for words ending in symbols.
    return re.compile(rf"(?<!\w){re.escape(word.strip())}(?!\w)", re.IGNORECASE)


def _texts(draft: PostDraft) -> list[str]:
    tags = [tag.lstrip("#") for tag in draft.hashtags]
    return [
        draft.idea,
        draft.hook,
        draft.script,
        draft.call_to_action,
        draft.caption,
        *draft.thumbnail_ideas,
        *tags,
    ]


def avoided_words_in(draft: PostDraft, words: list[str]) -> list[str]:
    """The avoided words that still appear in a post, in the order the creator listed them."""
    texts = _texts(draft)
    return [w for w in words if w.strip() and any(_pattern(w).search(t) for t in texts)]


def voice_warnings(draft: PostDraft, voice: BrandVoice | None) -> list[str]:
    return avoided_words_in(draft, voice.wordsToAvoid) if voice else []


def scrub(text: str, words: list[str]) -> str:
    """Removes avoided words (fake crew only; real output is flagged, not rewritten)."""
    for word in words:
        if word.strip():
            text = _pattern(word).sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([,.!?;:])", r"\1", text)
    return text.strip()
