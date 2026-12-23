"""The creator's brand voice: the prompt text for the crews, and checks on their output."""

import re

from app.schemas import BrandVoice, PostDraft

NO_VOICE = "No brand voice set: write in a friendly, clear, direct tone."

# How each non-English contentStyle is written, with two example lines for the model to match.
STYLE_GUIDES = {
    "hinglish": (
        "Hinglish: Hindi written in Roman letters, mixed with English words the way Indian "
        "creators write on Instagram",
        [
            "Aaj ka tip simple hai: roz 10 minute walk karo, fir dekho difference.",
            "Yeh mistake mat karna, warna progress ruk jayegi.",
        ],
    ),
    "tenglish": (
        "Tenglish: Telugu written in Roman letters, mixed with English words the way Indian "
        "creators write on Instagram",
        [
            "Ee roju tip chala simple: prathi roju 10 minutes walk cheyyandi.",
            "Ee mistake cheyyakandi, lekapothe results randu.",
        ],
    ),
    "hindi_script": (
        "Hindi in Devanagari script",
        [
            "आज की टिप बहुत आसान है: रोज़ 10 मिनट वॉक करो, फ़र्क़ खुद दिखेगा।",
            "यह गलती मत करना, वरना प्रोग्रेस रुक जाएगी।",
        ],
    ),
    "telugu_script": (
        "Telugu in Telugu script",
        [
            "ఈ రోజు టిప్ చాలా సింపుల్: ప్రతి రోజు 10 నిమిషాలు నడవండి.",
            "ఈ తప్పు చేయకండి, లేకపోతే రిజల్ట్స్ రావు.",
        ],
    ),
}


def has_voice(voice: BrandVoice | None) -> bool:
    return bool(voice and (voice.tone or voice.samplePhrases or voice.wordsToAvoid))


def style_brief(style: str) -> str:
    """The content-style rules for a prompt; empty for English, which needs none."""
    guide = STYLE_GUIDES.get(style)
    if guide is None:
        return ""
    description, examples = guide
    return (
        f"- Content style: write everything the creator will read or say in {description}. "
        "Example lines in this style: "
        + " / ".join(f'"{line}"' for line in examples)
        + ". Keep hashtags in English. Keep people's names, brand names and product terms "
        "exactly as given, and keep platform names and other field values like day and "
        "platform as they are."
    )


def voice_brief(voice: BrandVoice | None, style: bool = True) -> str:
    """Fills {voice} in the task descriptions: tone, phrases, avoided words, content style.

    style=False leaves the content style out (the weekly review stays in plain English).
    """
    brief = _voice_lines(voice)
    extra = style_brief(voice.contentStyle) if voice and style else ""
    return f"{brief}\n{extra}" if extra else brief


def _voice_lines(voice: BrandVoice | None) -> str:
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
