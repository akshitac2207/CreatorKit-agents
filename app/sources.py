"""Turning an uploaded transcript or blog file into plain text for the Repurposer."""

import re

MAX_SOURCE_CHARS = 50_000
SUBTITLE_EXTENSIONS = (".srt", ".vtt")

_TIMING = re.compile(r"^\s*(\d+:)?\d{1,2}:\d{2}[.,]\d{1,3}\s*-->")
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_VTT_HEADERS = ("WEBVTT", "NOTE", "STYLE", "REGION")


def decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def strip_subtitles(text: str) -> str:
    """Keep only the spoken lines of an SRT or WebVTT file.

    Drops headers, cue numbers or ids, timings and styling tags, and repeated lines from
    rolling auto-captions.
    """
    lines: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        rows = [row.strip() for row in block.strip().split("\n")]
        if not rows or not rows[0]:
            continue
        timing = next((i for i, row in enumerate(rows) if _TIMING.match(row)), None)
        if timing is None:
            if rows[0].startswith(_VTT_HEADERS):
                continue
            spoken = rows
        else:
            spoken = rows[timing + 1 :]
        for row in spoken:
            row = _TAGS.sub("", row).strip()
            if row and (not lines or lines[-1] != row):
                lines.append(row)
    return " ".join(lines)


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def source_text(raw: bytes, file_name: str) -> str:
    text = decode(raw)
    if file_name.lower().endswith(SUBTITLE_EXTENSIONS):
        text = strip_subtitles(text)
    return normalise(text)
