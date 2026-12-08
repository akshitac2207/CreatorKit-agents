from app.sources import source_text, strip_subtitles

SRT = """1
00:00:01,000 --> 00:00:03,500
<i>Welcome back</i> to the channel.

2
00:00:03,500 --> 00:00:06,000
Today: three warm-ups
you can do anywhere.

3
00:00:06,000 --> 00:00:08,000
you can do anywhere.
"""

VTT = """WEBVTT
Kind: captions

NOTE made by the auto-captioner

intro
00:00:01.000 --> 00:00:03.000 align:start
{\\an8}Stretch first.

00:01:03.000 --> 00:01:05.000
Then <c.yellow>move</c>.
"""


def test_srt_keeps_only_spoken_lines_without_repeats():
    assert strip_subtitles(SRT) == (
        "Welcome back to the channel. Today: three warm-ups you can do anywhere."
    )


def test_vtt_drops_header_notes_cue_ids_and_styling():
    assert strip_subtitles(VTT) == "Stretch first. Then move."


def test_source_text_decodes_bom_and_crlf_and_only_strips_subtitle_files():
    raw = "﻿Line one.\r\n\r\n\r\n\r\nLine two.  \r\n".encode()
    assert source_text(raw, "post.md") == "Line one.\n\nLine two."
    assert source_text(SRT.encode("utf-16"), "talk.SRT").startswith("Welcome back")


def test_plain_text_with_arrows_is_left_alone():
    text = "Step 1 --> step 2.\n\n00:10 is the time."
    assert source_text(text.encode(), "notes.txt") == text
