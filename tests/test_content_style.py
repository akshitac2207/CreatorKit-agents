from collections import defaultdict

import pytest

import app.crew as crew_module
from app.crew import build_llm, build_plan_crew, build_repurpose_crew
from app.schemas import BrandVoice, PlanInput, RepurposeInput
from app.voice import NO_VOICE, STYLE_GUIDES, style_brief, voice_brief

STYLES = sorted(STYLE_GUIDES)
LLM = build_llm("gemini/gemini-3.8-flash", "test-key", 16000)


def rendered(task, **inputs):
    """A task description with its {placeholders} filled in, as the crew does at kickoff."""
    return task.description.format_map(defaultdict(str, **inputs))


def test_english_and_unknown_styles_add_nothing():
    assert voice_brief(BrandVoice(contentStyle="english")) == NO_VOICE
    assert voice_brief(BrandVoice(tone="warm", contentStyle="mystery")) == "- Tone: warm"
    assert style_brief("english") == ""


@pytest.mark.parametrize("style", STYLES)
def test_each_style_adds_a_rule_and_two_example_lines(style):
    brief = voice_brief(BrandVoice(contentStyle=style))

    description, examples = STYLE_GUIDES[style]
    assert len(examples) == 2
    assert description in brief
    assert all(f'"{line}"' in brief for line in examples)
    assert "Keep hashtags in English" in brief
    assert "names, brand names and product terms exactly as given" in brief
    assert brief.startswith(NO_VOICE)


def test_roman_styles_are_plain_letters_and_script_styles_use_their_script():
    for style in ("hinglish", "tenglish"):
        assert all(c.isascii() for line in STYLE_GUIDES[style][1] for c in line)
    hindi = "".join(STYLE_GUIDES["hindi_script"][1])
    telugu = "".join(STYLE_GUIDES["telugu_script"][1])
    assert any("ऀ" <= c <= "ॿ" for c in hindi)
    assert not any(c.isascii() and c.isalpha() for c in hindi)
    assert any("ఀ" <= c <= "౿" for c in telugu)
    assert not any(c.isascii() and c.isalpha() for c in telugu)


def test_the_style_comes_after_the_tone_and_can_be_left_out():
    voice = BrandVoice(tone="warm", contentStyle="hinglish")

    assert voice_brief(voice).startswith("- Tone: warm\n- Content style:")
    assert voice_brief(voice, style=False) == "- Tone: warm"


@pytest.mark.parametrize("style", STYLES)
def test_every_plan_prompt_carries_the_style_and_its_examples(style):
    voice = voice_brief(BrandVoice(contentStyle=style))
    ideas, scripts, captions = build_plan_crew(LLM).tasks  # Trend-scout, Script-writer, Caption

    for task in (ideas, scripts, captions):
        prompt = rendered(task, voice=voice)
        assert STYLE_GUIDES[style][0] in prompt
        assert STYLE_GUIDES[style][1][0] in prompt and STYLE_GUIDES[style][1][1] in prompt
        assert "Keep hashtags in English" in prompt


@pytest.mark.parametrize("style", STYLES)
def test_every_repurpose_prompt_carries_the_style_and_its_examples(style):
    voice = voice_brief(BrandVoice(contentStyle=style))

    for task in build_repurpose_crew(LLM).tasks:  # Repurposer, Caption agent
        prompt = rendered(task, voice=voice)
        assert STYLE_GUIDES[style][0] in prompt
        assert STYLE_GUIDES[style][1][0] in prompt and STYLE_GUIDES[style][1][1] in prompt


def test_the_plan_runner_sends_the_creators_style_to_the_crew(monkeypatch):
    seen = {}

    class FakeCrew:
        def kickoff(self, inputs):
            seen.update(inputs)
            raise RuntimeError("stop here")

    monkeypatch.setattr(crew_module, "build_plan_crew", lambda *a, **k: FakeCrew())
    run = crew_module.make_plan_runner("gemini/gemini-3.8-flash", "k", 1000)
    plan_input = PlanInput(niche="Fitness", goal="Grow", voice=BrandVoice(contentStyle="tenglish"))

    with pytest.raises(RuntimeError):
        run(plan_input, lambda _s: None)

    assert STYLE_GUIDES["tenglish"][1][0] in seen["voice"]


def test_the_repurpose_runner_sends_the_creators_style_to_the_crew(monkeypatch):
    seen = {}

    class FakeCrew:
        def kickoff(self, inputs):
            seen.update(inputs)
            raise RuntimeError("stop here")

    monkeypatch.setattr(crew_module, "build_repurpose_crew", lambda *a, **k: FakeCrew())
    run = crew_module.make_repurpose_runner("gemini/gemini-3.8-flash", "k", 1000)
    job_input = RepurposeInput(text="Some source text.", voice=BrandVoice(contentStyle="hinglish"))

    with pytest.raises(RuntimeError):
        run(job_input, "Some source text.", lambda _s: None)

    assert STYLE_GUIDES["hinglish"][1][0] in seen["voice"]
