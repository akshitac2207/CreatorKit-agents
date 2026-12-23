"""Shapes passed between the jobs collection and the crew."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DAYS_PER_PLAN = 7
THUMBNAIL_IDEAS_PER_POST = 3
MAX_THUMBNAIL_CHARS = 60
MIN_REPURPOSE_POSTS = 3
MAX_REPURPOSE_POSTS = 10
MIN_SUGGESTIONS = 3
MAX_SUGGESTIONS = 5
MAX_REVIEW_POINTS = 4


class BrandVoice(BaseModel):
    """jobs.input.voice, snapshotted by api/ from the user's brandVoices document."""

    tone: str = ""
    samplePhrases: list[str] = Field(default_factory=list)  # noqa: N815 - api/ field name
    wordsToAvoid: list[str] = Field(default_factory=list)  # noqa: N815 - api/ field name
    # english, hinglish, tenglish, hindi_script or telugu_script (see voice.py)
    contentStyle: str = "english"  # noqa: N815 - api/ field name


class PlanInput(BaseModel):
    """jobs.input for a plan job, as written by POST /jobs in api/."""

    niche: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    platforms: list[str] = Field(default_factory=list)
    voice: BrandVoice | None = None
    # Not sent by api/: the worker fills this with the user's recent post ideas.
    previous_ideas: list[str] = Field(default_factory=list)


class Idea(BaseModel):
    day: int = Field(description="Day of the week, 1-7")
    title: str = Field(description="One-line post idea")
    angle: str = Field(description="Why this works for the niche and goal right now")
    platform: str = Field(description="Best platform for this idea, from the creator's list")


class IdeaList(BaseModel):
    ideas: list[Idea]


class Script(BaseModel):
    day: int
    hook: str = Field(description="Opening line that stops the scroll, under 15 words")
    script: str = Field(description="Short-form video script, 30-60 seconds when read aloud")
    call_to_action: str = Field(description="One closing call to action")


class ScriptList(BaseModel):
    scripts: list[Script]


class PostDraft(BaseModel):
    day: int
    platform: str
    idea: str
    hook: str
    script: str
    call_to_action: str
    caption: str
    hashtags: list[str]
    thumbnail_ideas: list[str] = Field(
        default_factory=list,
        description="3 short thumbnail text ideas, 2-6 words each, in the brand voice",
    )
    # Repurpose posts only: the words of the source this post is built on (at most 25).
    sourceQuote: str | None = Field(  # noqa: N815 - name in result.posts, like api/ fields
        default=None, description="Leave empty: the service fills this in from the source"
    )

    @field_validator("thumbnail_ideas")
    @classmethod
    def tidy_thumbnail_ideas(cls, ideas: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idea in ideas:
            idea = " ".join(idea.split())[:MAX_THUMBNAIL_CHARS].strip()
            if idea and idea.lower() not in {c.lower() for c in cleaned}:
                cleaned.append(idea)
        return cleaned[:THUMBNAIL_IDEAS_PER_POST]

    @field_validator("hashtags")
    @classmethod
    def normalise_hashtags(cls, tags: list[str]) -> list[str]:
        cleaned = []
        for tag in tags:
            tag = tag.strip().lstrip("#").replace(" ", "")
            if tag and tag.lower() not in {t.lower() for t in cleaned}:
                cleaned.append(tag)
        return [f"#{t}" for t in cleaned]


class WeekPlan(BaseModel):
    posts: list[PostDraft]


class DraftSet(BaseModel):
    """Posts cut from one source by the repurpose crew; day is the posting order."""

    posts: list[PostDraft]
    # Why there are fewer posts than requested, when the source was too thin.
    note: str = Field(default="", description="Leave empty: the service fills this in")


class SourceRef(BaseModel):
    key: str = Field(min_length=1)
    fileName: str = ""  # noqa: N815 - field name as api/ writes it
    size: int = 0


class RepurposeInput(BaseModel):
    """jobs.input for a repurpose job: pasted text or an uploaded file, plus the profile."""

    count: int = Field(default=5, ge=MIN_REPURPOSE_POSTS, le=MAX_REPURPOSE_POSTS)
    niche: str = ""
    goal: str = ""
    platforms: list[str] = Field(default_factory=list)
    text: str | None = None
    source: SourceRef | None = None
    voice: BrandVoice | None = None

    @model_validator(mode="after")
    def one_source(self) -> "RepurposeInput":
        if (self.text is None) == (self.source is None):
            raise ValueError("needs either text or source")
        return self


class TranscribeInput(BaseModel):
    """jobs.input for a transcribe job, as written by POST /voice/transcribe in api/."""

    audioKey: str = Field(min_length=1)  # noqa: N815 - api/ field name
    style: Literal["roman", "native", "english"]


class Cut(BaseModel):
    day: int = Field(description="Posting order, 1 to the number of posts")
    idea: str = Field(description="One-line title for the post")
    source_quote: str = Field(
        description="Words copied exactly from the source, at most 25 words, never reworded"
    )
    platform: str = Field(description="Best platform for this post, from the creator's list")
    hook: str = Field(description="Opening line that stops the scroll, under 15 words")
    script: str = Field(description="Short-form video script, 30-60 seconds when read aloud")
    call_to_action: str = Field(description="One closing call to action")


class CutList(BaseModel):
    cuts: list[Cut]
    note: str = Field(
        default="",
        description="If fewer cuts than requested, one sentence on why the source is too thin",
    )


class ReviewLog(BaseModel):
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    notes: str | None = None
    loggedAt: datetime  # noqa: N815 - api/ field name


class ReviewPost(BaseModel):
    postId: str = Field(min_length=1)  # noqa: N815 - api/ field name
    idea: str = ""
    hook: str = ""
    caption: str = ""
    status: str = ""
    scheduledAt: datetime | None = None  # noqa: N815 - api/ field name
    logs: list[ReviewLog] = Field(default_factory=list)  # oldest first


class ReviewWindow(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    start: datetime = Field(alias="from")
    end: datetime = Field(alias="to")


class ReviewInput(BaseModel):
    """jobs.input for a review job: the last 7 days of posts and analytics logs."""

    window: ReviewWindow
    niche: str = ""
    goal: str = ""
    platforms: list[str] = Field(default_factory=list)
    posts: list[ReviewPost] = Field(default_factory=list)
    voice: BrandVoice | None = None


def _points(items: list[str], most: int) -> list[str]:
    points = [" ".join(i.split()) for i in items if i and i.strip()]
    if not points:
        raise ValueError("needs at least one point")
    return points[:most]


class Suggestion(BaseModel):
    title: str = Field(description="Short, concrete action for next week, under 12 words")
    detail: str = Field(description="One or two sentences on what to do and why")
    post_ids: list[str] = Field(
        description='Labels of the posts this is based on, e.g. ["P2"]; at least one'
    )
    evidence: str = Field(
        description='The exact numbers from the logs behind it, e.g. "1,200 views, 85 likes"'
    )


class WeeklyReview(BaseModel):
    summary: str = Field(description="1-3 sentences on how the week went, with numbers")
    what_worked: list[str] = Field(description="1-4 points, each naming a post and its numbers")
    what_to_change: list[str] = Field(description="1-4 points, each naming a post and its numbers")
    suggestions: list[Suggestion] = Field(
        description=f"{MIN_SUGGESTIONS}-{MAX_SUGGESTIONS} concrete suggestions for next week"
    )

    @field_validator("what_worked", "what_to_change")
    @classmethod
    def tidy_points(cls, items: list[str]) -> list[str]:
        return _points(items, MAX_REVIEW_POINTS)

    @field_validator("suggestions")
    @classmethod
    def three_to_five(cls, items: list[Suggestion]) -> list[Suggestion]:
        if len(items) < MIN_SUGGESTIONS:
            raise ValueError(f"needs at least {MIN_SUGGESTIONS} suggestions")
        return items[:MAX_SUGGESTIONS]


# Reel analysis (step 7). Each signal Instagram has said it ranks on gets its own score and
# reason; the Reach Score is their weighted average, worked out in code (app/reel.py).
REACH_SIGNALS = ("watch_time", "sends_per_reach", "likes_per_reach")


class VideoRef(BaseModel):
    """jobs.input.video, snapshotted by api/ from the user's videos document."""

    key: str = Field(min_length=1)
    contentType: str = "video/mp4"  # noqa: N815 - api/ field name
    durationSeconds: float | None = None  # noqa: N815 - api/ field name
    sizeBytes: int | None = None  # noqa: N815 - api/ field name


class AnalyzeInput(BaseModel):
    """jobs.input for an analyze job, as written by POST /jobs in api/."""

    videoId: str = Field(min_length=1)  # noqa: N815 - api/ field name
    video: VideoRef
    niche: str = ""
    goal: str = ""
    caption: str = ""
    voice: BrandVoice | None = None


class SignalScore(BaseModel):
    signal: str = Field(description=f"One of: {', '.join(REACH_SIGNALS)}")
    score: int = Field(ge=0, le=100, description="0-100; 50 is an average reel in this niche")
    reason: str = Field(
        min_length=1,
        description="What in this video drives the score, naming moments with timestamps (0:03)",
    )
    fix: str = Field(min_length=1, description="One concrete change that would raise it")


class ReelAnalysis(BaseModel):
    summary: str = Field(description="1-2 sentences on what the reel is and how it lands")
    hook: str = Field(
        description="What happens in the first 3 seconds and whether it stops a scroll"
    )
    signals: list[SignalScore] = Field(description="Exactly one score per signal")

    @field_validator("signals")
    @classmethod
    def one_per_signal(cls, items: list[SignalScore]) -> list[SignalScore]:
        by_signal: dict[str, SignalScore] = {}
        for item in items:
            name = item.signal.strip().lower().replace(" ", "_").replace("-", "_")
            if name in REACH_SIGNALS and name not in by_signal:
                by_signal[name] = item.model_copy(update={"signal": name})
        missing = [s for s in REACH_SIGNALS if s not in by_signal]
        if missing:
            raise ValueError(f"missing a score for: {', '.join(missing)}")
        return [by_signal[s] for s in REACH_SIGNALS]
