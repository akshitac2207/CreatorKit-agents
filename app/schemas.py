"""Shapes passed between the jobs collection and the crew."""

from pydantic import BaseModel, Field, field_validator, model_validator

DAYS_PER_PLAN = 7
THUMBNAIL_IDEAS_PER_POST = 3
MAX_THUMBNAIL_CHARS = 60
MIN_REPURPOSE_POSTS = 3
MAX_REPURPOSE_POSTS = 10


class BrandVoice(BaseModel):
    """jobs.input.voice, snapshotted by api/ from the user's brandVoices document."""

    tone: str = ""
    samplePhrases: list[str] = Field(default_factory=list)  # noqa: N815 - api/ field name
    wordsToAvoid: list[str] = Field(default_factory=list)  # noqa: N815 - api/ field name


class PlanInput(BaseModel):
    """jobs.input for a plan job, as written by POST /jobs in api/."""

    niche: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    platforms: list[str] = Field(default_factory=list)
    voice: BrandVoice | None = None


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


class Cut(BaseModel):
    day: int = Field(description="Posting order, 1 to the number of posts")
    idea: str = Field(description="One-line title for the post")
    source_quote: str = Field(description="Short excerpt copied from the source, under 30 words")
    platform: str = Field(description="Best platform for this post, from the creator's list")
    hook: str = Field(description="Opening line that stops the scroll, under 15 words")
    script: str = Field(description="Short-form video script, 30-60 seconds when read aloud")
    call_to_action: str = Field(description="One closing call to action")


class CutList(BaseModel):
    cuts: list[Cut]
