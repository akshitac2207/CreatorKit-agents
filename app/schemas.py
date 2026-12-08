"""Shapes passed between the jobs collection and the crew."""

from pydantic import BaseModel, Field, field_validator

DAYS_PER_PLAN = 7


class PlanInput(BaseModel):
    """jobs.input for a plan job, as written by POST /jobs in api/."""

    niche: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    platforms: list[str] = Field(default_factory=list)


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
