"""Stand-ins for the crews that make no model calls (USE_FAKE_CREW=true).

It returns a believable week built from the job's own niche, goal and platforms, after a
short delay split across the three steps, so screens can show queued -> each agent -> done
without spending quota.
"""

import re
import time

from app.crew import (
    PLAN_STEPS,
    REPURPOSE_STEPS,
    REVIEW_STEPS,
    TRANSCRIBE_STEPS,
    PlanRunner,
    RepurposeRunner,
    ReviewRunner,
    StepReporter,
    TranscribeRunner,
)
from app.review import PostStats, post_labels, post_stats
from app.schemas import (
    DAYS_PER_PLAN,
    BrandVoice,
    DraftSet,
    PlanInput,
    PostDraft,
    RepurposeInput,
    ReviewInput,
    Suggestion,
    TranscribeInput,
    WeeklyReview,
    WeekPlan,
)
from app.voice import has_voice, scrub

# (idea, hook, script) templates; {niche} and {goal} are filled from the job input.
_DAYS = [
    (
        "The 5-minute starter routine for {niche}",
        "You don't need an hour. You need five minutes.",
        "Here's the routine I'd give anyone starting out in {niche}. Three steps, five "
        "minutes, no excuses. Step one sets the tone, step two does the work, step three "
        "locks it in.",
    ),
    (
        "Behind the scenes: a real day in {niche}",
        "This is what it actually looks like. No filter.",
        "People see the highlight reel, so here's the messy middle. What went wrong today, "
        "what I fixed, and the one thing I'd do differently next time.",
    ),
    (
        "3 myths about {niche} that waste your time",
        "Myth number two is the one everyone believes.",
        "Myth one sounds smart but slows you down. Myth two is everywhere and simply wrong. "
        "Myth three is why most people quit. Here's what to do instead of each.",
    ),
    (
        "Before and after: one small change in {niche}",
        "One change. Two weeks. Here's the difference.",
        "Two weeks ago I changed one habit. Here's the before, here's the after, and here's "
        "exactly how you can copy it starting tomorrow.",
    ),
    (
        "Answering your top question about {niche}",
        "You asked this more than anything else, so here's the answer.",
        "The most common question in my comments this week. The short answer, the honest "
        "answer, and the mistake to avoid while you figure it out.",
    ),
    (
        "My go-to tools for {niche}",
        "Everything I actually use. Nothing sponsored.",
        "These are the tools I reach for every week, why each one earned its spot, and the "
        "cheap alternative if you're just getting started.",
    ),
    (
        "Weekly check-in: progress toward {goal}",
        "Here's where I'm at, and what's next.",
        "Honest update on my goal: {goal}. What worked this week, what didn't, and the one "
        "focus for next week. Tell me yours in the comments.",
    ),
]

_CTAS = [
    "Follow for a new idea every day this week.",
    "Save this so you can come back to it.",
    "Comment your biggest question below.",
    "Share this with someone who needs it.",
]


# Third thumbnail idea per post, cycled.
_THUMBNAIL_LINES = ["Save this", "Try it tonight", "Watch to the end", "Nobody tells you this"]


def _words(text: str, count: int) -> str:
    """The first few words, without trailing punctuation, for thumbnail text."""
    return " ".join(text.split()[:count]).rstrip(".,!?:;")


def _hashtags(niche: str) -> list[str]:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", niche.lower()) if len(w) > 3]
    tags = list(words[:3])
    if len(words) >= 2:
        tags.append("".join(words[:2]))
    return [*tags, "contentcreator", "dailytips"]


def fake_week(plan_input: PlanInput) -> WeekPlan:
    platforms = plan_input.platforms or ["tiktok"]
    tags = _hashtags(plan_input.niche)
    posts = []
    for day in range(1, DAYS_PER_PLAN + 1):
        idea, hook, script = (
            text.format(niche=plan_input.niche, goal=plan_input.goal) for text in _DAYS[day - 1]
        )
        platform = platforms[(day - 1) % len(platforms)]
        posts.append(
            PostDraft(
                day=day,
                platform=platform,
                idea=idea,
                hook=hook,
                script=script,
                call_to_action=_CTAS[(day - 1) % len(_CTAS)],
                caption=f"{idea}. Part of this week's plan toward: {plan_input.goal}.",
                hashtags=tags,
                thumbnail_ideas=[
                    _words(idea, 4),
                    _words(hook, 5),
                    _THUMBNAIL_LINES[(day - 1) % len(_THUMBNAIL_LINES)],
                ],
            )
        )
    return WeekPlan(posts=_voiced(posts, plan_input.voice))


def _voiced(posts: list[PostDraft], voice: BrandVoice | None) -> list[PostDraft]:
    """Makes the voice visible in fake posts: sample phrases open the hooks, the tone is
    noted in captions, and avoided words are removed everywhere."""
    if not has_voice(voice):
        return posts
    avoid = voice.wordsToAvoid
    result = []
    for i, post in enumerate(posts):
        hook = post.hook
        if voice.samplePhrases:
            hook = f"{voice.samplePhrases[i % len(voice.samplePhrases)]} {hook}"
        caption = f"{post.caption} (Tone: {voice.tone})" if voice.tone else post.caption
        thumbnails = list(post.thumbnail_ideas)
        if voice.samplePhrases and thumbnails:
            thumbnails[0] = f"{voice.samplePhrases[0]} {thumbnails[0]}"
        result.append(
            post.model_copy(
                update={
                    "idea": scrub(post.idea, avoid),
                    "hook": scrub(hook, avoid),
                    "script": scrub(post.script, avoid),
                    "call_to_action": scrub(post.call_to_action, avoid),
                    "caption": scrub(caption, avoid),
                    "hashtags": [t for t in post.hashtags if scrub(t.lstrip("#"), avoid)],
                    "thumbnail_ideas": [
                        cleaned for t in thumbnails if (cleaned := scrub(t, avoid).rstrip(".,!?:;"))
                    ],
                }
            )
        )
    return result


def make_fake_plan_runner(delay_seconds: float) -> PlanRunner:
    def run(plan_input: PlanInput, on_step: StepReporter = lambda _step: None) -> WeekPlan:
        for step in PLAN_STEPS:
            on_step(step)
            if delay_seconds > 0:
                time.sleep(delay_seconds / len(PLAN_STEPS))
        return fake_week(plan_input)

    return run


def _shorten(text: str, words: int) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + ("..." if len(parts) > words else "")


def fake_repurpose(job_input: RepurposeInput, text: str) -> DraftSet:
    """Cuts the source into `count` chunks of sentences, so drafts visibly come from it."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]
    if not sentences:
        sentences = [text.strip() or "Untitled source"]
    count = job_input.count
    platforms = job_input.platforms or ["tiktok"]
    tags = _hashtags(job_input.niche or "content")
    size = max(1, -(-len(sentences) // count))  # ceiling division
    posts = []
    for i in range(count):
        chunk = sentences[(i * size) % len(sentences) :][:size] or sentences[:size]
        first = chunk[0]
        posts.append(
            PostDraft(
                day=i + 1,
                platform=platforms[i % len(platforms)],
                idea=f"Takeaway {i + 1}: {_shorten(first, 8)}",
                hook=_shorten(first, 12),
                script=_shorten(" ".join(chunk), 120),
                call_to_action=_CTAS[i % len(_CTAS)],
                caption=f"From the full piece: {_shorten(first, 20)}",
                hashtags=tags,
                thumbnail_ideas=[
                    f"Takeaway {i + 1}",
                    _words(first, 4),
                    _THUMBNAIL_LINES[i % len(_THUMBNAIL_LINES)],
                ],
                sourceQuote=" ".join(first.split()[:25]),
            )
        )
    return DraftSet(posts=_voiced(posts, job_input.voice))


def make_fake_repurpose_runner(delay_seconds: float) -> RepurposeRunner:
    def run(
        job_input: RepurposeInput, text: str, on_step: StepReporter = lambda _step: None
    ) -> DraftSet:
        for step in REPURPOSE_STEPS:
            on_step(step)
            if delay_seconds > 0:
                time.sleep(delay_seconds / len(REPURPOSE_STEPS))
        return fake_repurpose(job_input, text)

    return run


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _figures(stats: PostStats) -> str:
    return ", ".join(
        [
            _count(stats.views, "view"),
            _count(stats.likes, "like"),
            _count(stats.comments, "comment"),
        ]
    )


def fake_review(review_input: ReviewInput) -> WeeklyReview:
    """A review written from the job's own logged numbers. Needs at least one logged post."""
    labels = post_labels(review_input)
    logged = [(label, post, stats) for label, post in labels.items() if (stats := post_stats(post))]
    if not logged:
        raise ValueError("fake_review needs at least one logged post")
    unlogged = [(label, post) for label, post in labels.items() if not post.logs]

    best = max(logged, key=lambda item: (item[2].engagement or -1, item[2].views))
    weakest = min(logged, key=lambda item: (item[2].views, item[2].engagement or -1))
    most_comments = max(logged, key=lambda item: item[2].comments)
    grew = [item for item in logged if item[2].views > item[2].first_views]

    total = {k: sum(getattr(item[2], k) for item in logged) for k in ("views", "likes", "comments")}
    count = sum(item[2].logs for item in logged)
    summary = (
        f"You logged {count} result{'s' if count != 1 else ''} across {len(logged)} "
        f"post{'s' if len(logged) != 1 else ''} this week: {total['views']:,} views, "
        f"{total['likes']:,} likes and {total['comments']:,} comments."
    )

    b_label, b_post, b_stats = best
    worked = [
        f'"{b_post.idea}" did best, with {b_stats.engagement_text} engagement '
        f"({_figures(b_stats)})."
    ]
    worked += [
        f'"{post.idea}" kept growing, from {stats.first_views:,} to {stats.views:,} views.'
        for _, post, stats in grew[:2]
    ]

    w_label, w_post, w_stats = weakest
    change = []
    if weakest is not best:
        change.append(f'"{w_post.idea}" reached only {w_stats.views:,} views.')
    if unlogged:
        names = ", ".join(f'"{post.idea}"' for _, post in unlogged[:3])
        change.append(f"{len(unlogged)} post(s) have no results logged yet: {names}.")
    if not change:
        change.append("Only one post has results, so there is nothing to compare it with yet.")

    suggestions = [
        Suggestion(
            title=f'Reuse the hook from "{b_post.idea}"',
            detail=f'Open two posts next week the way this one did: "{b_post.hook}"',
            post_ids=[b_label],
            evidence=f"{b_stats.engagement_text} engagement on {b_stats.views:,} views",
        ),
        Suggestion(
            title=f'Rework "{w_post.idea}"' if weakest is not best else "Post a part 2",
            detail=(
                "Test a sharper first line and a shorter script, then post it again."
                if weakest is not best
                else f'Follow up on "{b_post.idea}" while it is still getting views.'
            ),
            post_ids=[w_label],
            evidence=_figures(w_stats),
        ),
        Suggestion(
            title=f'Reply to the comments on "{most_comments[1].idea}"',
            detail="Answer the best question in a video reply; it is next week's easiest post.",
            post_ids=[most_comments[0]],
            evidence=_count(most_comments[2].comments, "comment"),
        ),
    ]
    if len(logged) > 1:
        suggestions.append(
            Suggestion(
                title=f'Make a part 2 of "{b_post.idea}"',
                detail="Your best post this week has an audience waiting for more.",
                post_ids=[b_label],
                evidence=f"{b_stats.likes:,} likes on {b_stats.views:,} views",
            )
        )
    if unlogged:
        suggestions.append(
            Suggestion(
                title="Log results for the rest of the week's posts",
                detail="The next review can only compare posts that have numbers.",
                post_ids=[label for label, _ in unlogged],
                evidence=f"{len(unlogged)} post(s) with 0 results logged",
            )
        )

    return _voiced_review(
        WeeklyReview(
            summary=summary,
            what_worked=worked,
            what_to_change=change,
            suggestions=suggestions[:5],
        ),
        review_input.voice,
    )


def _voiced_review(review: WeeklyReview, voice: BrandVoice | None) -> WeeklyReview:
    """The first sample phrase opens the summary; avoided words are removed everywhere."""
    if not has_voice(voice):
        return review
    avoid = voice.wordsToAvoid
    summary = review.summary
    if voice.samplePhrases:
        summary = f"{voice.samplePhrases[0]} {summary}"
    return WeeklyReview(
        summary=scrub(summary, avoid),
        what_worked=[scrub(p, avoid) for p in review.what_worked],
        what_to_change=[scrub(p, avoid) for p in review.what_to_change],
        suggestions=[
            s.model_copy(
                update={
                    "title": scrub(s.title, avoid),
                    "detail": scrub(s.detail, avoid),
                    "evidence": scrub(s.evidence, avoid),
                }
            )
            for s in review.suggestions
        ],
    )


def make_fake_review_runner(delay_seconds: float) -> ReviewRunner:
    def run(review_input: ReviewInput, on_step: StepReporter = lambda _step: None) -> WeeklyReview:
        for step in REVIEW_STEPS:
            on_step(step)
            if delay_seconds > 0:
                time.sleep(delay_seconds / len(REVIEW_STEPS))
        return fake_review(review_input)

    return run


# A short sample per style, so screens can show what each style looks like.
_SAMPLE_TRANSCRIPTS = {
    "roman": (
        "Namaste dosto, aaj main aapko ek simple tip bataunga. Roz subah ten minute walk karo "
        "aur dekho kya change aata hai."
    ),
    "native": (
        "नमस्ते दोस्तों, आज मैं आपको एक आसान टिप बताऊँगा। रोज़ सुबह दस मिनट वॉक करो और देखो क्या बदलता है।"
    ),
    "english": (
        "Hi everyone, today I'll share one simple tip. Walk for ten minutes every morning "
        "and see what changes."
    ),
}


def make_fake_transcribe_runner(delay_seconds: float) -> TranscribeRunner:
    def run(
        job_input: TranscribeInput,
        audio: bytes,
        mime: str,
        on_step: StepReporter = lambda _step: None,
    ) -> str:
        for step in TRANSCRIBE_STEPS:
            on_step(step)
            if delay_seconds > 0:
                time.sleep(delay_seconds / len(TRANSCRIBE_STEPS))
        return _SAMPLE_TRANSCRIPTS[job_input.style]

    return run
