"""The weekly review's deterministic parts: per-post stats, the brief the Reviewer reads,
and the check that every suggestion is tied to real posts and numbers."""

import re
from dataclasses import dataclass

from app.schemas import MIN_SUGGESTIONS, ReviewInput, ReviewPost, Suggestion, WeeklyReview

NEEDS_LOGS_MESSAGE = (
    "Log some results first: open a posted entry on your calendar, add its views, likes "
    "and comments, then review your week again."
)


class ReviewCheckFailed(ValueError):
    """The Reviewer's answer wasn't tied to the creator's posts and numbers."""


@dataclass(frozen=True)
class PostStats:
    views: int
    likes: int
    comments: int
    logs: int
    first_views: int
    engagement: float | None  # (likes + comments) / views, in percent

    @property
    def engagement_text(self) -> str:
        return "n/a" if self.engagement is None else f"{self.engagement:.1f}%"


def post_stats(post: ReviewPost) -> PostStats | None:
    """Numbers from the post's latest log in the window; None when it has none."""
    if not post.logs:
        return None
    latest = max(post.logs, key=lambda log: log.loggedAt)
    first = min(post.logs, key=lambda log: log.loggedAt)
    engagement = (
        round((latest.likes + latest.comments) / latest.views * 100, 1) if latest.views else None
    )
    return PostStats(
        views=latest.views,
        likes=latest.likes,
        comments=latest.comments,
        logs=len(post.logs),
        first_views=first.views,
        engagement=engagement,
    )


def has_logs(review_input: ReviewInput) -> bool:
    return any(post.logs for post in review_input.posts)


def post_labels(review_input: ReviewInput) -> dict[str, ReviewPost]:
    """Short labels (P1, P2, ...) the Reviewer uses to point at posts."""
    return {f"P{i}": post for i, post in enumerate(review_input.posts, 1)}


def _day(value) -> str:
    return value.strftime("%a %d %b")


def review_brief(review_input: ReviewInput) -> str:
    """Fills {posts} in the review task: every post with its logs and stats."""
    blocks = []
    for label, post in post_labels(review_input).items():
        lines = [f'{label}: "{post.idea}" (status: {post.status or "unknown"})']
        if post.hook:
            lines.append(f"  Hook: {post.hook}")
        if post.scheduledAt:
            lines.append(f"  Scheduled: {_day(post.scheduledAt)}")
        stats = post_stats(post)
        if stats is None:
            lines.append("  No results logged this week.")
        else:
            for log in post.logs:
                note = f" | note: {log.notes}" if log.notes else ""
                lines.append(
                    f"  Logged {_day(log.loggedAt)}: {log.views:,} views, {log.likes:,} likes, "
                    f"{log.comments:,} comments{note}"
                )
            lines.append(
                f"  Latest: {stats.views:,} views, {stats.likes:,} likes, {stats.comments:,} "
                f"comments, engagement {stats.engagement_text}"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _resolve(post_id: str, labels: dict[str, ReviewPost]) -> ReviewPost | None:
    key = post_id.strip()
    if key.upper() in labels:
        return labels[key.upper()]
    return next((p for p in labels.values() if p.postId == key), None)


def check_review(review: WeeklyReview, review_input: ReviewInput) -> WeeklyReview:
    """Keeps suggestions that name real posts and cite numbers; post_ids become real ids.

    Raises ReviewCheckFailed when fewer than 3 survive, so no untied advice is shown.
    """
    labels = post_labels(review_input)
    kept: list[Suggestion] = []
    for suggestion in review.suggestions:
        ids = []
        for raw in suggestion.post_ids:
            post = _resolve(raw, labels)
            if post and post.postId not in ids:
                ids.append(post.postId)
        if ids and re.search(r"\d", suggestion.evidence):
            kept.append(suggestion.model_copy(update={"post_ids": ids}))
    if len(kept) < MIN_SUGGESTIONS:
        raise ReviewCheckFailed(
            "The Reviewer didn't tie its suggestions to your posts and numbers. Try again."
        )
    return review.model_copy(update={"suggestions": kept})


def review_result(review: WeeklyReview, review_input: ReviewInput, window: dict) -> dict:
    """jobs.result for a finished review."""
    ideas = {post.postId: post.idea for post in review_input.posts}
    posts = []
    for post in review_input.posts:
        stats = post_stats(post)
        posts.append(
            {
                "postId": post.postId,
                "idea": post.idea,
                "logs": stats.logs if stats else 0,
                "latest": (
                    {"views": stats.views, "likes": stats.likes, "comments": stats.comments}
                    if stats
                    else None
                ),
                "engagement": stats.engagement if stats else None,
            }
        )
    return {
        "needsLogs": False,
        "window": window,
        "review": {
            "summary": review.summary,
            "what_worked": review.what_worked,
            "what_to_change": review.what_to_change,
            "suggestions": [
                {
                    **s.model_dump(),
                    "posts": [{"postId": pid, "idea": ideas[pid]} for pid in s.post_ids],
                }
                for s in review.suggestions
            ],
        },
        "posts": posts,
    }
