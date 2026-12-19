"""LLM tags for conversations, and a tag cloud."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .config import Settings
from .db import Database
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE

log = logging.getLogger(__name__)

_TAG_OK = re.compile(r"^[^\W_][\w .'+&/-]{0,38}[\w]$|^[^\W_]$", re.UNICODE)


def clean_tags(raw: object, limit: int) -> list[str]:
    """Validate what the model returned: strings only, short, lowercase, unique, capped."""
    if not isinstance(raw, list):
        return []
    tags: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        tag = re.sub(r"\s+", " ", item.strip().lstrip("#")).lower()
        if tag and _TAG_OK.match(tag) and tag not in tags:
            tags.append(tag)
        if len(tags) >= limit:
            break
    return tags


def build_prompt(conv: dict, settings: Settings, max_chars: int) -> tuple[str, str]:
    system = (
        f"You label recorded conversations with short topic tags in {settings.language}. "
        'Return only a JSON object: {"tags": [..]} with 2 to '
        f"{settings.max_tags_per_conversation} lowercase tags of one to three words each, "
        "more specific than a generic category. " + UNTRUSTED_NOTICE
    )
    material = f"Title: {conv['title']}\nOverview: {conv['overview']}\n\n{conv['transcript_text']}"
    return system, untrusted_block("conversation", material, max_chars=max_chars)


async def tag_pending(db: Database, llm: LLMClient, settings: Settings, *, limit: int = 50) -> dict:
    """Tag conversations that have no tags yet. Stops cleanly when the budget runs out.

    A conversation that fails ``max_enrichment_attempts`` times is set aside (see
    ``omi-alterego tag --retry-failed``) so one bad row cannot eat the daily budget forever.
    """
    done = skipped = 0
    stopped = ""
    pending = await db.untagged_conversations(
        limit, max_attempts=settings.max_enrichment_attempts
    )
    for conv in pending:
        system, user = build_prompt(conv, settings, llm.max_input_chars)
        try:
            data = await llm.complete_json(system, user, max_tokens=200)
        except QuotaExceeded as exc:
            stopped = str(exc)
            break
        except LLMError as exc:
            log.warning("tagging %s failed: %s", conv["id"], exc)
            await db.record_tag_failure(conv["id"], conv["source_received"])
            skipped += 1
            continue
        # An empty list is a valid answer ("nothing to tag"): mark it done, don't retry forever.
        tags = clean_tags(data.get("tags"), settings.max_tags_per_conversation)
        # Only stored if the conversation was not rewritten by a sync while we waited.
        if await db.set_tags(conv["id"], tags, version=conv["source_received"]):
            done += 1
    return {
        "tagged": done,
        "failed": skipped,
        "stopped": stopped,
        "quarantined": await db.quarantined_tag_count(settings.max_enrichment_attempts),
    }


async def tag_cloud(
    db: Database,
    settings: Settings,
    *,
    days: int = 30,
    today: datetime | None = None,
    salience: dict[str, float] | None = None,
) -> list[dict]:
    """Tags of the last ``days`` days ranked by ``frequency + 0.5 * salience``.

    ``salience`` (tag -> weight) is optional; the knowledge graph supplies it once available.
    """
    now = today or datetime.now(timezone.utc)
    local_now = now.astimezone(ZoneInfo(settings.timezone))
    since = (local_now - timedelta(days=days)).strftime("%Y-%m-%d")
    salience = salience or {}
    rows = []
    for tag, count in await db.tag_counts(since):
        weight = float(salience.get(tag, 0.0))
        rows.append({"tag": tag, "count": count, "score": count + 0.5 * weight})
    rows.sort(key=lambda r: (-r["score"], r["tag"]))
    return rows
