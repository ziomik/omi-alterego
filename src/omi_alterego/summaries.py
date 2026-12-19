"""Daily summaries generated from a day's conversations."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from .config import Settings
from .db import Database
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE
from .textsafe import strip_controls

log = logging.getLogger(__name__)

MAX_ITEMS = 10
MAX_ITEM_CHARS = 500


def _clean_list(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    items = []
    for item in raw:
        if isinstance(item, (str, int, float)) and not isinstance(item, bool):
            text = strip_controls(" ".join(str(item).split()))[:MAX_ITEM_CHARS].strip()
            if text:
                items.append(text)
        if len(items) >= MAX_ITEMS:
            break
    return items


def clean_summary(data: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the model's JSON. Returns None if it has nothing usable."""
    headline = strip_controls(" ".join(str(data.get("headline") or "").split()))[:300].strip()
    overview = strip_controls(str(data.get("overview") or ""), keep_newlines=True)[:5000].strip()
    if not headline and not overview:
        return None
    return {
        "headline": headline,
        "overview": overview,
        "highlights": _clean_list(data.get("highlights")),
        "action_items": _clean_list(data.get("action_items")),
    }


def source_hash(conversations: list[dict[str, Any]]) -> str:
    """Identifies exactly which conversation versions a summary was built from."""
    h = hashlib.sha256()
    for c in conversations:
        h.update(f"{c['id']}:{c['source_received']!r};".encode())
    return h.hexdigest()


def build_prompt(conversations: list[dict], settings: Settings, max_chars: int) -> tuple[str, str]:
    system = (
        "You write a short daily recap of someone's recorded conversations, in "
        f"{settings.language}. "
        "Return only a JSON object with: headline (one short line), overview (2-4 sentences), "
        "highlights (list of up to 5 short strings), action_items (list of concrete follow-ups "
        "that were actually mentioned; empty if none). Do not invent anything. " + UNTRUSTED_NOTICE
    )
    lines = []
    for i, c in enumerate(conversations, 1):
        title = c["title"] or "(untitled)"
        lines.append(f"{i}. [{c['category'] or 'other'}] {title}: {c['overview']}")
    return system, untrusted_block("conversations", "\n".join(lines), max_chars=max_chars)


async def summarize_day(
    db: Database, llm: LLMClient, settings: Settings, day: str, *, force: bool = False
) -> str:
    """Generate (or refresh) the summary of ``day``. Returns a status word.

    ``no-conversations`` | ``unchanged`` | ``generated`` | ``failed`` | ``quota``.
    Idempotent: the call is skipped when the day's conversations did not change.
    """
    conversations = await db.conversations_for_day(day)
    if not conversations:
        return "no-conversations"
    digest = source_hash(conversations)
    existing = await db.get_summary(day)
    if existing and existing["source_hash"] == digest and not force:
        return "unchanged"
    system, user = build_prompt(conversations, settings, llm.max_input_chars)
    try:
        data = await llm.complete_json(system, user, max_tokens=700)
    except QuotaExceeded:
        return "quota"
    except LLMError as exc:
        log.warning("summary for %s failed: %s", day, exc)
        return "failed"
    summary = clean_summary(data)
    if summary is None:
        log.warning("summary for %s: the model returned nothing usable", day)
        return "failed"
    await db.save_summary(day, summary, len(conversations), digest)
    return "generated"
