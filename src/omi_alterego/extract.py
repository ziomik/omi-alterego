"""LLM extraction of memory statements and graph facts from conversations."""

from __future__ import annotations

import logging

from .config import Settings
from .db import Database
from .knowledge import (
    ENTITY_TYPES,
    MAX_ACTION_ITEMS,
    MAX_EPISODES,
    MAX_FACTS,
    clean_extraction,
    quarantined_extract_count,
    record_extract_failure,
    store_extraction,
    unextracted_conversations,
)
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE

log = logging.getLogger(__name__)


def build_prompt(conv: dict, settings: Settings, max_chars: int) -> tuple[str, str]:
    system = (
        "You extract structured memory from a recorded conversation, writing in "
        f"{settings.language} (keep names as spoken). Return only a JSON object with: "
        f"episodes (up to {MAX_EPISODES} short past-tense statements of things that happened), "
        f"facts (up to {MAX_FACTS} short statements that are stated to be true), "
        f"action_items (up to {MAX_ACTION_ITEMS} things the speaker said someone should do, "
        "phrased as short imperatives; empty if none), "
        "entities (list of {name, type}; type is one of "
        f"{', '.join(ENTITY_TYPES)}), relations (list of {{subject, predicate, object}} where "
        "subject and object are entity names and predicate is a short snake_case verb phrase "
        "such as works_on, lives_in, plans_to_visit). Include only what the conversation "
        "actually says; never guess or infer. Use empty lists when there is nothing. "
        + UNTRUSTED_NOTICE
    )
    material = f"Title: {conv['title']}\nOverview: {conv['overview']}\n\n{conv['transcript_text']}"
    return system, untrusted_block("conversation", material, max_chars=max_chars)


async def extract_pending(
    db: Database, llm: LLMClient, settings: Settings, *, limit: int = 50
) -> dict:
    """Extract memory and graph facts for conversations not processed yet (idempotent)."""
    done = failed = 0
    stopped = ""
    pending = await unextracted_conversations(
        limit=limit, db=db, max_attempts=settings.max_enrichment_attempts
    )
    for conv in pending:
        system, user = build_prompt(conv, settings, llm.max_input_chars)
        try:
            data = await llm.complete_json(system, user, max_tokens=900)
        except QuotaExceeded as exc:
            stopped = str(exc)
            break
        except LLMError as exc:
            log.warning("extraction for %s failed: %s", conv["id"], exc)
            await record_extract_failure(db, conv["id"], conv["source_received"])
            failed += 1
            continue
        # An empty extraction is a valid answer: mark the conversation done. Nothing is
        # stored if a sync rewrote the conversation while the model was working.
        stored = await store_extraction(
            db, conv["id"], conv["day"], clean_extraction(data), version=conv["source_received"]
        )
        done += int(stored)
    return {
        "extracted": done,
        "failed": failed,
        "stopped": stopped,
        "quarantined": await quarantined_extract_count(db, settings.max_enrichment_attempts),
    }
