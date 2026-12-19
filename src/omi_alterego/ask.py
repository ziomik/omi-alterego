"""Ask questions about your own recordings, answered only from what was extracted.

Retrieval is plain full-text search over the extracted statements plus entity matches;
the model gets numbered sources and must cite them. Answers are written in the third
person ("According to the recordings, ...") and are never presented as the user speaking.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .db import Database
from .knowledge import _WORD, find_entities, search_memory
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE
from .textsafe import strip_controls

log = logging.getLogger(__name__)

MAX_QUESTION = 500
MAX_ANSWER = 1500
NOT_FOUND = "There is nothing about that in the recordings."


_MARKER = re.compile(r"\[(\d{1,6})\]")


@dataclass
class Answer:
    answer: str
    status: str  # answered | no-sources | quota | failed
    citations: list[dict[str, Any]] = field(default_factory=list)
    grounded: bool = False


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.casefold()) if len(w) > 2][:12]


async def retrieve(db: Database, question: str, limit: int) -> list[dict[str, Any]]:
    """Statements relevant to the question: FTS matches, then entity-name matches."""
    found: dict[int, dict[str, Any]] = {}
    for hit in await search_memory(db, question, limit=limit):
        found[hit["id"]] = hit
    if len(found) < limit:  # the AND query was too strict: try each word on its own
        for word in _words(question):
            for hit in await search_memory(db, word, limit=3):
                found.setdefault(hit["id"], hit)
            if len(found) >= limit:
                break
    words = set(_words(question))
    for word in words:
        for ent in await find_entities(db, word, limit=3):
            async with db.connect() as conn:
                cur = await conn.execute(
                    "SELECT f.id, f.conv_id, f.kind, f.text, f.day, c.title FROM ae_facts f "
                    "JOIN ae_conversations c ON c.id = f.conv_id "
                    "JOIN ae_entity_mentions m ON m.conv_id = f.conv_id "
                    "WHERE m.entity_id = ? ORDER BY f.day DESC, f.id LIMIT 3",
                    (ent["id"],),
                )
                for row in await cur.fetchall():
                    found.setdefault(row["id"], dict(row))
            if len(found) >= limit:
                break
    return list(found.values())[:limit]


def build_prompt(
    question: str, sources: list[dict[str, Any]], settings: Settings, max_chars: int
) -> tuple[str, str]:
    system = (
        f"You answer a question about someone's recorded conversations, in {settings.language}, "
        "using ONLY the numbered sources. Write in the third person (for example 'According to "
        "the recordings, ...'); never speak as the person. Cite sources like [1] or [2]. If the "
        "sources do not answer the question, say so instead of guessing. Return only a JSON "
        'object: {"answer": <text>, "citations": [<source numbers you used>]}. '
        + UNTRUSTED_NOTICE
    )
    lines = [
        f"[{i}] ({s['day'] or 'undated'}) {s['text']}" for i, s in enumerate(sources, 1)
    ]
    user = (
        "Question (from the user):\n" + question + "\n\n"
        + untrusted_block("sources", "\n".join(lines), max_chars=max_chars)
    )
    return system, user


async def ask(db: Database, llm: LLMClient, settings: Settings, question: str) -> Answer:
    question = " ".join(strip_controls(question).split())[:MAX_QUESTION]
    if not question:
        return Answer("Ask a question.", "no-sources")
    sources = await retrieve(db, question, settings.ask_max_sources)
    if not sources:
        return Answer(NOT_FOUND, "no-sources")  # no model call without material
    system, user = build_prompt(question, sources, settings, llm.max_input_chars)
    try:
        data = await llm.complete_json(system, user, max_tokens=600)
    except QuotaExceeded:
        return Answer("The daily LLM budget is used up.", "quota")
    except LLMError as exc:
        log.warning("ask failed: %s", exc)
        return Answer("The model could not answer right now.", "failed")

    text = " ".join(strip_controls(str(data.get("answer") or "")).split())[:MAX_ANSWER]
    raw = data.get("citations")
    used: list[int] = []
    for n in raw if isinstance(raw, list) else []:
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(sources):
            if n not in used:
                used.append(n)
    # References written in the text must exist: valid ones are kept (and listed), invented
    # ones are removed and the answer is no longer reported as grounded.
    invented = False

    def check(match: re.Match) -> str:
        nonlocal invented
        n = int(match.group(1))
        if 1 <= n <= len(sources):
            if n not in used:
                used.append(n)
            return match.group(0)
        invented = True
        return ""

    text = re.sub(r"\s{2,}", " ", _MARKER.sub(check, text)).strip()
    citations = [
        {"n": n, "conv_id": sources[n - 1]["conv_id"], "day": sources[n - 1]["day"],
         "title": sources[n - 1]["title"], "text": sources[n - 1]["text"]}
        for n in used
    ]
    if not text:
        return Answer("The model returned no answer.", "failed")
    # "Grounded" = it cites at least one real source. An uncited answer is still returned,
    # but flagged, so a reader (or the CLI) can show it with a warning.
    return Answer(text, "answered", citations, grounded=bool(citations) and not invented)
