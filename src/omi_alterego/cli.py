"""Command line entry point: ``omi-alterego``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .bridge import BridgeClient, BridgeError
from .config import (
    ConfigError,
    Settings,
    get_settings,
    redact_url,
    validate_common,
    validate_settings,
)
from .db import Database, utc_day
from .extract import extract_pending
from .knowledge import (
    ENTITY_TYPES,
    entity_graph,
    entity_salience,
    find_entities,
    invalidate_relation,
    reset_extract_failures,
    search_memory,
)
from .llm import LLMClient, LLMError, build_provider
from .summaries import summarize_day
from .sync import CURSOR_KEY, sync_from_bridge
from .tags import tag_cloud, tag_pending
from .textsafe import printable, strip_controls


def _describe(settings: Settings) -> list[str]:
    lines = [
        f"database: {settings.database_path}",
        f"bridge:   {redact_url(settings.bridge_url)}",
    ]
    if not settings.llm_enabled:
        lines.append("llm:      disabled (ALTEREGO_LLM_PROVIDER=none)")
    else:
        where = "REMOTE (acknowledged)" if settings.llm_is_remote else "local"
        lines.append(
            f"llm:      {settings.llm_provider} / {settings.llm_model} at "
            f"{redact_url(settings.effective_base_url)} [{where}]"
        )
        lines.append(f"budget:   {settings.max_llm_calls_per_day} calls/day")
    return lines


async def _check(settings: Settings, ping: bool) -> int:
    try:
        validate_settings(settings)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    for line in _describe(settings):
        print(line)
    db = Database(settings.database_path)
    await db.init()
    usage = await db.llm_usage(utc_day())
    print(f"today:    {usage['calls']} LLM call(s), {usage['input_tokens']} in / "
          f"{usage['output_tokens']} out tokens")
    if not ping:
        return 0
    if not settings.llm_enabled:
        print("ping:     skipped (no provider configured)")
        return 0
    client = LLMClient(build_provider(settings), db, settings)
    try:
        resp = await client.complete("Reply with the single word OK.", "ping", max_tokens=16)
    except LLMError as exc:
        print(f"ping:     FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        await client.aclose()
    print(f"ping:     ok ({resp.output_tokens} output tokens)")
    return 0


def _today(settings: Settings) -> datetime:
    return datetime.now(timezone.utc).astimezone(ZoneInfo(settings.timezone))


async def _with_llm(settings: Settings, action) -> int:
    """Run ``action(db, llm)`` with a validated, guarded LLM client."""
    validate_common(settings)
    validate_settings(settings)
    if not settings.llm_enabled:
        print("No LLM configured (ALTEREGO_LLM_PROVIDER=none): nothing to do.", file=sys.stderr)
        return 1
    db = Database(settings.database_path)
    await db.init()
    llm = LLMClient(build_provider(settings), db, settings)
    try:
        return await action(db, llm)
    finally:
        await llm.aclose()


async def _sync(settings: Settings) -> int:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    bridge = BridgeClient(settings)
    try:
        result = await sync_from_bridge(bridge, db, settings)
    except BridgeError as exc:
        print(f"sync: FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        await bridge.aclose()
    print(f"sync: {result.fetched} fetched, {result.changed} new or changed")
    return 0


async def _resync(settings: Settings) -> int:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    await db.set_meta(CURSOR_KEY, "")
    print("resync: sync position cleared; the next `sync` re-reads everything from the bridge "
          "(unchanged conversations keep their tags and memory)")
    return 0


async def _tag(settings: Settings, retry_failed: bool = False) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        if retry_failed:
            print(f"tag: {await db.reset_tag_failures()} conversation(s) queued for retry")
        out = await tag_pending(db, llm, settings)
        print(f"tag: {out['tagged']} tagged, {out['failed']} failed")
        if out["quarantined"]:
            print(
                f"tag: {out['quarantined']} conversation(s) set aside after repeated failures "
                "(run `omi-alterego tag --retry-failed` to try again)",
                file=sys.stderr,
            )
        if out["stopped"]:
            print(f"tag: stopped early: {out['stopped']}", file=sys.stderr)
        return 0 if not out["stopped"] else 1

    return await _with_llm(settings, action)


async def _extract(settings: Settings, retry_failed: bool = False) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        if retry_failed:
            print(f"extract: {await reset_extract_failures(db)} conversation(s) queued for retry")
        out = await extract_pending(db, llm, settings)
        print(f"extract: {out['extracted']} extracted, {out['failed']} failed")
        if out["quarantined"]:
            print(
                f"extract: {out['quarantined']} conversation(s) set aside after repeated "
                "failures (run `omi-alterego extract --retry-failed` to try again)",
                file=sys.stderr,
            )
        if out["stopped"]:
            print(f"extract: stopped early: {out['stopped']}", file=sys.stderr)
        return 0 if not out["stopped"] else 1

    return await _with_llm(settings, action)


async def _search(settings: Settings, query: str, limit: int) -> int:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    rows = await search_memory(db, query, limit=limit)
    for r in rows:
        where = printable(r["title"] or r["conv_id"])
        print(f"[{r['kind']}] {printable(r['text'])}  ({r['day'] or '?'}, {where})")
    if not rows:
        print("No matches.", file=sys.stderr)
    return 0 if rows else 1


async def _kg(settings: Settings, args) -> int:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    if args.kg_command == "list":
        for e in await find_entities(db, args.match or "", kind=args.type, limit=args.limit):
            print(f"{e['mentions']:4d}  {e['type']:<12} {printable(e['name'])}")
        return 0
    if args.kg_command == "invalidate":
        n = await invalidate_relation(db, args.subject, args.predicate, args.object, args.date)
        print(f"kg: {n} relation(s) ended on {args.date}")
        return 0 if n else 1
    ent = await entity_graph(db, args.name, include_ended=args.all)
    if ent is None:
        print(f"No entity named {args.name!r}.", file=sys.stderr)
        return 1
    print(f"{printable(ent['name'])} ({ent['type']})")
    for r in ent["relations"]:
        arrow = "->" if r["direction"] == "out" else "<-"
        ended = f"  [ended {r['valid_to']}]" if r["valid_to"] else ""
        other = printable(r["other"])
        print(f"  {arrow} {r['predicate']} {other}  (since {r['valid_from'] or '?'}){ended}")
    for c in ent["conversations"][:10]:
        print(f"  in: {c['day'] or '?'} {printable(c['title'] or c['conv_id'])}")
    return 0


async def _summarize(settings: Settings, day: str | None, force: bool) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        days = [day] if day else [
            (_today(settings) - timedelta(days=n)).strftime("%Y-%m-%d") for n in (1, 0)
        ]
        for d in days:
            print(f"summarize {d}: {await summarize_day(db, llm, settings, d, force=force)}")
        return 0

    return await _with_llm(settings, action)


async def _show(settings: Settings, what: str, day: str | None, days: int) -> int:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    if what == "tags":
        salience = await entity_salience(db)
        for row in await tag_cloud(db, settings, days=days, salience=salience):
            print(f"{row['score']:6.1f}  {row['count']:3d}  {printable(row['tag'])}")
        return 0
    chosen = day or (_today(settings) - timedelta(days=1)).strftime("%Y-%m-%d")
    summary = await db.get_summary(chosen)
    if summary is None:
        print(f"No summary for {chosen}.", file=sys.stderr)
        return 1
    # Stored text is already filtered; filter again on the way out (defence in depth).
    print(f"{chosen}: {printable(summary['headline'])}\n")
    print(strip_controls(summary["overview"], keep_newlines=True))
    for item in summary["highlights"]:
        print(f"  * {printable(item)}")
    for item in summary["action_items"]:
        print(f"  [ ] {printable(item)}")
    return 0


async def _nightly(settings: Settings) -> int:
    code = await _sync(settings)
    if code:
        return code
    code = await _tag(settings)
    code = await _extract(settings) or code
    return await _summarize(settings, None, False) or code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omi-alterego", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="validate the configuration (and optionally ping the LLM)")
    p.add_argument(
        "--ping", action="store_true", help="make one tiny LLM call (counts toward the budget)"
    )
    sub.add_parser("sync", help="read new/changed conversations from the bridge")
    p = sub.add_parser("tag", help="tag conversations that have no tags yet (uses the LLM)")
    p.add_argument("--retry-failed", action="store_true",
                   help="also retry conversations set aside after repeated failures")
    sub.add_parser("resync", help="forget the sync position (use after restoring the bridge)")
    p = sub.add_parser("summarize", help="write daily summaries (default: yesterday and today)")
    p.add_argument("--date", help="local day, YYYY-MM-DD")
    p.add_argument("--force", action="store_true", help="regenerate even if nothing changed")
    p = sub.add_parser("tags", help="show the tag cloud")
    p.add_argument("--days", type=int, default=30)
    p = sub.add_parser("summary", help="print a stored daily summary")
    p.add_argument("--date", help="local day, YYYY-MM-DD (default: yesterday)")
    p = sub.add_parser("extract", help="extract memory statements and graph facts (uses the LLM)")
    p.add_argument("--retry-failed", action="store_true",
                   help="also retry conversations set aside after repeated failures")
    p = sub.add_parser("search", help="full-text search over extracted memory")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=10)
    kg = sub.add_parser("kg", help="browse the knowledge graph")
    kgs = kg.add_subparsers(dest="kg_command", required=True)
    p = kgs.add_parser("show", help="one entity with its relations")
    p.add_argument("name")
    p.add_argument("--all", action="store_true", help="include ended relations")
    p = kgs.add_parser("list", help="list entities (most mentioned first)")
    p.add_argument("match", nargs="?", default="")
    p.add_argument("--type", choices=ENTITY_TYPES)
    p.add_argument("--limit", type=int, default=30)
    p = kgs.add_parser("invalidate", help="mark a relation as no longer true")
    p.add_argument("subject")
    p.add_argument("predicate")
    p.add_argument("object")
    p.add_argument("--date", required=True, help="YYYY-MM-DD it stopped being true")
    sub.add_parser("nightly", help="sync, tag, extract, summarize (cron-friendly, idempotent)")
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request lines carry URLs
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        if args.command == "check":
            return asyncio.run(_check(settings, args.ping))
        if args.command == "sync":
            return asyncio.run(_sync(settings))
        if args.command == "tag":
            return asyncio.run(_tag(settings, args.retry_failed))
        if args.command == "resync":
            return asyncio.run(_resync(settings))
        if args.command == "extract":
            return asyncio.run(_extract(settings, args.retry_failed))
        if args.command == "search":
            return asyncio.run(_search(settings, args.query, args.limit))
        if args.command == "kg":
            return asyncio.run(_kg(settings, args))
        if args.command == "summarize":
            return asyncio.run(_summarize(settings, args.date, args.force))
        if args.command == "tags":
            return asyncio.run(_show(settings, "tags", None, args.days))
        if args.command == "summary":
            return asyncio.run(_show(settings, "summary", args.date, 0))
        if args.command == "nightly":
            return asyncio.run(_nightly(settings))
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
