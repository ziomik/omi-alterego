"""Command line entry point: ``omi-alterego``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import goals as goals_mod
from . import suggestions as sugg_mod
from . import tasks as tasks_mod
from . import twin_chat, twin_profile, twin_store
from .ask import ask as ask_question
from .bridge import BridgeClient, BridgeError
from .config import (
    ConfigError,
    Settings,
    get_settings,
    redact_url,
    validate_common,
    validate_settings,
    validate_twin,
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
from .sync import CURSOR_KEY, sync_from_bridge, sync_segments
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


async def _ask(settings: Settings, question: str) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        result = await ask_question(db, llm, settings, question)
        print(printable(result.answer))
        for c in result.citations:
            print(f"  [{c['n']}] {c['day'] or '?'}  {printable(c['text'])}  ({c['conv_id']})")
        if result.status == "answered" and not result.grounded:
            print("(warning: this answer cites no source; treat it with caution)",
                  file=sys.stderr)
        return 0 if result.status in ("answered", "no-sources") else 1

    return await _with_llm(settings, action)


def _serve(settings: Settings) -> int:
    try:
        from .api import serve
    except ImportError:
        print("The HTTP API needs extra packages: pip install 'omi-alterego[api]'",
              file=sys.stderr)
        return 2
    serve()
    return 0


def _twin_gate(settings: Settings) -> None:
    """Every `twin` command refuses to do anything unless the twin is enabled."""
    if not settings.twin_enabled:
        raise ConfigError(
            "The twin is switched off. Set ALTEREGO_TWIN_ENABLED=true to use it "
            "(see the README section 'The twin')."
        )
    validate_twin(settings)


async def _twin_sync(settings: Settings) -> int:
    _twin_gate(settings)
    validate_common(settings)
    db = await _db(settings)
    bridge = BridgeClient(settings)
    try:
        n = await sync_segments(bridge, db, settings)
    except BridgeError as exc:
        print(f"twin sync: FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        await bridge.aclose()
    print(f"twin sync: segments stored for {n} conversation(s)")
    return 0


async def _twin_labels(settings: Settings, args) -> int:
    _twin_gate(settings)
    db = await _db(settings)
    await twin_store.ensure_twin_schema(db)
    cmd = args.twin_command
    if cmd == "speakers":
        rows = await twin_store.list_speakers(db, args.conversation, settings)
        for r in rows:
            role = r["role"] or ("owner (Omi is_user, trusted)" if r["effective_role"] else "-")
            print(f"{printable(r['speaker']) or '(none)':<14} {r['segments']:4d} segments  "
                  f"role: {role:<8}  \"{printable(r['sample'])}\"")
        if not rows:
            print("No segments for that conversation (run `omi-alterego twin sync`).",
                  file=sys.stderr)
        return 0 if rows else 1
    if cmd == "label":
        ok = await twin_store.set_role(db, args.conversation, args.speaker,
                                       None if args.role == "none" else args.role)
        print(f"label: {'ok' if ok else 'unknown conversation or speaker'}")
        return 0 if ok else 1
    if cmd == "label-all":
        try:
            n = await twin_store.label_everywhere(
                db, args.speaker, args.role, conversations=args.only_conversations)
        except ValueError as exc:
            print(f"label-all: {exc}", file=sys.stderr)
            return 2
        print(f"label-all: {n} conversation(s) labelled")
        return 0
    status = await twin_store.twin_status(db, settings)
    for key, value in status.items():
        print(f"{key}: {value}")
    return 0


def _show_twin(result: twin_chat.TwinAnswer) -> None:
    print(printable(result.answer))
    for c in result.citations:
        print(f"    [{c['n']}] {c['day'] or '?'} ({c['kind']}) {printable(c['text'])}")


async def _twin_talk(settings: Settings, args) -> int:
    _twin_gate(settings)

    async def action(db: Database, llm: LLMClient) -> int:
        await twin_store.ensure_twin_schema(db)
        if args.twin_command == "ask":
            result = await twin_chat.talk(db, llm, settings, args.message)
            _show_twin(result)
            return 0 if result.status not in ("failed", "quota") else 1
        history: list[dict[str, str]] = []
        print(f"{settings.twin_prefix}{twin_chat.identity_statement(settings)} "
              "Empty line or Ctrl-D to leave.")
        while True:
            try:
                line = input("you> ").strip()
            except EOFError:
                return 0
            if not line:
                return 0
            result = await twin_chat.talk(db, llm, settings, line, history)
            _show_twin(result)
            history += [{"role": "user", "text": line}, {"role": "twin", "text": result.text}]

    return await _with_llm(settings, action)


async def _twin_profile(settings: Settings, args) -> int:
    _twin_gate(settings)
    cmd = args.profile_command
    if cmd == "build":
        async def action(db: Database, llm: LLMClient) -> int:
            out = await twin_profile.build_profile(db, llm, settings, force=args.force)
            print(f"profile build: {out['status']}, {out['items']} item(s) written")
            return 0 if out["status"] in ("built", "unchanged", "no-owner-segments") else 1

        return await _with_llm(settings, action)
    db = await _db(settings)
    try:
        if cmd == "show":
            items = await twin_profile.list_items(db, args.section)
            for it in items:
                head = f"{it['id']:4d}  {it['section']:<8} [{it['origin']}]"
                print(f"{head}  {printable(it['text'])}")
                for src in it["sources"][:2]:
                    print(f"        from {src['day'] or '?'}: \"{printable(src['quote'])}\"")
            if not items:
                print("The profile is empty.", file=sys.stderr)
            return 0
        if cmd == "add":
            print(f"item {await twin_profile.add_item(db, args.section, args.text)} added")
            return 0
        if cmd == "edit":
            ok = await twin_profile.edit_item(db, args.id, args.text)
        elif cmd == "delete":
            ok = await twin_profile.delete_item(db, args.id)
        else:  # clear
            if not args.yes:
                print("This deletes the whole profile. Re-run with --yes to confirm.",
                      file=sys.stderr)
                return 2
            print(f"deleted {await twin_profile.clear_profile(db)} item(s)")
            return 0
    except twin_profile.ProfileError as exc:
        print(f"profile: {exc}", file=sys.stderr)
        return 2
    print(f"profile {cmd}: {'ok' if ok else 'unknown id'}")
    return 0 if ok else 1


async def _db(settings: Settings) -> Database:
    validate_common(settings)
    db = Database(settings.database_path)
    await db.init()
    return db


async def _tasks(settings: Settings, args) -> int:
    db = await _db(settings)
    if getattr(args, "tasks_command", None) in ("approve", "discard", "done", "reopen"):
        ok = await tasks_mod.decide(db, args.id, args.tasks_command)
        print(f"task {args.id}: {'ok' if ok else 'not changed (unknown id or not allowed)'}")
        return 0 if ok else 1
    status = None if args.status == "all" else args.status
    rows = await tasks_mod.list_tasks(db, status)
    for r in rows:
        print(f"{r['id']:4d}  [{r['status']}]  {printable(r['text'])}  "
              f"({r['day'] or '?'}, {printable(r['title'] or r['conv_id'])})")
    if not rows:
        print(f"No {args.status} tasks.", file=sys.stderr)
    return 0


async def _goals(settings: Settings, args) -> int:
    db = await _db(settings)
    cmd = args.goals_command
    try:
        if cmd == "add":
            gid = await goals_mod.add_goal(
                db, args.title, description=args.description, target=args.target,
                unit=args.unit, deadline=args.deadline)
            print(f"goal {gid} added")
        elif cmd == "list":
            rows = await goals_mod.list_goals(db, None if args.all else "active")
            for g in rows:
                progress = ""
                if g["target"] is not None:
                    unit = f" {printable(g['unit'])}" if g["unit"] else ""
                    progress = f"  {g['current']:g}/{g['target']:g}{unit}"
                due = f"  due {g['deadline']}" if g["deadline"] else ""
                seen = f"  last mentioned {g['last_mention']}" if g["last_mention"] else ""
                title = printable(g["title"])
                print(f"{g['id']:4d}  [{g['status']}]  {title}{progress}{due}{seen}")
            if not rows:
                print("No goals.", file=sys.stderr)
        elif cmd == "progress":
            ok = await goals_mod.set_progress(db, args.id, args.value)
            note = "updated" if ok else "not updated (needs an active numeric goal)"
            print(f"goal {args.id}: {note}")
            return 0 if ok else 1
        elif cmd in ("done", "drop", "reopen"):
            status = {"done": "done", "drop": "dropped", "reopen": "active"}[cmd]
            ok = await goals_mod.set_status(db, args.id, status)
            print(f"goal {args.id}: {'ok' if ok else 'unknown id'}")
            return 0 if ok else 1
        elif cmd == "notes":
            for n in await goals_mod.goal_notes(db, args.id):
                print(f"{n['day'] or '?'}  {printable(n['note'])}  ({n['conv_id']})")
    except goals_mod.GoalError as exc:
        print(f"goal: {exc}", file=sys.stderr)
        return 2
    return 0


async def _goals_check(settings: Settings) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        out = await goals_mod.check_goals(db, llm, settings)
        print(f"goals check: {out['status']}, {out['notes']} note(s) added")
        return 0

    return await _with_llm(settings, action)


async def _suggest(settings: Settings, force: bool) -> int:
    async def action(db: Database, llm: LLMClient) -> int:
        print(f"suggest: {await sugg_mod.generate(db, llm, settings, force=force)}")
        return 0

    return await _with_llm(settings, action)


async def _suggestions(settings: Settings, args) -> int:
    db = await _db(settings)
    if getattr(args, "sugg_command", None) == "dismiss":
        ok = await sugg_mod.dismiss(db, args.id)
        print(f"suggestion {args.id}: {'dismissed' if ok else 'unknown id'}")
        return 0 if ok else 1
    rows = await sugg_mod.list_suggestions(db, args.all)
    for s in rows:
        print(f"{s['id']:4d}  {s['day']}  [{s['category']}]  {printable(s['text'])}")
        if s["reasoning"]:
            print(f"        why: {printable(s['reasoning'])}")
    if rows:
        print("(suggestions are generated by a model from your own data; use your judgement)")
    else:
        print("No suggestions.", file=sys.stderr)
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


async def _has_active_goals(settings: Settings) -> bool:
    return bool(await goals_mod.list_goals(await _db(settings), "active"))


async def _nightly(settings: Settings) -> int:
    code = await _sync(settings)
    if code:
        return code
    code = await _tag(settings)
    code = await _extract(settings) or code
    if settings.twin_enabled:
        code = await _twin_sync(settings) or code
    if await _has_active_goals(settings):
        code = await _goals_check(settings) or code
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
    tk = sub.add_parser("tasks", help="action items proposed from conversations")
    tks = tk.add_subparsers(dest="tasks_command")
    tk.add_argument("--status", default="pending",
                    choices=[*tasks_mod.STATUSES, "all"])
    for name in ("approve", "discard", "done", "reopen"):
        tks.add_parser(name, help=f"{name} a task").add_argument("id", type=int)
    gl = sub.add_parser("goals", help="your goals")
    gls = gl.add_subparsers(dest="goals_command", required=True)
    p = gls.add_parser("add", help="add a goal")
    p.add_argument("title")
    p.add_argument("--description", default="")
    p.add_argument("--target", type=float, help="numeric target (omit for a yes/no goal)")
    p.add_argument("--unit", default="")
    p.add_argument("--deadline", help="YYYY-MM-DD")
    p = gls.add_parser("list", help="list goals")
    p.add_argument("--all", action="store_true", help="include done and dropped goals")
    p = gls.add_parser("progress", help="set the current value of a numeric goal")
    p.add_argument("id", type=int)
    p.add_argument("value", type=float)
    for name in ("done", "drop", "reopen", "notes"):
        gls.add_parser(name, help=f"{name} (a goal)").add_argument("id", type=int)
    gls.add_parser("check", help="attach evidence notes from recent conversations (LLM)")
    p = sub.add_parser("suggest", help="generate today's suggestions (LLM; once a day)")
    p.add_argument("--force", action="store_true")
    sg = sub.add_parser("suggestions", help="list suggestions")
    sg.add_argument("--all", action="store_true", help="include dismissed")
    sgs = sg.add_subparsers(dest="sugg_command")
    sgs.add_parser("dismiss", help="dismiss a suggestion").add_argument("id", type=int)
    p = sub.add_parser("ask", help="ask a question about your recordings (LLM, with citations)")
    p.add_argument("question")
    sub.add_parser("serve", help="start the HTTP API (needs omi-alterego[api] and an API token)")
    tw = sub.add_parser("twin", help="the opt-in twin (needs ALTEREGO_TWIN_ENABLED=true)")
    tws = tw.add_subparsers(dest="twin_command", required=True)
    tws.add_parser("sync", help="fetch per-speaker segments from the bridge (bridge >= 0.3.0)")
    tws.add_parser("status", help="what the twin has to work with")
    p = tws.add_parser("speakers", help="speakers of a conversation, to decide who is you")
    p.add_argument("conversation")
    p = tws.add_parser("label", help="say whether a speaker of a conversation is you")
    p.add_argument("conversation")
    p.add_argument("speaker")
    p.add_argument("role", choices=["owner", "other", "none"])
    p = tws.add_parser("label-all", help="label a speaker name wherever it has no label yet")
    p.add_argument("speaker")
    p.add_argument("role", choices=["owner", "other"])
    p.add_argument("--only-conversations", nargs="+", metavar="ID",
                   help="restrict to these conversations (required for SPEAKER_nn style names)")
    p = tws.add_parser("ask", help="one question to your twin (LLM)")
    p.add_argument("message")
    tws.add_parser("chat", help="talk to your twin interactively (LLM)")
    pf = tws.add_parser("profile", help="what the twin knows about you: view, edit, delete")
    pfs = pf.add_subparsers(dest="profile_command", required=True)
    p = pfs.add_parser("show", help="list profile items with their evidence")
    p.add_argument("--section", choices=twin_profile.SECTIONS)
    p = pfs.add_parser("build", help="(re)build the model-written items from your own words (LLM)")
    p.add_argument("--force", action="store_true")
    p = pfs.add_parser("add", help="write an item yourself (never overwritten by a rebuild)")
    p.add_argument("section", choices=twin_profile.SECTIONS)
    p.add_argument("text")
    p = pfs.add_parser("edit", help="change an item (it then counts as yours)")
    p.add_argument("id", type=int)
    p.add_argument("text")
    p = pfs.add_parser("delete", help="delete an item (a deleted model item stays deleted)")
    p.add_argument("id", type=int)
    p = pfs.add_parser("clear", help="delete the whole profile")
    p.add_argument("--yes", action="store_true")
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
        if args.command == "tasks":
            return asyncio.run(_tasks(settings, args))
        if args.command == "goals":
            if args.goals_command == "check":
                return asyncio.run(_goals_check(settings))
            return asyncio.run(_goals(settings, args))
        if args.command == "suggest":
            return asyncio.run(_suggest(settings, args.force))
        if args.command == "suggestions":
            return asyncio.run(_suggestions(settings, args))
        if args.command == "ask":
            return asyncio.run(_ask(settings, args.question))
        if args.command == "serve":
            return _serve(settings)
        if args.command == "twin":
            if args.twin_command == "sync":
                return asyncio.run(_twin_sync(settings))
            if args.twin_command == "profile":
                return asyncio.run(_twin_profile(settings, args))
            if args.twin_command in ("ask", "chat"):
                return asyncio.run(_twin_talk(settings, args))
            return asyncio.run(_twin_labels(settings, args))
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
