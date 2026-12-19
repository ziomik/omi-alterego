"""Command line entry point: ``omi-alterego``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from .config import ConfigError, Settings, get_settings, redact_url, validate_settings
from .db import Database, utc_day
from .llm import LLMClient, LLMError, build_provider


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omi-alterego", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="validate the configuration (and optionally ping the LLM)")
    p.add_argument(
        "--ping", action="store_true", help="make one tiny LLM call (counts toward the budget)"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request lines carry URLs
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.command == "check":
        return asyncio.run(_check(settings, args.ping))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
