"""CLI end to end: fake bridge + mock LLM over httpx.MockTransport."""

import json

import httpx
import pytest

from omi_alterego import cli

from .fake_bridge import TOKEN, FakeBridge


@pytest.fixture
def stack(monkeypatch, tmp_path):
    bridge = FakeBridge()
    bridge.put("c1", title="Plumber visit", overview="Fixed the sink", transcript_text="sink")
    bridge.put("c2", title="Budget talk", overview="Monthly budget", transcript_text="money")
    llm_calls = []

    def llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        llm_calls.append(body)
        text = body["messages"][0]["content"]
        if "daily recap" in text:
            reply = {"headline": "Home and money", "overview": "Two things.",
                     "highlights": ["sink fixed"], "action_items": ["pay the plumber"]}
        else:
            reply = {"tags": ["home", "budget"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 5}})

    def route(request: httpx.Request) -> httpx.Response:
        return llm(request) if request.url.port == 11434 else bridge.handler(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(transport=httpx.MockTransport(route), **kw))
    env = {"DATABASE_PATH": str(tmp_path / "e2e.db"), "BRIDGE_TOKEN": TOKEN,
           "LLM_PROVIDER": "ollama", "LLM_MODEL": "m", "TIMEZONE": "UTC"}
    for k, v in env.items():
        monkeypatch.setenv(f"ALTEREGO_{k}", v)
    return bridge, llm_calls


def run(capsys, *args):
    cli.get_settings.cache_clear()
    try:
        code = cli.main(list(args))
    finally:
        cli.get_settings.cache_clear()
    out = capsys.readouterr()
    return code, out.out, out.err


def test_nightly_syncs_tags_and_summarises_then_is_idempotent(stack, capsys):
    bridge, llm_calls = stack
    code, out, err = run(capsys, "nightly")
    assert code == 0, err
    assert "2 fetched" in out
    assert "2 tagged" in out
    assert "summarize 2026-03-01" not in out  # the nightly default is yesterday/today, not March

    code, out, _ = run(capsys, "summarize", "--date", "2026-03-01")
    assert code == 0 and "generated" in out
    n = len(llm_calls)
    code, out, _ = run(capsys, "nightly")
    assert "0 fetched" in out and "0 tagged" in out
    code, out, _ = run(capsys, "summarize", "--date", "2026-03-01")
    assert "unchanged" in out and len(llm_calls) == n  # no new LLM calls on repeat

    code, out, _ = run(capsys, "summary", "--date", "2026-03-01")
    assert code == 0 and "Home and money" in out and "[ ] pay the plumber" in out
    code, out, _ = run(capsys, "tags", "--days", "3650")
    assert "budget" in out and "home" in out


def test_summary_for_a_missing_day_fails_politely(stack, capsys):
    code, _, err = run(capsys, "summary", "--date", "1999-01-01")
    assert code == 1 and "No summary" in err


def test_sync_reports_an_incompatible_bridge(stack, capsys):
    bridge, _ = stack
    bridge.api_version = 7
    code, _, err = run(capsys, "sync")
    assert code == 1 and "api_version" in err


def test_tag_and_summarize_need_an_llm(stack, monkeypatch, capsys):
    monkeypatch.setenv("ALTEREGO_LLM_PROVIDER", "none")
    for cmd in (["tag"], ["summarize"]):
        code, _, err = run(capsys, *cmd)
        assert code == 1 and "No LLM configured" in err


def test_sync_works_without_any_llm(stack, monkeypatch, capsys):
    monkeypatch.setenv("ALTEREGO_LLM_PROVIDER", "none")
    code, out, _ = run(capsys, "sync")
    assert code == 0 and "2 fetched" in out


def test_bad_config_exits_2(stack, monkeypatch, capsys):
    monkeypatch.setenv("ALTEREGO_TIMEZONE", "Nowhere/Land")
    code, _, err = run(capsys, "sync")
    assert code == 2 and "TIMEZONE" in err


def test_the_token_never_appears_in_output(stack, capsys):
    code, out, err = run(capsys, "nightly")
    assert TOKEN not in out + err


def test_stored_escape_sequences_never_reach_the_terminal(stack, capsys):
    import asyncio

    from omi_alterego.config import Settings
    from omi_alterego.db import Database

    run(capsys, "sync")
    settings = Settings(_env_file=None)

    async def poison():
        db = Database(settings.database_path)
        await db.init()
        await db.save_summary(
            "2026-03-01",
            {"headline": "\x1b[2Jhead", "overview": "\x1b]0;x\x07over", "highlights": ["\x1b[1mh"],
             "action_items": ["a‮b"]}, 1, "x")  # bypasses clean_summary on purpose

    cli.get_settings.cache_clear()
    asyncio.run(poison())
    code, out, _ = run(capsys, "summary", "--date", "2026-03-01")
    assert code == 0 and "\x1b" not in out and "\x07" not in out and "‮" not in out
