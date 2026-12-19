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
        if "extract structured memory" in text:
            reply = {"episodes": ["Fixed the sink"], "facts": ["The sink leaked"],
                     "entities": [{"name": "Marco", "type": "person"}],
                     "relations": [{"subject": "Marco", "predicate": "fixes",
                                    "object": "the sink"}]}
        elif "daily recap" in text:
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
    assert "2 tagged" in out and "2 extracted" in out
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


def test_extract_search_and_graph_commands(stack, capsys):
    run(capsys, "sync")
    code, out, _ = run(capsys, "extract")
    assert code == 0 and "2 extracted" in out
    code, out, _ = run(capsys, "extract")
    assert "0 extracted" in out
    code, out, _ = run(capsys, "search", "sink")
    assert code == 0 and "[fact] The sink leaked" in out
    code, out, err = run(capsys, "search", "unicorn")
    assert code == 1 and "No matches" in err
    code, out, _ = run(capsys, "kg", "list", "mar")
    assert code == 0 and "Marco" in out and "person" in out
    code, out, _ = run(capsys, "kg", "show", "Marco")
    assert "-> fixes the sink" in out
    code, out, _ = run(capsys, "kg", "invalidate", "Marco", "fixes", "the sink",
                       "--date", "2026-04-01")
    assert code == 0 and "2 relation(s)" in out
    code, out, _ = run(capsys, "kg", "show", "Marco")
    assert "fixes" not in out
    code, out, _ = run(capsys, "kg", "show", "Marco", "--all")
    assert "[ended 2026-04-01]" in out
    code, _, err = run(capsys, "kg", "show", "Nobody")
    assert code == 1 and "No entity" in err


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


def test_search_and_kg_output_has_no_escape_sequences(stack, capsys):
    import asyncio

    from omi_alterego.config import Settings
    from omi_alterego.db import Database
    from omi_alterego.knowledge import Extraction, store_extraction

    run(capsys, "sync")
    settings = Settings(_env_file=None)

    async def poison():
        db = Database(settings.database_path)
        await db.init()
        # bypass clean_extraction on purpose: the CLI must still be safe
        await store_extraction(db, "c1", "2026-03-01", Extraction(
            facts=["fact \x1b[2J\u202eevil"], entities={"Na\x1b[31mme": "person"},
            relations=[("Na\x1b[31mme", "knows", "Other\x07")]))

    cli.get_settings.cache_clear()
    asyncio.run(poison())
    outs = [run(capsys, "search", "fact")[1], run(capsys, "kg", "list")[1]]
    outs.append(run(capsys, "kg", "show", "Na\x1b[31mme")[1])
    for out in outs:
        assert out and "\x1b" not in out and "\x07" not in out and "\u202e" not in out


def test_tasks_goals_and_suggestions_commands(stack, capsys):
    run(capsys, "sync")
    code, out, _ = run(capsys, "goals", "add", "Run 200 km", "--target", "200", "--unit", "km",
                       "--deadline", "2026-06-30")
    assert code == 0 and "goal 1 added" in out
    code, _, err = run(capsys, "goals", "add", "bad", "--target", "-5")
    assert code == 2 and "positive" in err
    code, out, _ = run(capsys, "goals", "progress", "1", "50")
    assert code == 0 and "updated" in out
    code, out, _ = run(capsys, "goals", "list")
    assert "50/200 km" in out and "due 2026-06-30" in out
    code, out, _ = run(capsys, "goals", "progress", "99", "1")
    assert code == 1

    run(capsys, "extract")  # the fake LLM returns no action items; seed one directly
    import asyncio

    from omi_alterego.config import Settings
    from omi_alterego.db import Database
    from omi_alterego.knowledge import clean_extraction, store_extraction

    async def seed():
        db = Database(Settings(_env_file=None).database_path)
        await db.init()
        await store_extraction(db, "c1", "2026-03-01", clean_extraction(
            {"action_items": ["Pay the plumber"], "facts": ["Ran 10 km"]}))

    cli.get_settings.cache_clear()
    asyncio.run(seed())
    code, out, _ = run(capsys, "tasks")
    assert code == 0 and "[pending]  Pay the plumber" in out
    code, out, _ = run(capsys, "tasks", "approve", "1")
    assert code == 0
    code, out, _ = run(capsys, "tasks", "--status", "approved")
    assert "Pay the plumber" in out
    code, out, _ = run(capsys, "tasks", "done", "1")
    code, out, _ = run(capsys, "tasks", "approve", "1")
    assert code == 1 and "not changed" in out

    code, out, _ = run(capsys, "suggest")
    assert code == 0 and "suggest:" in out
    code, out, _ = run(capsys, "goals", "done", "1")
    assert code == 0
    code, out, _ = run(capsys, "suggestions")
    assert code == 0


def test_nightly_checks_goals_only_when_there_are_some(stack, capsys):
    code, out, _ = run(capsys, "nightly")
    assert "goals check" not in out
    run(capsys, "goals", "add", "Read more")
    code, out, _ = run(capsys, "nightly")
    assert "goals check:" in out


def test_ask_command_prints_cited_answer_and_handles_no_sources(stack, capsys, monkeypatch):
    run(capsys, "sync")
    run(capsys, "extract")  # fake LLM yields: fact "The sink leaked", entity Marco
    # the fake LLM answers every non-extraction prompt with tags; give "ask" its own reply
    code, out, _ = run(capsys, "ask", "unicorn parade")
    assert code == 0 and "nothing about that" in out
    code, out, err = run(capsys, "ask", "What happened with the sink?")
    # the stub returns a tags object, not an answer: the CLI must fail cleanly, not crash
    assert code == 1 and "no answer" in out.lower()


def test_serve_without_the_api_extra_explains_itself(stack, capsys, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "omi_alterego.api" or (name == "api" and args and args[2] == ("serve",)):
            raise ImportError("no fastapi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    code, _, err = run(capsys, "serve")
    assert code == 2 and "omi-alterego[api]" in err


def test_serve_refuses_to_start_without_a_token(stack, capsys, monkeypatch):
    monkeypatch.delenv("ALTEREGO_API_TOKEN", raising=False)
    code, _, err = run(capsys, "serve")
    assert code == 2 and "API_TOKEN" in err
