import httpx
import pytest

from omi_alterego.bridge import (
    BridgeClient,
    BridgeError,
    ContractError,
    normalize_conversation,
)
from omi_alterego.config import ConfigError, Settings, validate_common
from omi_alterego.sync import local_day, sync_from_bridge

from .fake_bridge import TOKEN, FakeBridge


def cfg(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, database_path=str(tmp_path / "s.db"), bridge_token=TOKEN, **kw)


def client_for(bridge: FakeBridge, settings: Settings) -> BridgeClient:
    return BridgeClient(settings, client=bridge.client())


# ── contract ─────────────────────────────────────────────────────────────────


async def test_supported_api_version_passes(tmp_path):
    bridge = FakeBridge()
    assert (await client_for(bridge, cfg(tmp_path)).check_contract())["api_version"] == 1


@pytest.mark.parametrize(
    "version,needle", [(None, "no api_version"), (2, "supports"), ("x", "supports")]
)
async def test_unsupported_or_missing_api_version_is_a_contract_error(tmp_path, version, needle):
    c = client_for(FakeBridge(api_version=version), cfg(tmp_path))
    with pytest.raises(ContractError, match=needle):
        await c.check_contract()


async def test_old_bridge_that_rejects_sync_params_gets_a_clear_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "bad"})

    c = BridgeClient(cfg(tmp_path),
                     client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(ContractError, match="upgrade omi-selfhost-bridge"):
        [row async for row in c.updated_since(None)]


async def test_wrong_token_is_reported_without_echoing_it(tmp_path):
    settings = Settings(_env_file=None, database_path=str(tmp_path / "s.db"),
                        bridge_token="wrong-secret-token")
    c = client_for(FakeBridge(), settings)
    with pytest.raises(BridgeError) as exc:
        [row async for row in c.updated_since(None)]
    assert "wrong-secret-token" not in str(exc.value) and "token" in str(exc.value).lower()


async def test_unreachable_bridge_error_has_no_url_or_token(tmp_path):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    c = BridgeClient(cfg(tmp_path),
                     client=httpx.AsyncClient(transport=httpx.MockTransport(refuse)))
    with pytest.raises(BridgeError, match="ConnectError") as exc:
        await c.check_contract()
    assert TOKEN not in str(exc.value)


# ── normalisation of untrusted rows ──────────────────────────────────────────


def test_normalize_coerces_and_bounds():
    row = normalize_conversation({"id": 7, "title": ["a"], "overview": None,
                                  "transcript_text": "x" * 3_000_000, "received_at": 5})
    assert row["id"] == "7" and row["title"] == "['a']" and row["overview"] == ""
    assert len(row["transcript_text"]) == 2_000_000 and row["received_at"] == 5.0


@pytest.mark.parametrize("bad", [{}, {"id": ""}, {"id": "a"}, {"id": "a", "received_at": "1"},
                                 {"id": "a", "received_at": True}])
def test_normalize_rejects_rows_without_id_or_numeric_received_at(bad):
    with pytest.raises(BridgeError):
        normalize_conversation(bad)


def test_config_validation_for_bridge_and_timezone():
    validate_common(Settings(_env_file=None))
    with pytest.raises(ConfigError, match="TIMEZONE"):
        validate_common(Settings(_env_file=None, timezone="Mars/Olympus"))
    with pytest.raises(ConfigError, match="BRIDGE_URL"):
        validate_common(Settings(_env_file=None, bridge_url="file:///etc/passwd"))
    with pytest.raises(ConfigError, match="PAGE_SIZE"):
        validate_common(Settings(_env_file=None, sync_page_size=0))


# ── days ─────────────────────────────────────────────────────────────────────


def test_local_day_uses_the_configured_timezone():
    from zoneinfo import ZoneInfo

    conv = {"started_at": "2026-03-01T23:30:00+00:00", "received_at": 0}
    assert local_day(conv, ZoneInfo("UTC")) == "2026-03-01"
    assert local_day(conv, ZoneInfo("Europe/Rome")) == "2026-03-02"  # already after midnight
    assert local_day({"started_at": "2026-03-01T10:00:00"}, ZoneInfo("UTC")) == "2026-03-01"
    # unparsable/missing start time: falls back to when the bridge received it
    assert local_day({"started_at": "garbage", "received_at": 1_772_000_000}, ZoneInfo("UTC"))
    assert local_day({}, ZoneInfo("UTC")) is None


# ── sync ─────────────────────────────────────────────────────────────────────


async def test_sync_pages_through_everything_and_is_idempotent(db, tmp_path):
    settings = cfg(tmp_path, sync_page_size=2)
    bridge = FakeBridge()
    for i in range(5):
        bridge.put(f"c{i}", title=f"T{i}", transcript_text=f"text {i}")
    first = await sync_from_bridge(client_for(bridge, settings), db, settings)
    assert (first.fetched, first.changed) == (5, 5)
    again = await sync_from_bridge(client_for(bridge, settings), db, settings)
    assert (again.fetched, again.changed) == (0, 0)
    assert len(await db.conversations_for_day("2026-03-01")) == 5


async def test_sync_picks_up_edits_and_re_enriches(db, tmp_path):
    settings = cfg(tmp_path)
    bridge = FakeBridge()
    bridge.put("c1", title="first", transcript_text="hello")
    await sync_from_bridge(client_for(bridge, settings), db, settings)
    await db.set_tags("c1", ["greeting"])
    assert await db.untagged_conversations(10) == []
    bridge.put("c1", title="edited", transcript_text="hello again")  # bridge upsert
    result = await sync_from_bridge(client_for(bridge, settings), db, settings)
    assert result.changed == 1
    pending = await db.untagged_conversations(10)
    assert [c["title"] for c in pending] == ["edited"]  # tags reset, will be redone
    assert await db.tag_counts(None) == []


async def test_sync_resumes_after_a_crash_without_losing_rows(db, tmp_path):
    settings = cfg(tmp_path, sync_page_size=1)
    bridge = FakeBridge()
    for i in range(3):
        bridge.put(f"c{i}")
    c = client_for(bridge, settings)
    seen = 0
    with pytest.raises(RuntimeError):
        async for conv in c.updated_since(None):
            await db.upsert_conversation(conv, "2026-03-01")
            await db.set_meta("bridge_cursor", repr(conv["received_at"]))
            seen += 1
            if seen == 2:
                raise RuntimeError("crash")
    result = await sync_from_bridge(client_for(bridge, settings), db, settings)
    assert result.fetched == 1 and len(await db.conversations_for_day("2026-03-01")) == 3


async def test_sync_refuses_an_incompatible_bridge_before_reading(db, tmp_path):
    settings = cfg(tmp_path)
    bridge = FakeBridge(api_version=99)
    with pytest.raises(ContractError):
        await sync_from_bridge(client_for(bridge, settings), db, settings)
    assert all(r.url.path == "/healthz" for r in bridge.requests)


async def test_sync_detects_a_bridge_that_ignores_the_cursor(db, tmp_path):
    settings = cfg(tmp_path, sync_page_size=1)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"api_version": 1})
        row = {"id": "same", "received_at": 5.0}
        return httpx.Response(200, json=[row])  # always the same row, whatever the cursor

    c = BridgeClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(BridgeError, match="did not advance"):
        await sync_from_bridge(c, db, settings)


async def test_transcripts_are_requested_in_one_call_not_per_conversation(db, tmp_path):
    settings = cfg(tmp_path)
    bridge = FakeBridge()
    for i in range(4):
        bridge.put(f"c{i}")
    await sync_from_bridge(client_for(bridge, settings), db, settings)
    listing = [r for r in bridge.requests if r.url.path == "/api/conversations"]
    assert len(listing) == 1
    assert listing[0].url.params["include"] == "transcript,received_at"
    assert not any(r.url.path.startswith("/api/conversations/") for r in bridge.requests)


# ── review findings (T2) ─────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1.0, 1e999])
def test_non_finite_or_negative_received_at_is_a_bridge_error_not_a_crash(bad):
    with pytest.raises(BridgeError, match="received_at"):
        normalize_conversation({"id": "a", "received_at": bad})


async def test_nonconformant_infinite_row_gives_a_clean_error_via_http(db, tmp_path):
    settings = cfg(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"api_version": 1})
        return httpx.Response(200, content=b'[{"id": "x", "received_at": Infinity}]',
                              headers={"content-type": "application/json"})

    c = BridgeClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(BridgeError, match="received_at"):
        await sync_from_bridge(c, db, settings)


async def test_conversation_set_aside_after_repeated_failures_and_retried_on_request(db, tmp_path):
    from omi_alterego.llm import LLMClient
    from omi_alterego.llm.providers import MockProvider
    from omi_alterego.tags import tag_pending

    settings = cfg(tmp_path, max_enrichment_attempts=2)
    await db.upsert_conversation(normalize_conversation(
        {"id": "bad", "received_at": 1.0, "title": "t"}), "2026-03-01")
    provider = MockProvider(["not json"])
    llm = LLMClient(provider, db, settings)
    for _ in range(4):
        out = await tag_pending(db, llm, settings)
    assert len(provider.calls) == 2  # stopped trying after two failures
    assert out["quarantined"] == 1
    assert await db.reset_tag_failures() == 1
    await tag_pending(db, llm, settings)
    assert len(provider.calls) == 3  # retried on request


async def test_tags_computed_for_an_older_version_are_discarded(db, tmp_path):
    """sync rewrites the conversation while the LLM call is in flight (review BASSO-3)."""
    from omi_alterego.llm import LLMClient
    from omi_alterego.llm.providers import MockProvider
    from omi_alterego.tags import tag_pending

    settings = cfg(tmp_path)
    await db.upsert_conversation(normalize_conversation(
        {"id": "c", "received_at": 1.0, "title": "old"}), "2026-03-01")

    class Racy(MockProvider):
        async def complete(self, system, user, **kw):
            # the sync lands while we wait for the model
            await db.upsert_conversation(normalize_conversation(
                {"id": "c", "received_at": 2.0, "title": "NEW"}), "2026-03-01")
            return await super().complete(system, user, **kw)

    out = await tag_pending(db, LLMClient(Racy(['{"tags": ["stale"]}']), db, settings), settings)
    assert out["tagged"] == 0
    assert await db.tag_counts(None) == []  # stale tags not stored
    pending = await db.untagged_conversations(10)
    assert [(c["id"], c["source_received"]) for c in pending] == [("c", 2.0)]  # redone next run


async def test_a_bridge_restored_from_backup_is_not_silently_ignored(db, tmp_path):
    await db.upsert_conversation(normalize_conversation(
        {"id": "c", "received_at": 500.0, "title": "before restore"}), "2026-03-01")
    # after a restore the same conversation has an OLDER received_at
    changed = await db.upsert_conversation(normalize_conversation(
        {"id": "c", "received_at": 100.0, "title": "after restore"}), "2026-03-01")
    assert changed is True
    same = await db.upsert_conversation(normalize_conversation(
        {"id": "c", "received_at": 100.0, "title": "after restore"}), "2026-03-01")
    assert same is False


def test_resync_clears_the_cursor_and_keeps_the_mirror(monkeypatch, capsys, tmp_path):
    import asyncio

    from omi_alterego import cli
    from omi_alterego.db import Database

    monkeypatch.setenv("ALTEREGO_DATABASE_PATH", str(tmp_path / "r.db"))

    async def seed():
        d = Database(str(tmp_path / "r.db"))
        await d.init()
        await d.set_meta("bridge_cursor", "123.5")
        await d.upsert_conversation(normalize_conversation({"id": "c", "received_at": 1.0}), None)
        return d

    cli.get_settings.cache_clear()
    database = asyncio.run(seed())
    assert cli.main(["resync"]) == 0
    cli.get_settings.cache_clear()
    assert asyncio.run(database.get_meta("bridge_cursor")) == ""
    assert len(asyncio.run(database.untagged_conversations(10))) == 1  # mirror kept
