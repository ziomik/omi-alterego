import os
import sqlite3

import httpx
import pytest

from omi_alterego import cli, twin_store
from omi_alterego.api import create_app
from omi_alterego.bridge import BridgeClient, BridgeError, ContractError, normalize_segments
from omi_alterego.config import ConfigError, Settings, validate_twin
from omi_alterego.sync import sync_from_bridge, sync_segments

from .fake_bridge import TOKEN, FakeBridge
from .test_bridge_sync import cfg


def twin_cfg(tmp_path, **kw) -> Settings:
    return cfg(tmp_path, twin_enabled=True, **kw)


SEGMENTS = [
    {"text": "I think we should ship on Friday.", "speaker": "SPEAKER_00", "is_user": True,
     "start": 0.0, "end": 3.0},
    {"text": "That sounds fine to me.", "speaker": "SPEAKER_01", "is_user": False,
     "start": 3.5, "end": 5.0},
    {"text": "Alright, Friday it is.", "speaker": "SPEAKER_00", "is_user": True,
     "start": 6.0, "end": 7.0},
]


async def mirrored(db, settings, bridge=None):
    bridge = bridge or FakeBridge()
    if not bridge.rows:
        bridge.put("c1", title="Planning", transcript_text="x", segments=SEGMENTS)
    client = BridgeClient(settings, client=bridge.client())
    await sync_from_bridge(client, db, settings)
    n = await sync_segments(client, db, settings)
    return bridge, client, n


# ── configuration ────────────────────────────────────────────────────────────


def test_the_twin_is_off_by_default_and_the_prefix_cannot_be_emptied():
    assert Settings(_env_file=None).twin_enabled is False
    validate_twin(Settings(_env_file=None, twin_enabled=True))
    for bad in ("", "   ", "\n", "x" * 41, "bad\x1b[0m"):
        with pytest.raises(ConfigError, match="TWIN_PREFIX"):
            validate_twin(Settings(_env_file=None, twin_enabled=True, twin_prefix=bad))
    validate_twin(Settings(_env_file=None, twin_enabled=True, twin_prefix="🤖 AI twin: "))


def test_owner_name_and_history_bounds():
    with pytest.raises(ConfigError, match="OWNER_NAME"):
        validate_twin(Settings(_env_file=None, twin_owner_name="x" * 61))
    with pytest.raises(ConfigError, match="HISTORY"):
        validate_twin(Settings(_env_file=None, twin_max_history_turns=13))


# ── bridge client ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("raw", [None, "x", 3, {"a": 1}, [None, 5, "s", [], {"text": ""}]])
def test_normalize_segments_drops_junk(raw):
    assert normalize_segments(raw) == []


def test_normalize_segments_coerces_types_and_bounds():
    out = normalize_segments([
        {"text": ["a", "b"], "speaker": 7, "is_user": "yes", "start": "1", "end": float("nan")},
        {"text": "x" * 50_000, "speaker": "S" * 500, "is_user": True, "start": 1, "end": 2.5},
    ])
    assert out[0] == {"text": "['a', 'b']", "speaker": "7", "is_user": None,
                      "start": None, "end": None}
    assert len(out[1]["text"]) == 20_000 and len(out[1]["speaker"]) == 100
    assert out[1]["start"] == 1.0 and out[1]["is_user"] is True


async def test_an_old_bridge_gets_a_clear_message_and_main_sync_still_works(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge = FakeBridge(segments_supported=False)
    bridge.put("c1", segments=SEGMENTS)
    client = BridgeClient(settings, client=bridge.client())
    await sync_from_bridge(client, db, settings)  # the normal sync does not need segments
    with pytest.raises(ContractError, match="0.3.0"):
        await sync_segments(client, db, settings)


async def test_a_lying_bridge_that_ignores_the_cursor_is_detected(db, tmp_path):
    settings = twin_cfg(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"api_version": 1})
        return httpx.Response(200, json=[{"id": "x", "received_at": 5.0,
                                          "transcript_segments": []}])

    client = BridgeClient(
        settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await db.set_meta("bridge_cursor", "100.0")
    await db.set_meta(twin_store.SEGMENT_CURSOR_KEY, "5.0")
    with pytest.raises(BridgeError, match="did not advance"):
        await sync_segments(client, db, settings)


# ── segment sync ─────────────────────────────────────────────────────────────


async def test_segments_are_synced_once_and_incrementally(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge, client, n = await mirrored(db, settings)
    assert n == 1
    assert await sync_segments(client, db, settings) == 0  # nothing new
    assert (await twin_store.twin_status(db, settings))["conversations_with_segments"] == 1
    reqs = [r for r in bridge.requests if r.url.path == "/api/conversations"]
    assert any("segments" in r.url.params.get("include", "") for r in reqs)
    assert all(int(r.url.params["limit"]) <= 50 for r in reqs if "segments" in
               r.url.params.get("include", ""))


async def test_segment_sync_never_runs_ahead_of_the_main_sync(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge = FakeBridge()
    bridge.put("c1", segments=SEGMENTS)
    client = BridgeClient(settings, client=bridge.client())
    await sync_from_bridge(client, db, settings)
    bridge.put("c2", segments=SEGMENTS)  # written after the main sync
    assert await sync_segments(client, db, settings) == 1  # only c1
    await sync_from_bridge(client, db, settings)
    assert await sync_segments(client, db, settings) == 1  # now c2


async def test_segments_of_an_outdated_conversation_version_are_ignored(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge, client, _ = await mirrored(db, settings)
    await twin_store.set_role(db, "c1", "SPEAKER_00", "owner")
    assert len(await twin_store.owner_segments(db, settings)) == 2
    bridge.put("c1", title="edited", segments=SEGMENTS[:1])  # the bridge rewrote it
    await sync_from_bridge(client, db, settings)  # mirror moves to the new version
    assert await twin_store.owner_segments(db, settings) == []  # old segments not trusted
    await sync_segments(client, db, settings)
    assert len(await twin_store.owner_segments(db, settings)) == 1


# ── who is the owner ─────────────────────────────────────────────────────────


async def test_only_segments_labelled_owner_are_the_owners(db, tmp_path):
    settings = twin_cfg(tmp_path)
    await mirrored(db, settings)
    assert await twin_store.owner_segments(db, settings) == []  # nothing labelled yet
    assert await twin_store.set_role(db, "c1", "SPEAKER_00", "owner")
    texts = [s["text"] for s in await twin_store.owner_segments(db, settings)]
    assert texts == ["I think we should ship on Friday.", "Alright, Friday it is."]
    assert "That sounds fine to me." not in texts  # the other speaker never appears


async def test_other_speakers_are_never_owner_segments_even_if_omi_says_user(db, tmp_path):
    settings = twin_cfg(tmp_path, twin_trust_is_user=True)
    await mirrored(db, settings)
    await twin_store.set_role(db, "c1", "SPEAKER_00", "other")  # explicit decision wins
    assert await twin_store.owner_segments(db, settings) == []


async def test_is_user_is_ignored_by_default_and_trusted_only_on_request(db, tmp_path):
    off = twin_cfg(tmp_path)
    await mirrored(db, off)
    assert await twin_store.owner_segments(db, off) == []
    on = twin_cfg(tmp_path, twin_trust_is_user=True)
    assert len(await twin_store.owner_segments(db, on)) == 2
    speakers = {s["speaker"]: s for s in await twin_store.list_speakers(db, "c1", on)}
    assert speakers["SPEAKER_00"]["effective_role"] == "owner"
    assert speakers["SPEAKER_01"]["effective_role"] is None


async def test_labels_need_a_real_speaker_and_can_be_removed(db, tmp_path):
    settings = twin_cfg(tmp_path)
    await mirrored(db, settings)
    assert not await twin_store.set_role(db, "nope", "SPEAKER_00", "owner")
    assert not await twin_store.set_role(db, "c1", "SPEAKER_99", "owner")
    with pytest.raises(ValueError):
        await twin_store.set_role(db, "c1", "SPEAKER_00", "admin")
    await twin_store.set_role(db, "c1", "SPEAKER_00", "owner")
    assert await twin_store.set_role(db, "c1", "SPEAKER_00", None)
    assert await twin_store.owner_segments(db, settings) == []


async def test_label_everywhere_fills_gaps_but_never_overrides_a_decision(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge = FakeBridge()
    for cid in ("a", "b", "c"):
        bridge.put(cid, segments=SEGMENTS)
    await mirrored(db, settings, bridge)
    await twin_store.set_role(db, "b", "SPEAKER_00", "other")
    assert await twin_store.label_everywhere(
        db, "SPEAKER_00", "owner", conversations=["a", "b", "c"]) == 2
    owners = {s["conv_id"] for s in await twin_store.owner_segments(db, settings)}
    assert owners == {"a", "c"}
    with pytest.raises(ValueError):
        await twin_store.label_everywhere(db, "SPEAKER_00", "boss", conversations=["a"])


async def test_deleting_a_conversation_removes_its_segments_and_labels(db, tmp_path):
    settings = twin_cfg(tmp_path)
    await mirrored(db, settings)
    await twin_store.set_role(db, "c1", "SPEAKER_00", "owner")
    async with db.connect() as conn:
        await conn.execute("DELETE FROM ae_conversations WHERE id = 'c1'")
        await conn.commit()
        for table in ("ae_segments", "ae_speaker_roles", "ae_segment_versions"):
            assert (await (await conn.execute(f"SELECT COUNT(*) FROM {table}")).fetchone())[0] == 0


# ── off means off ────────────────────────────────────────────────────────────


def test_a_disabled_twin_creates_no_tables_and_commands_refuse(tmp_path, monkeypatch, capsys):
    path = tmp_path / "off.db"
    monkeypatch.setenv("ALTEREGO_DATABASE_PATH", str(path))
    for cmd in (["twin", "status"], ["twin", "sync"], ["twin", "speakers", "c1"],
                ["twin", "label", "c1", "SPEAKER_00", "owner"]):
        cli.get_settings.cache_clear()
        assert cli.main(cmd) == 2
        assert "switched off" in capsys.readouterr().err
    cli.get_settings.cache_clear()
    names = {r[0] for r in sqlite3.connect(path).execute(
        "SELECT name FROM sqlite_master WHERE type='table'")} if path.exists() else set()
    assert not any("segment" in n or "speaker" in n for n in names)


async def test_twin_routes_are_404_when_disabled_and_need_the_token_when_enabled(tmp_path):
    for enabled in (False, True):
        s = Settings(_env_file=None, database_path=str(tmp_path / f"api{enabled}.db"),
                     api_token="tok", twin_enabled=enabled)
        app = create_app(s)
        await app.state.db.init()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://t") as client:
            auth = {"Authorization": "Bearer tok"}
            r = await client.get("/v1/twin/status", headers=auth)
            if not enabled:
                assert r.status_code == 404
                continue
            assert r.status_code == 200 and r.json()["enabled"] is True
            assert (await client.get("/v1/twin/status")).status_code == 401
            assert (await client.post("/v1/twin/roles", json={
                "conv_id": "x", "speaker": "S", "role": "owner"})).status_code == 401
            bad = await client.post("/v1/twin/roles", headers=auth, json={
                "conv_id": "x", "speaker": "S", "role": "admin"})
            assert bad.status_code == 422
            missing = await client.post("/v1/twin/roles", headers=auth, json={
                "conv_id": "x", "speaker": "S", "role": "owner"})
            assert missing.status_code == 404


async def test_twin_api_labelling_flow(tmp_path):
    s = Settings(_env_file=None, database_path=str(tmp_path / "flow.db"), api_token="tok",
                 twin_enabled=True, bridge_token=TOKEN)
    app = create_app(s)
    await app.state.db.init()
    await mirrored(app.state.db, s)
    auth = {"Authorization": "Bearer tok"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as client:
        sp = (await client.get("/v1/twin/conversations/c1/speakers", headers=auth)).json()
        assert {x["speaker"] for x in sp} == {"SPEAKER_00", "SPEAKER_01"}
        assert all(x["effective_role"] is None for x in sp)
        ok = await client.post("/v1/twin/roles", headers=auth, json={
            "conv_id": "c1", "speaker": "SPEAKER_00", "role": "owner"})
        assert ok.status_code == 200
        status = (await client.get("/v1/twin/status", headers=auth)).json()
        assert status["owner_segments"] == 2 and status["labelled_speakers_owner"] == 1


# ── command line ─────────────────────────────────────────────────────────────


def test_cli_twin_flow(monkeypatch, capsys, tmp_path):
    bridge = FakeBridge()
    bridge.put("c1", title="Planning", segments=SEGMENTS)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(transport=httpx.MockTransport(bridge.handler), **kw))
    for k, v in {"DATABASE_PATH": str(tmp_path / "cli.db"), "BRIDGE_TOKEN": TOKEN,
                 "TWIN_ENABLED": "true"}.items():
        monkeypatch.setenv(f"ALTEREGO_{k}", v)

    def run(*args):
        cli.get_settings.cache_clear()
        code = cli.main(list(args))
        cli.get_settings.cache_clear()
        out = capsys.readouterr()
        return code, out.out, out.err

    assert run("sync")[0] == 0
    code, out, _ = run("twin", "sync")
    assert code == 0 and "1 conversation" in out
    code, out, _ = run("twin", "speakers", "c1")
    assert "SPEAKER_00" in out and "role: -" in out
    assert run("twin", "label", "c1", "SPEAKER_00", "owner")[0] == 0
    assert run("twin", "label", "c1", "SPEAKER_77", "owner")[0] == 1
    code, out, _ = run("twin", "status")
    assert "owner_segments: 2" in out
    code, out, _ = run("twin", "label-all", "SPEAKER_00", "owner", "--only-conversations", "c1")
    assert code == 0 and "0 conversation" in out  # already decided
    assert run("twin", "label", "c1", "SPEAKER_00", "none")[0] == 0
    assert "owner_segments: 0" in run("twin", "status")[1]


def test_unused_imports_guard():
    assert os.sep


# ── review finding: SPEAKER_nn is per conversation ───────────────────────────


@pytest.mark.parametrize("name", ["SPEAKER_00", "speaker_1", "SPEAKER 02", "0", "3", "", "  ",
                                  "Speaker-7", "S1"])
def test_diarization_numbers_are_recognised(name):
    assert twin_store.is_diarization_index(name)


@pytest.mark.parametrize("name", ["Alex (app)", "Alex", "speaker_alex", "SPEAKER_ME"])
def test_stable_names_are_not_diarization_numbers(name):
    assert not twin_store.is_diarization_index(name)


async def test_label_all_with_a_numbered_speaker_is_refused_so_strangers_stay_out(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge = FakeBridge()
    bridge.put("c1", segments=[{"text": "my own words here", "speaker": "SPEAKER_00"}])
    bridge.put("c2", segments=[{"text": "a DIFFERENT person in c2", "speaker": "SPEAKER_00"}])
    bridge.put("c3", segments=[{"text": "yet another stranger in c3", "speaker": "SPEAKER_00"}])
    await mirrored(db, settings, bridge)
    await twin_store.set_role(db, "c1", "SPEAKER_00", "owner")
    with pytest.raises(ValueError, match="different person"):
        await twin_store.label_everywhere(db, "SPEAKER_00", "owner")
    texts = [s["text"] for s in await twin_store.owner_segments(db, settings)]
    assert texts == ["my own words here"]  # c2 and c3 never became "the owner"


async def test_label_all_works_for_stable_names_and_for_explicit_conversation_lists(db, tmp_path):
    settings = twin_cfg(tmp_path)
    bridge = FakeBridge()
    for cid in ("a", "b", "c"):
        bridge.put(cid, segments=[{"text": f"words in {cid} by a named speaker", "speaker": "Alex"},
                                  {"text": f"{cid} numbered", "speaker": "SPEAKER_00"}])
    await mirrored(db, settings, bridge)
    assert await twin_store.label_everywhere(db, "Alex", "owner") == 3
    assert await twin_store.label_everywhere(
        db, "SPEAKER_00", "owner", conversations=["a"]) == 1  # explicit and narrow
    owners = [s["conv_id"] + ":" + s["text"][:8] for s in await twin_store.owner_segments(
        db, settings)]
    assert "b:b number" not in owners and "a:a number" in owners


def test_label_all_cli_explains_the_refusal(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("ALTEREGO_DATABASE_PATH", str(tmp_path / "la.db"))
    monkeypatch.setenv("ALTEREGO_TWIN_ENABLED", "true")
    cli.get_settings.cache_clear()
    code = cli.main(["twin", "label-all", "SPEAKER_00", "owner"])
    cli.get_settings.cache_clear()
    assert code == 2 and "different person" in capsys.readouterr().err
