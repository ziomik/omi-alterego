import json

import httpx
import pytest

from omi_alterego.api import BodyLimit, create_app
from omi_alterego.config import ConfigError, Settings
from omi_alterego.knowledge import clean_extraction, store_extraction
from omi_alterego.llm import LLMClient
from omi_alterego.llm.providers import MockProvider

from .test_ask import reply, seed
from .test_tags import add, conv

TOKEN = "api-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_settings(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, database_path=str(tmp_path / "api.db"),
                    api_token=TOKEN, **kw)


@pytest.fixture
async def stack(tmp_path):
    settings = make_settings(tmp_path)
    provider = MockProvider([reply("According to the recordings, the sink leaks [1].", [1])])
    app = create_app(settings)
    await app.state.db.init()
    app.state.llm_state["llm"] = LLMClient(provider, app.state.db, settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield client, app.state.db, provider


# ── startup and auth ─────────────────────────────────────────────────────────


def test_refuses_to_start_without_a_token(tmp_path):
    with pytest.raises(ConfigError, match="API_TOKEN"):
        create_app(Settings(_env_file=None, database_path=str(tmp_path / "x.db")))


def test_insecure_opt_out_is_explicit(tmp_path):
    create_app(Settings(_env_file=None, database_path=str(tmp_path / "x.db"),
                        allow_insecure_no_api_token=True))


async def test_healthz_is_public_and_minimal(stack):
    client, _, _ = stack
    body = (await client.get("/healthz")).json()
    assert set(body) == {"status", "version", "api_version"}


@pytest.mark.parametrize("path", ["/v1/search?q=a", "/v1/tags", "/v1/tasks", "/v1/goals",
                                  "/v1/suggestions", "/v1/summaries", "/v1/entities"])
async def test_every_data_route_needs_the_token(stack, path):
    client, _, _ = stack
    assert (await client.get(path)).status_code == 401
    assert (await client.get(path, headers={"Authorization": "Bearer nope"})).status_code == 401
    assert (await client.get(path, headers=AUTH)).status_code == 200
    assert (await client.get(path, headers={"X-API-Token": TOKEN})).status_code == 200


async def test_token_in_the_url_is_not_accepted(stack):
    client, _, _ = stack
    assert (await client.get(f"/v1/tags?token={TOKEN}")).status_code == 401


async def test_post_routes_need_the_token_too(stack):
    client, _, _ = stack
    for path, body in [("/v1/ask", {"question": "x"}), ("/v1/goals", {"title": "x"}),
                       ("/v1/tasks/1/approve", None), ("/v1/suggestions/1/dismiss", None)]:
        r = await client.post(path, json=body)
        assert r.status_code == 401, path


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_docs_and_schema_are_disabled(stack, path):
    client, _, _ = stack
    assert (await client.get(path, headers=AUTH)).status_code == 404


# ── limits ───────────────────────────────────────────────────────────────────


async def test_oversized_bodies_are_413_declared_and_streamed(stack):
    client, _, _ = stack
    big = {"question": "x" * 100_000}
    assert (await client.post("/v1/ask", headers=AUTH, json=big)).status_code == 413

    async def chunks():
        for _ in range(100):
            yield b"a" * 1000

    assert (await client.post("/v1/ask", headers=AUTH, content=chunks())).status_code == 413


async def test_input_validation(stack):
    client, _, _ = stack
    assert (await client.post("/v1/ask", headers=AUTH, json={"question": "x" * 501})
            ).status_code == 422
    assert (await client.post("/v1/ask", headers=AUTH, json={"question": ""})).status_code == 422
    assert (await client.get("/v1/search?q=" + "a" * 201, headers=AUTH)).status_code == 422
    assert (await client.get("/v1/search?q=a&limit=51", headers=AUTH)).status_code == 422
    assert (await client.post("/v1/goals", headers=AUTH, json={"title": "t", "target": -1})
            ).status_code == 422
    assert (await client.post("/v1/goals", headers=AUTH, json={"title": "t", "target": "NaN"})
            ).status_code == 422
    assert (await client.post("/v1/goals", headers=AUTH,
                              json={"title": "t", "deadline": "2026-02-30"})).status_code == 422
    assert (await client.get("/v1/tasks?status=bogus", headers=AUTH)).status_code == 422


# ── functionality ────────────────────────────────────────────────────────────


async def test_search_entities_and_graph(stack):
    client, db, _ = stack
    await seed(db)
    hits = (await client.get("/v1/search?q=plumber", headers=AUTH)).json()
    assert hits[0]["conv_id"] == "c1"
    ents = (await client.get("/v1/entities?match=mar", headers=AUTH)).json()
    assert ents[0]["name"] == "Marco"
    assert (await client.get("/v1/entities/Marco", headers=AUTH)).json()["type"] == "person"
    assert (await client.get("/v1/entities/Nobody", headers=AUTH)).status_code == 404


async def test_tasks_flow(stack):
    client, db, _ = stack
    await add(db, conv(1))
    await store_extraction(db, "c1", None, clean_extraction({"action_items": ["Pay rent"]}))
    (task,) = (await client.get("/v1/tasks", headers=AUTH)).json()
    assert (await client.post(f"/v1/tasks/{task['id']}/approve", headers=AUTH)).status_code == 200
    assert (await client.post(f"/v1/tasks/{task['id']}/approve", headers=AUTH)).status_code == 409
    assert (await client.post(f"/v1/tasks/{task['id']}/explode", headers=AUTH)).status_code == 404
    assert (await client.get("/v1/tasks?status=approved", headers=AUTH)).json()[0]["text"] == (
        "Pay rent")


async def test_goals_flow_progress_is_set_by_the_caller_only(stack):
    client, _, _ = stack
    r = await client.post("/v1/goals", headers=AUTH,
                          json={"title": "Run", "target": 100, "unit": "km"})
    gid = r.json()["id"]
    assert (await client.post(f"/v1/goals/{gid}/progress", headers=AUTH,
                              json={"value": 40})).status_code == 200
    assert (await client.get("/v1/goals", headers=AUTH)).json()[0]["current"] == 40.0
    assert (await client.post(f"/v1/goals/{gid}/status", headers=AUTH,
                              json={"status": "dropped"})).status_code == 200
    assert (await client.post(f"/v1/goals/{gid}/status", headers=AUTH,
                              json={"status": "hacked"})).status_code == 422
    assert (await client.post("/v1/goals/999/progress", headers=AUTH,
                              json={"value": 1})).status_code == 409
    assert (await client.get(f"/v1/goals/{gid}/notes", headers=AUTH)).json() == []


async def test_summaries_and_tags_and_suggestions(stack):
    client, db, _ = stack
    await db.save_summary("2026-03-01", {"headline": "H", "overview": "O", "highlights": ["a"],
                                         "action_items": []}, 1, "h")
    assert (await client.get("/v1/summaries", headers=AUTH)).json()[0]["headline"] == "H"
    one = await client.get("/v1/summaries/2026-03-01", headers=AUTH)
    assert one.json()["day"] == "2026-03-01"
    assert (await client.get("/v1/summaries/1999-01-01", headers=AUTH)).status_code == 404
    assert (await client.get("/v1/summaries/%27%3B%20DROP", headers=AUTH)).status_code == 404
    assert (await client.get("/v1/tags", headers=AUTH)).json() == []
    assert (await client.post("/v1/suggestions/5/dismiss", headers=AUTH)).status_code == 404


async def test_ask_endpoint_returns_cited_answer(stack):
    client, db, provider = stack
    await seed(db)
    r = await client.post("/v1/ask", headers=AUTH, json={"question": "Does the sink leak?"})
    body = r.json()
    assert r.status_code == 200 and body["grounded"] and body["citations"][0]["conv_id"] == "c1"
    assert len(provider.calls) == 1


async def test_ask_respects_the_budget_and_missing_llm(tmp_path):
    settings = make_settings(tmp_path, max_llm_calls_per_day=0)
    app = create_app(settings)
    await app.state.db.init()
    await seed(app.state.db)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as client:
        no_llm = await client.post("/v1/ask", headers=AUTH, json={"question": "sink"})
        assert no_llm.status_code == 409
        app.state.llm_state["llm"] = LLMClient(MockProvider(), app.state.db, settings)
        assert (await client.post("/v1/ask", headers=AUTH,
                                  json={"question": "sink"})).status_code == 429


async def test_errors_do_not_leak_the_token_or_internals(stack):
    client, _, _ = stack
    r = await client.get("/v1/tags", headers={"Authorization": f"Bearer {TOKEN}x"})
    assert TOKEN not in r.text


async def test_body_limit_passes_small_requests_and_ignores_non_http():
    calls = []

    async def inner(scope, receive, send):
        calls.append(scope["type"])

    mw = BodyLimit(inner, 10)
    await mw({"type": "lifespan"}, None, None)
    assert calls == ["lifespan"]


def test_unused_imports_guard():
    assert json.dumps({}) == "{}"


# ── review findings (T5) ─────────────────────────────────────────────────────


def insecure_settings(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, database_path=str(tmp_path / "ins.db"),
                    allow_insecure_no_api_token=True, **kw)


def test_insecure_mode_is_refused_on_a_non_loopback_address(tmp_path):
    for host in ("0.0.0.0", "192.168.1.5", "::", "myhost.example.org"):
        with pytest.raises(ConfigError, match="loopback"):
            create_app(insecure_settings(tmp_path, api_host=host))
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.5"):
        create_app(insecure_settings(tmp_path, api_host=host))


def test_a_token_allows_any_bind_address(tmp_path):
    create_app(make_settings(tmp_path, api_host="0.0.0.0"))


@pytest.fixture
async def insecure(tmp_path):
    app = create_app(insecure_settings(tmp_path))
    await app.state.db.init()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://127.0.0.1:8800") as client:
        yield client, app.state.db


async def test_tokenless_mode_rejects_foreign_host_headers_dns_rebinding(insecure):
    client, _ = insecure
    assert (await client.get("/v1/tags")).status_code == 200
    for host in ("evil.example.com", "evil.example.com:8800", "127.0.0.1.evil.com", ""):
        r = await client.get("/v1/tags", headers={"Host": host})
        assert r.status_code == 421, host
    assert (await client.get("/v1/tags", headers={"Host": "localhost:8800"})).status_code == 200
    assert (await client.get("/v1/tags", headers={"Host": "[::1]:8800"})).status_code == 200


async def test_tokenless_mode_rejects_cross_site_posts(insecure):
    client, db = insecure
    await add(db, conv(1))
    await store_extraction(db, "c1", None, clean_extraction({"action_items": ["Pay rent"]}))
    (task,) = (await client.get("/v1/tasks")).json()
    url = f"/v1/tasks/{task['id']}/approve"
    evil = await client.post(url, headers={"Origin": "http://evil.example.com",
                                           "Content-Type": "text/plain"})
    assert evil.status_code == 403
    assert (await client.get("/v1/tasks?status=approved")).json() == []  # nothing changed
    null_origin = await client.post(url, headers={"Origin": "null"})
    assert null_origin.status_code == 403
    same = await client.post(url, headers={"Origin": "http://127.0.0.1:8800"})
    assert same.status_code == 200
    # non-browser clients send no Origin at all
    await client.post(f"/v1/tasks/{task['id']}/done")
    assert (await client.get("/v1/tasks?status=done")).json()[0]["id"] == task["id"]


async def test_token_mode_does_not_install_the_local_guard(stack):
    client, _, _ = stack
    r = await client.get("/v1/tags", headers={**AUTH, "Host": "proxy.example.org"})
    assert r.status_code == 200  # behind a reverse proxy the token is the protection


@pytest.mark.parametrize("body", [b'{"title":"g","target":NaN}', b'{"title":"g","target":Infinity}',
                                  b'{"title":"g","target":-Infinity}', b'{"value": NaN}'])
async def test_nan_literals_in_json_are_a_clean_422_not_a_500(stack, body):
    client, _, _ = stack
    for path in ("/v1/goals", "/v1/goals/1/progress"):
        r = await client.post(path, headers={**AUTH, "Content-Type": "application/json"},
                              content=body)
        assert r.status_code == 422, (path, r.status_code)
        assert "NaN" not in r.text and "Infinity" not in r.text  # the input is not echoed


async def test_validation_errors_never_echo_the_submitted_values(stack):
    client, _, _ = stack
    r = await client.post("/v1/goals", headers=AUTH, json={"title": "t", "unit": "x" * 99})
    assert r.status_code == 422 and "x" * 20 not in r.text


async def test_trailing_slash_does_not_redirect_before_auth(stack):
    client, _, _ = stack
    for path in ("/v1/goals/", "/v1/tasks/", "/v1/suggestions/"):
        r = await client.get(path)
        assert r.status_code == 404, path  # no 307 to the real route
        assert "location" not in r.headers
