"""Optional HTTP API (``omi-alterego serve``). Requires ``pip install omi-alterego[api]``.

Security stance, same as the rest of the project:
  * a token is required (fail closed), sent as ``Authorization: Bearer`` or ``X-API-Token``
    (never in the URL, so it cannot end up in access logs or browser history);
  * bound to 127.0.0.1 by default; no CORS; no interactive docs or schema routes;
  * small request bodies, bounded inputs, and every response is derived data only;
  * nothing here can message anyone or call other services: it reads and updates *your*
    lists (tasks, goals, suggestions) and, for ``/v1/ask``, makes one budgeted LLM call.
"""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from . import goals as goals_mod
from . import suggestions as sugg_mod
from . import tasks as tasks_mod
from .ask import MAX_QUESTION, ask
from .config import (
    Settings,
    get_settings,
    validate_api,
    validate_common,
    validate_settings,
    validate_twin,
)
from .db import Database
from .knowledge import entity_graph, entity_salience, find_entities, search_memory
from .llm import LLMClient, build_provider
from .tags import tag_cloud

log = logging.getLogger(__name__)

API_VERSION = 1


class BodyLimit:
    """Reject request bodies above ``max_bytes`` with 413 (declared and streamed).

    A body that grows past the limit while streaming is cut off: the application is
    told the client disconnected and anything it answers is discarded, so the caller
    always sees a clean 413 (frameworks otherwise turn a failed body read into a 400).
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for key, value in scope["headers"]:
            if key == b"content-length":
                try:
                    if int(value) > self.max_bytes:
                        await self._reject(send)
                        return
                except ValueError:
                    pass
        seen = 0
        overflow = False

        async def limited() -> Message:
            nonlocal seen, overflow
            if overflow:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    overflow = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded(message: Message) -> None:
            if not overflow:
                await send(message)

        try:
            await self.app(scope, limited, guarded)
        except Exception:
            if not overflow:
                raise
        if overflow:
            await self._reject(send)

    async def _reject(self, send: Send) -> None:
        body = b'{"detail":"Request body too large"}'
        await send({"type": "http.response.start", "status": 413, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class LocalOnlyGuard:
    """Extra protection for the *tokenless* mode (local experiments only).

    Without a token any web page the user visits could otherwise call a localhost API
    (cross-site POST, or DNS rebinding). So: the Host header must be a loopback name (or
    listed in ALTEREGO_API_ALLOWED_HOSTS), and state-changing requests must not come from
    another origin. With a token configured this guard is not installed: a browser cannot
    attach the Authorization header cross-origin without a preflight the server refuses.
    """

    SAFE = {"GET", "HEAD", "OPTIONS"}

    def __init__(self, app: ASGIApp, allowed_hosts: set[str]) -> None:
        self.app = app
        self.allowed = {"127.0.0.1", "localhost", "[::1]", "::1"} | allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if hostname.lower() not in self.allowed:
            await self._deny(send, 421, "Unrecognised Host header")
            return
        if scope["method"] not in self.SAFE:
            origin = headers.get("origin")
            if origin is not None and origin.split("://", 1)[-1].lower() != host.lower():
                await self._deny(send, 403, "Cross-origin requests are not allowed")
                return
        await self.app(scope, receive, send)

    async def _deny(self, send: Send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class GoalIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    target: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    unit: str = Field(default="", max_length=20)
    deadline: str | None = Field(default=None, max_length=10)


class ProgressIn(BaseModel):
    value: float = Field(ge=0, allow_inf_nan=False)


class StatusIn(BaseModel):
    status: str = Field(pattern="^(active|done|dropped)$")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)


def create_app(settings: Settings | None = None, *, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    validate_common(settings)
    validate_api(settings)
    db = Database(settings.database_path)
    state: dict[str, Any] = {"llm": llm}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init()
        if state["llm"] is None and settings.llm_enabled:
            validate_settings(settings)
            state["llm"] = LLMClient(build_provider(settings), db, settings)
        try:
            yield
        finally:
            if state["llm"] is not None and llm is None:
                await state["llm"].aclose()

    app = FastAPI(
        title="omi-alterego", version=__version__, lifespan=lifespan,
        docs_url=None, redoc_url=None, openapi_url=None,
        redirect_slashes=False,  # a trailing slash must not redirect before authentication
    )
    if not settings.api_token.get_secret_value():
        extra = {h.strip().lower() for h in settings.api_allowed_hosts.split(",") if h.strip()}
        app.add_middleware(LocalOnlyGuard, allowed_hosts=extra)
    app.add_middleware(BodyLimit, max_bytes=settings.api_max_body_bytes)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Report where and why, never what was sent (it can hold NaN/odd values and secrets).
        errors = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})
    app.state.db, app.state.settings, app.state.llm_state = db, settings, state

    expected = settings.api_token.get_secret_value()

    async def require_auth(request: Request) -> None:
        if not expected:
            if settings.allow_insecure_no_api_token:
                return
            raise HTTPException(status_code=503, detail="Server not configured")
        auth = request.headers.get("authorization", "")
        presented = (
            auth[7:].strip() if auth.lower().startswith("bearer ")
            else request.headers.get("x-api-token", "").strip()
        )
        if not presented or not hmac.compare_digest(presented.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing token")

    router = APIRouter(prefix="/v1", dependencies=[Depends(require_auth)])

    def _llm() -> LLMClient:
        if state["llm"] is None:
            raise HTTPException(status_code=409, detail="No LLM is configured")
        return state["llm"]

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "api_version": API_VERSION}

    # ── reading ──────────────────────────────────────────────────────────────

    @router.get("/search")
    async def search(q: str = Query(min_length=1, max_length=200),
                     limit: int = Query(default=10, ge=1, le=50)) -> list[dict[str, Any]]:
        return await search_memory(db, q, limit=limit)

    @router.get("/entities")
    async def entities(match: str = Query(default="", max_length=100),
                       type: str | None = Query(default=None, max_length=20),  # noqa: A002
                       limit: int = Query(default=30, ge=1, le=200)) -> list[dict[str, Any]]:
        return await find_entities(db, match, kind=type, limit=limit)

    @router.get("/entities/{name}")
    async def entity(name: str, include_ended: bool = False) -> dict[str, Any]:
        found = await entity_graph(db, name, include_ended=include_ended)
        if found is None:
            raise HTTPException(status_code=404, detail="Not found")
        return found

    @router.get("/tags")
    async def tags(days: int = Query(default=30, ge=1, le=3650)) -> list[dict[str, Any]]:
        return await tag_cloud(db, settings, days=days, salience=await entity_salience(db))

    @router.get("/summaries")
    async def summaries(limit: int = Query(default=14, ge=1, le=366)) -> list[dict]:
        return await db.recent_summaries(limit)

    @router.get("/summaries/{day}")
    async def summary(day: str) -> dict[str, Any]:
        found = await db.get_summary(day) if len(day) == 10 else None
        if found is None:
            raise HTTPException(status_code=404, detail="Not found")
        return found

    # ── your lists ───────────────────────────────────────────────────────────

    @router.get("/tasks")
    async def list_tasks(status: str = Query(
            default="pending", pattern="^(pending|approved|done|discarded|all)$")) -> list[dict]:
        return await tasks_mod.list_tasks(db, None if status == "all" else status)

    @router.post("/tasks/{task_id}/{action}")
    async def decide_task(task_id: int, action: str) -> dict[str, Any]:
        if action not in ("approve", "discard", "done", "reopen"):
            raise HTTPException(status_code=404, detail="Unknown action")
        if not await tasks_mod.decide(db, task_id, action):
            raise HTTPException(status_code=409, detail="Not changed (unknown id or not allowed)")
        return {"status": "ok"}

    @router.get("/goals")
    async def list_goals(status: str = Query(
            default="active", pattern="^(active|done|dropped|all)$")) -> list[dict]:
        return await goals_mod.list_goals(db, None if status == "all" else status)

    @router.post("/goals", status_code=201)
    async def add_goal(body: GoalIn) -> dict[str, Any]:
        try:
            gid = await goals_mod.add_goal(
                db, body.title, description=body.description, target=body.target,
                unit=body.unit, deadline=body.deadline)
        except goals_mod.GoalError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {"id": gid}

    @router.post("/goals/{goal_id}/progress")
    async def goal_progress(goal_id: int, body: ProgressIn) -> dict[str, str]:
        if not await goals_mod.set_progress(db, goal_id, body.value):
            raise HTTPException(status_code=409, detail="Needs an active numeric goal")
        return {"status": "ok"}

    @router.post("/goals/{goal_id}/status")
    async def goal_status(goal_id: int, body: StatusIn) -> dict[str, str]:
        if not await goals_mod.set_status(db, goal_id, body.status):
            raise HTTPException(status_code=404, detail="Not found")
        return {"status": "ok"}

    @router.get("/goals/{goal_id}/notes")
    async def notes(goal_id: int) -> list[dict[str, Any]]:
        return await goals_mod.goal_notes(db, goal_id)

    @router.get("/suggestions")
    async def suggestions(include_dismissed: bool = False) -> list[dict[str, Any]]:
        return await sugg_mod.list_suggestions(db, include_dismissed)

    @router.post("/suggestions/{suggestion_id}/dismiss")
    async def dismiss(suggestion_id: int) -> dict[str, str]:
        if not await sugg_mod.dismiss(db, suggestion_id):
            raise HTTPException(status_code=404, detail="Not found")
        return {"status": "ok"}

    # ── ask (one budgeted LLM call) ──────────────────────────────────────────

    @router.post("/ask")
    async def ask_endpoint(body: AskIn) -> dict[str, Any]:
        result = await ask(db, _llm(), settings, body.question)
        if result.status == "quota":
            raise HTTPException(status_code=429, detail=result.answer)
        if result.status == "failed":
            raise HTTPException(status_code=502, detail=result.answer)
        return {"answer": result.answer, "grounded": result.grounded,
                "citations": result.citations, "status": result.status}

    if settings.twin_enabled:
        validate_twin(settings)
        from .twin_api import build_twin_router

        router.include_router(
            build_twin_router(db, settings, require_auth, get_llm=lambda: state["llm"])
        )
    app.include_router(router)
    return app


def serve() -> None:  # pragma: no cover - thin wrapper around uvicorn
    import uvicorn

    settings = get_settings()
    app = create_app(settings)
    logging.basicConfig(level=settings.log_level.upper())
    # Access logs stay off: they would record request lines for every call.
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, access_log=False)


