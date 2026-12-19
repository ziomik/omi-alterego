"""HTTP routes of the opt-in twin. Mounted only when ``ALTEREGO_TWIN_ENABLED=true``."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import twin_chat, twin_profile, twin_store
from .config import Settings
from .db import Database


class RoleIn(BaseModel):
    conv_id: str = Field(min_length=1, max_length=200)
    speaker: str = Field(max_length=100)
    role: str = Field(pattern="^(owner|other|none)$")


class ItemIn(BaseModel):
    section: str = Field(pattern="^(style|topics|opinions|facts|habits)$")
    text: str = Field(min_length=1, max_length=twin_profile.MAX_ITEM_TEXT)


class TurnIn(BaseModel):
    role: str = Field(pattern="^(user|twin)$")
    text: str = Field(max_length=500)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    history: list[TurnIn] = Field(default_factory=list, max_length=24)


class ItemEdit(BaseModel):
    text: str = Field(min_length=1, max_length=twin_profile.MAX_ITEM_TEXT)


def build_twin_router(
    db: Database, settings: Settings, auth: Any, get_llm: Any = None
) -> APIRouter:
    router = APIRouter(prefix="/twin", dependencies=[Depends(auth)])

    @router.get("/status")
    async def status() -> dict[str, Any]:
        await twin_store.ensure_twin_schema(db)
        return {
            "enabled": True,
            "trust_is_user": settings.twin_trust_is_user,
            **await twin_store.twin_status(db, settings),
        }

    @router.get("/conversations/{conv_id}/speakers")
    async def speakers(conv_id: str) -> list[dict[str, Any]]:
        await twin_store.ensure_twin_schema(db)
        return await twin_store.list_speakers(db, conv_id, settings)

    @router.post("/roles")
    async def set_role(body: RoleIn) -> dict[str, str]:
        await twin_store.ensure_twin_schema(db)
        role = None if body.role == "none" else body.role
        if not await twin_store.set_role(db, body.conv_id, body.speaker, role):
            raise HTTPException(status_code=404, detail="Unknown conversation or speaker")
        return {"status": "ok"}

    # ── the profile: the owner sees, edits and deletes everything ────────────

    @router.get("/profile")
    async def profile(section: str | None = None) -> list[dict[str, Any]]:
        try:
            return await twin_profile.list_items(db, section)
        except twin_profile.ProfileError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @router.post("/profile", status_code=201)
    async def add_item(body: ItemIn) -> dict[str, int]:
        try:
            return {"id": await twin_profile.add_item(db, body.section, body.text)}
        except twin_profile.ProfileError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @router.patch("/profile/{item_id}")
    async def edit_item(item_id: int, body: ItemEdit) -> dict[str, str]:
        if not await twin_profile.edit_item(db, item_id, body.text):
            raise HTTPException(status_code=404, detail="Not found")
        return {"status": "ok"}

    @router.delete("/profile/{item_id}")
    async def delete_item(item_id: int) -> dict[str, str]:
        if not await twin_profile.delete_item(db, item_id):
            raise HTTPException(status_code=404, detail="Not found")
        return {"status": "ok"}

    @router.delete("/profile")
    async def clear(confirm: str = "") -> dict[str, int]:
        if confirm != "yes":
            raise HTTPException(status_code=422, detail="Pass ?confirm=yes to delete everything")
        return {"deleted": await twin_profile.clear_profile(db)}

    @router.post("/profile/build")
    async def build(force: bool = False) -> dict[str, Any]:
        llm = get_llm() if get_llm else None
        if llm is None:
            raise HTTPException(status_code=409, detail="No LLM is configured")
        result = await twin_profile.build_profile(db, llm, settings, force=force)
        if result["status"] == "quota":
            raise HTTPException(status_code=429, detail="The daily LLM budget is used up")
        if result["status"] == "failed":
            raise HTTPException(status_code=502, detail="The model could not build the profile")
        return result

    # ── talk to the twin ────────────────────────────────────────────────────

    @router.post("/chat")
    async def chat(body: ChatIn) -> dict[str, Any]:
        llm = get_llm() if get_llm else None
        if llm is None:
            raise HTTPException(status_code=409, detail="No LLM is configured")
        await twin_store.ensure_twin_schema(db)
        result = await twin_chat.talk(
            db, llm, settings, body.message, [t.model_dump() for t in body.history])
        if result.status == "quota":
            raise HTTPException(status_code=429, detail=result.answer)
        if result.status == "failed":
            raise HTTPException(status_code=502, detail=result.answer)
        return result.as_dict()

    return router
