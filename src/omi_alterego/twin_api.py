"""HTTP routes of the opt-in twin. Mounted only when ``ALTEREGO_TWIN_ENABLED=true``."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import twin_store
from .config import Settings
from .db import Database


class RoleIn(BaseModel):
    conv_id: str = Field(min_length=1, max_length=200)
    speaker: str = Field(max_length=100)
    role: str = Field(pattern="^(owner|other|none)$")


def build_twin_router(db: Database, settings: Settings, auth: Any) -> APIRouter:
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

    return router
