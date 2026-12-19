"""Provider interface and errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    """A provider call failed. Messages never contain credentials."""


class LLMOutputError(LLMError):
    """The model answered, but not in the shape we asked for."""


class QuotaExceeded(LLMError):
    """The daily call budget (ALTEREGO_MAX_LLM_CALLS_PER_DAY) is used up."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    name: str

    async def complete(
        self, system: str, user: str, *, max_tokens: int, json_mode: bool = False
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...
