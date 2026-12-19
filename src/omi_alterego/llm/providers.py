"""Concrete providers: Anthropic, OpenAI-compatible (OpenAI, Ollama, vLLM, ...) and a test mock.

Only ``httpx`` is used (no vendor SDKs). The API key goes into a request header
and nowhere else: it is not logged and not included in any error message.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from pydantic import SecretStr

from .base import LLMError, LLMResponse

ANTHROPIC_VERSION = "2023-06-01"


def _error_from_response(provider: str, resp: httpx.Response) -> LLMError:
    # Status code only. Nothing from the server's reply (headers, body, error
    # fields) is copied into the message: a misbehaving or hostile endpoint
    # could echo the credentials back.
    return LLMError(f"{provider} returned HTTP {resp.status_code}")


class _HttpProvider:
    name = "base"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | SecretStr = "",
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        # Kept as SecretStr until the moment it goes into a header.
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._http = client or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, headers: dict[str, str], body: dict[str, Any]) -> Any:
        try:
            resp = await self._http.post(self.base_url + path, headers=headers, json=body)
        except httpx.TimeoutException:
            raise LLMError(f"{self.name} request timed out") from None
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.name} request failed: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            raise _error_from_response(self.name, resp)
        try:
            return resp.json()
        except ValueError:
            raise LLMError(f"{self.name} returned a non-JSON response") from None


class AnthropicProvider(_HttpProvider):
    name = "anthropic"

    async def complete(
        self, system: str, user: str, *, max_tokens: int, json_mode: bool = False
    ) -> LLMResponse:
        headers = {
            "x-api-key": self._api_key.get_secret_value(),
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = await self._post("/v1/messages", headers, body)
        try:
            blocks = data["content"]
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            usage = data.get("usage") or {}
            return LLMResponse(
                text, int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
            )
        except (KeyError, TypeError, AttributeError, ValueError):
            raise LLMError("anthropic returned an unexpected response shape") from None


class OpenAICompatProvider(_HttpProvider):
    """Any server speaking ``POST {base_url}/chat/completions`` (OpenAI, Ollama, vLLM, ...)."""

    name = "openai"

    async def complete(
        self, system: str, user: str, *, max_tokens: int, json_mode: bool = False
    ) -> LLMResponse:
        headers = {"content-type": "application/json"}
        key = self._api_key.get_secret_value()
        if key:
            headers["authorization"] = f"Bearer {key}"
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = await self._post("/chat/completions", headers, body)
        try:
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
            return LLMResponse(
                str(text),
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise LLMError(f"{self.name} returned an unexpected response shape") from None


class OllamaProvider(OpenAICompatProvider):
    name = "ollama"


class MockProvider:
    """Deterministic provider for tests: replies come from a list or a callable."""

    name = "mock"

    def __init__(self, replies: list[str] | Callable[[str, str], str] | None = None) -> None:
        self._replies = replies if replies is not None else ["{}"]
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self, system: str, user: str, *, max_tokens: int, json_mode: bool = False
    ) -> LLMResponse:
        self.calls.append(
            {"system": system, "user": user, "max_tokens": max_tokens, "json_mode": json_mode}
        )
        if callable(self._replies):
            text = self._replies(system, user)
        else:
            text = self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]
        return LLMResponse(text, input_tokens=len(user) // 4, output_tokens=len(text) // 4)

    async def aclose(self) -> None:
        return None
