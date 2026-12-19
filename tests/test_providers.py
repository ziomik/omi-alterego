import json

import httpx
import pytest

from omi_alterego.config import Settings
from omi_alterego.llm import LLMError, build_provider
from omi_alterego.llm.providers import AnthropicProvider, OpenAICompatProvider

KEY = "sk-super-secret-key"


def client_for(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_anthropic_request_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}],
            "usage": {"input_tokens": 11, "output_tokens": 3},
        })

    p = AnthropicProvider(model="m1", base_url="https://api.anthropic.com", api_key=KEY,
                          client=client_for(handler))
    r = await p.complete("sys", "usr", max_tokens=50)
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hello there", 11, 3)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == KEY
    assert seen["headers"]["anthropic-version"]
    assert seen["body"] == {"model": "m1", "max_tokens": 50, "system": "sys",
                            "messages": [{"role": "user", "content": "usr"}]}


async def test_openai_compat_request_json_mode_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"a": 1}'}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        })

    p = OpenAICompatProvider(model="m", base_url="https://api.openai.com/v1/", api_key=KEY,
                             client=client_for(handler))
    r = await p.complete("sys", "usr", max_tokens=20, json_mode=True)
    assert r.text == '{"a": 1}' and (r.input_tokens, r.output_tokens) == (5, 2)
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}


async def test_local_server_gets_no_authorization_header():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    p = OpenAICompatProvider(model="m", base_url="http://127.0.0.1:11434/v1",
                             client=client_for(handler))
    await p.complete("s", "u", max_tokens=5)
    assert seen["auth"] is None


HOSTILE_BODIES = [
    {"error": {"type": KEY, "message": KEY}},
    {"error": {"code": KEY}},
    {"error": KEY},
    {"message": KEY, "detail": KEY},
    {"error": {"type": "invalid_request_error", "message": f"bad key {KEY}"}},
]


@pytest.mark.parametrize("body", HOSTILE_BODIES)
@pytest.mark.parametrize("status", [401, 429, 500])
@pytest.mark.parametrize("cls", [AnthropicProvider, OpenAICompatProvider])
async def test_http_errors_never_echo_anything_from_the_server(cls, status, body):
    def handler(request: httpx.Request) -> httpx.Response:
        # A hostile/buggy server that echoes the credentials back everywhere.
        return httpx.Response(status, json=body, headers={"x-echo": KEY})

    p = cls(model="m", base_url="https://x", api_key=KEY, client=client_for(handler))
    with pytest.raises(LLMError) as exc:
        await p.complete("s", "u", max_tokens=5)
    assert str(exc.value) == f"{p.name} returned HTTP {status}"
    assert KEY not in repr(exc.value)


def test_provider_keeps_the_key_secret():
    p = OpenAICompatProvider(model="m", base_url="https://x", api_key=KEY)
    assert KEY not in repr(p) and KEY not in str(vars(p))


async def test_timeout_and_transport_errors_are_wrapped():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    p = OpenAICompatProvider(model="m", base_url="http://x/v1", client=client_for(boom))
    with pytest.raises(LLMError, match="timed out"):
        await p.complete("s", "u", max_tokens=5)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    p = OpenAICompatProvider(model="m", base_url="http://x/v1", client=client_for(refused))
    with pytest.raises(LLMError, match="ConnectError"):
        await p.complete("s", "u", max_tokens=5)


@pytest.mark.parametrize(
    "payload", [{"nope": 1}, {"choices": []}, {"choices": [{"message": None}]}]
)
async def test_unexpected_shapes_are_llm_errors(payload):
    p = OpenAICompatProvider(
        model="m", base_url="http://x/v1",
        client=client_for(lambda r: httpx.Response(200, json=payload)),
    )
    with pytest.raises(LLMError, match="unexpected"):
        await p.complete("s", "u", max_tokens=5)


async def test_non_json_body_is_an_error():
    p = OpenAICompatProvider(
        model="m", base_url="http://x/v1",
        client=client_for(lambda r: httpx.Response(200, text="<html>")),
    )
    with pytest.raises(LLMError, match="non-JSON"):
        await p.complete("s", "u", max_tokens=5)


def test_build_provider_validates_first():
    with pytest.raises(Exception, match="ALLOW_REMOTE_LLM"):
        build_provider(Settings(_env_file=None, llm_provider="openai", llm_model="m",
                                llm_api_key="k"))


async def test_build_provider_picks_the_right_class():
    ok = Settings(_env_file=None, llm_provider="ollama", llm_model="m")
    p = build_provider(ok)
    assert p.name == "ollama" and p.base_url == "http://127.0.0.1:11434/v1"
    await p.aclose()
