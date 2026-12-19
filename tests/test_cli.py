import json

import httpx

from omi_alterego import cli


def run(monkeypatch, capsys, tmp_path, *args, **env):
    monkeypatch.setenv("ALTEREGO_DATABASE_PATH", str(tmp_path / "cli.db"))
    for k, v in env.items():
        monkeypatch.setenv(f"ALTEREGO_{k}", v)
    cli.get_settings.cache_clear()
    try:
        code = cli.main(list(args))
    finally:
        cli.get_settings.cache_clear()
    out = capsys.readouterr()
    return code, out.out, out.err


def test_check_with_llm_off(monkeypatch, capsys, tmp_path):
    code, out, _ = run(monkeypatch, capsys, tmp_path, "check")
    assert code == 0 and "disabled" in out


def test_check_refuses_unsafe_config(monkeypatch, capsys, tmp_path):
    code, _, err = run(monkeypatch, capsys, tmp_path, "check", LLM_PROVIDER="openai",
                       LLM_MODEL="m", LLM_API_KEY="sk-secret-value")
    assert code == 2 and "ALLOW_REMOTE_LLM" in err and "sk-secret-value" not in err


def test_check_shows_summary_without_the_key(monkeypatch, capsys, tmp_path):
    code, out, err = run(monkeypatch, capsys, tmp_path, "check", LLM_PROVIDER="anthropic",
                         LLM_MODEL="m", LLM_API_KEY="sk-secret-value", ALLOW_REMOTE_LLM="true")
    assert code == 0 and "REMOTE (acknowledged)" in out
    assert "sk-secret-value" not in out + err


def test_ping_uses_the_provider_and_the_budget(monkeypatch, capsys, tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "m"
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda *a, **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    code, out, _ = run(monkeypatch, capsys, tmp_path, "check", "--ping",
                       LLM_PROVIDER="ollama", LLM_MODEL="m")
    assert code == 0 and "ping:     ok" in out


def test_ping_failure_is_reported(monkeypatch, capsys, tmp_path):
    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda *a, **kw: real(
            transport=httpx.MockTransport(lambda r: httpx.Response(500, json={})), **kw
        ),
    )
    code, _, err = run(monkeypatch, capsys, tmp_path, "check", "--ping",
                       LLM_PROVIDER="ollama", LLM_MODEL="m")
    assert code == 1 and "HTTP 500" in err


def test_check_redacts_credentials_in_urls(monkeypatch, capsys, tmp_path):
    code, out, err = run(
        monkeypatch, capsys, tmp_path, "check",
        LLM_PROVIDER="openai", LLM_MODEL="m",
        LLM_BASE_URL="http://user:PW-SECRET@127.0.0.1:11434/v1?token=Q-SECRET",
        BRIDGE_URL="http://admin:B-SECRET@127.0.0.1:8000/?token=T-SECRET",
    )
    assert code == 0
    for secret in ("PW-SECRET", "Q-SECRET", "B-SECRET", "T-SECRET"):
        assert secret not in out + err
    assert "127.0.0.1:11434/v1" in out
