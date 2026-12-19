import pytest

from omi_alterego.config import ConfigError, Settings, validate_settings


def make(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_default_is_llm_off_and_valid():
    s = make()
    assert not s.llm_enabled and not s.llm_is_remote
    validate_settings(s)


def test_unknown_provider_rejected():
    with pytest.raises(ConfigError, match="not one of"):
        validate_settings(make(llm_provider="skynet"))


def test_model_required():
    with pytest.raises(ConfigError, match="MODEL"):
        validate_settings(make(llm_provider="ollama"))


def test_ollama_default_is_local_and_needs_no_key_or_ack():
    s = make(llm_provider="ollama", llm_model="llama3.1")
    assert s.effective_base_url == "http://127.0.0.1:11434/v1"
    assert not s.llm_is_remote
    validate_settings(s)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:1234/v1",
        "http://192.168.1.20:11434/v1",
        "http://10.0.0.5:8000/v1",
        "http://172.20.1.2:8000/v1",
        "http://[::1]:8000/v1",
        "http://[fd12:3456::1]:8000/v1",
        "http://ollama:11434/v1",
    ],
)
def test_local_endpoints_are_not_remote(url):
    s = make(llm_provider="openai", llm_model="m", llm_base_url=url,
             local_llm_hosts="localhost,ollama")
    assert not s.llm_is_remote
    validate_settings(s)  # no key needed for a local OpenAI-compatible server


@pytest.mark.parametrize(
    "url", ["https://api.openai.com/v1", "http://8.8.8.8/v1", "https://llm.example.org/v1"]
)
def test_remote_endpoint_without_ack_is_refused(url):
    s = make(llm_provider="openai", llm_model="m", llm_api_key="k", llm_base_url=url)
    assert s.llm_is_remote
    with pytest.raises(ConfigError, match="ALLOW_REMOTE_LLM"):
        validate_settings(s)


def test_remote_with_ack_and_key_is_accepted():
    validate_settings(
        make(llm_provider="openai", llm_model="m", llm_api_key="k", allow_remote_llm=True)
    )


def test_remote_openai_needs_key_even_with_ack():
    with pytest.raises(ConfigError, match="API_KEY"):
        validate_settings(make(llm_provider="openai", llm_model="m", allow_remote_llm=True))


def test_anthropic_is_remote_needs_ack_and_key():
    s = make(llm_provider="anthropic", llm_model="m")
    assert s.llm_is_remote
    with pytest.raises(ConfigError, match="ALLOW_REMOTE_LLM"):
        validate_settings(s)
    with pytest.raises(ConfigError, match="API_KEY"):
        validate_settings(make(llm_provider="anthropic", llm_model="m", allow_remote_llm=True))
    validate_settings(
        make(llm_provider="anthropic", llm_model="m", allow_remote_llm=True, llm_api_key="k")
    )


def test_ollama_pointed_at_a_public_host_counts_as_remote():
    s = make(llm_provider="ollama", llm_model="m", llm_base_url="https://gpu.example.org/v1")
    assert s.llm_is_remote
    with pytest.raises(ConfigError, match="ALLOW_REMOTE_LLM"):
        validate_settings(s)


@pytest.mark.parametrize("url", ["ftp://x/v1", "not a url", "file:///etc/passwd"])
def test_base_url_must_be_http(url):
    with pytest.raises(ConfigError, match="http"):
        validate_settings(make(llm_provider="ollama", llm_model="m", llm_base_url=url))


def test_negative_budget_rejected():
    with pytest.raises(ConfigError, match="PER_DAY"):
        validate_settings(make(llm_provider="ollama", llm_model="m", max_llm_calls_per_day=-1))


def test_secrets_are_not_in_repr_or_str():
    s = make(llm_api_key="sk-very-secret", bridge_token="bridge-secret")
    text = repr(s) + str(s) + s.model_dump_json()
    assert "sk-very-secret" not in text and "bridge-secret" not in text


def test_env_prefix(monkeypatch):
    monkeypatch.setenv("ALTEREGO_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("ALTEREGO_LLM_MODEL", "qwen")
    s = Settings(_env_file=None)
    assert (s.llm_provider, s.llm_model) == ("ollama", "qwen")


def test_ollama_name_is_not_local_unless_listed():
    s = make(llm_provider="openai", llm_model="m", llm_base_url="http://ollama:11434/v1")
    assert s.llm_is_remote  # the default only trusts "localhost"
    assert make(llm_provider="openai", llm_model="m", llm_base_url="http://ollama:11434/v1",
                local_llm_hosts="ollama").llm_is_remote is False


@pytest.mark.parametrize(
    "host",
    [
        "169.254.169.254",  # link-local: cloud metadata endpoint
        "0.0.0.0",
        "100.64.0.1",  # carrier-grade NAT
        "[fe80::1]",
        "[::]",
        "[::ffff:8.8.8.8]",
        "2130706433",  # decimal form of 127.0.0.1 is just an unknown name
        "localhost.evil.com",
        "127.0.0.1.evil.com",
    ],
)
def test_not_local_hosts(host):
    s = make(llm_provider="openai", llm_model="m", llm_base_url=f"http://{host}/v1")
    assert s.llm_is_remote, host


def test_userinfo_tricks_resolve_to_the_real_host():
    for url in ("http://localhost@evil.com/v1", "http://evil.com#@localhost/v1"):
        assert make(llm_provider="openai", llm_model="m", llm_base_url=url).llm_is_remote, url


def test_remote_endpoint_must_use_https_even_when_acknowledged():
    s = make(llm_provider="openai", llm_model="m", llm_api_key="k", allow_remote_llm=True,
             llm_base_url="http://llm.example.org/v1")
    with pytest.raises(ConfigError, match="https"):
        validate_settings(s)
    validate_settings(make(llm_provider="openai", llm_model="m", llm_api_key="k",
                           allow_remote_llm=True, llm_base_url="https://llm.example.org/v1"))


def test_local_plain_http_is_fine():
    validate_settings(make(llm_provider="openai", llm_model="m",
                           llm_base_url="http://192.168.1.5:8080/v1"))


def test_redact_url_drops_credentials():
    from omi_alterego.config import redact_url

    assert redact_url("http://user:PW@127.0.0.1:11434/v1?token=SECRET#frag") == (
        "http://127.0.0.1:11434/v1"
    )
    assert redact_url("https://api.example.org/v1") == "https://api.example.org/v1"
    assert redact_url("http://[::1]:8000/v1") == "http://[::1]:8000/v1"
    assert redact_url("nonsense") == "(invalid URL)"
