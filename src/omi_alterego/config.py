"""Configuration, read from environment variables (prefix ``ALTEREGO_``) or a ``.env`` file.

Secrets are only ever read from the environment: nothing in this repository
contains a key, and keys are wrapped in ``SecretStr`` so they do not show up in
``repr()``, logs or error messages.
"""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROVIDERS = ("none", "anthropic", "openai", "ollama")

DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


class ConfigError(RuntimeError):
    """The configuration is unsafe or incomplete; the program refuses to run."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALTEREGO_", env_file=".env", extra="ignore")

    # --- storage (this project's own SQLite file, never the bridge's) ---
    database_path: str = "./data/alterego.db"

    # --- the omi-selfhost-bridge read API this project consumes ---
    bridge_url: str = "http://127.0.0.1:8000"
    bridge_token: SecretStr = SecretStr("")

    # --- LLM ---
    llm_provider: str = "none"  # none | anthropic | openai | ollama
    llm_model: str = ""
    llm_base_url: str = ""  # empty = the provider's default
    llm_api_key: SecretStr = SecretStr("")
    # Transcripts leave your machine when the provider is remote. Must be set
    # explicitly (see README "Privacy").
    allow_remote_llm: bool = False
    # Host names treated as "local" in addition to loopback and private IPs
    # (e.g. the ``ollama`` service name in docker compose).
    local_llm_hosts: str = "localhost,ollama"
    max_llm_calls_per_day: int = 200  # 0 = no LLM calls at all
    llm_timeout_seconds: float = 120.0
    llm_max_output_tokens: int = 1024
    llm_max_input_chars: int = 24_000  # transcript text beyond this is cut before sending

    # Language the LLM should write titles, summaries, etc. in.
    language: str = "English"

    log_level: str = "INFO"

    # ── derived values ───────────────────────────────────────────────────────

    @property
    def effective_base_url(self) -> str:
        return (self.llm_base_url or DEFAULT_BASE_URLS.get(self.llm_provider, "")).rstrip("/")

    @property
    def local_host_set(self) -> set[str]:
        return {h.strip().lower() for h in self.local_llm_hosts.split(",") if h.strip()}

    @property
    def llm_is_remote(self) -> bool:
        """True when prompts (and so transcript text) leave this machine/network."""
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "anthropic" and not self.llm_base_url:
            return True
        host = (urlsplit(self.effective_base_url).hostname or "").lower()
        return not _is_local_host(host, self.local_host_set)

    @property
    def llm_enabled(self) -> bool:
        return self.llm_provider != "none"


def _is_local_host(host: str, local_names: set[str]) -> bool:
    if not host:
        return False
    if host in local_names:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def validate_settings(settings: Settings) -> None:
    """Fail closed: refuse unsafe or incomplete LLM configuration at startup."""
    provider = settings.llm_provider
    if provider not in PROVIDERS:
        raise ConfigError(
            f"ALTEREGO_LLM_PROVIDER={provider!r} is not one of: {', '.join(PROVIDERS)}."
        )
    if provider == "none":
        return

    if not settings.llm_model:
        raise ConfigError("ALTEREGO_LLM_MODEL is required when an LLM provider is selected.")

    base = settings.effective_base_url
    if urlsplit(base).scheme not in ("http", "https") or not urlsplit(base).hostname:
        raise ConfigError("ALTEREGO_LLM_BASE_URL must be an http(s) URL.")

    remote = settings.llm_is_remote
    if remote and not settings.allow_remote_llm:
        raise ConfigError(
            "The LLM endpoint is not local, so transcript text would leave your machine. "
            "Use a local model (provider 'ollama'), or acknowledge it explicitly with "
            "ALTEREGO_ALLOW_REMOTE_LLM=true."
        )
    if provider == "anthropic" and not settings.llm_api_key.get_secret_value():
        raise ConfigError("ALTEREGO_LLM_API_KEY is required for the anthropic provider.")
    if provider == "openai" and remote and not settings.llm_api_key.get_secret_value():
        raise ConfigError("ALTEREGO_LLM_API_KEY is required for a remote OpenAI endpoint.")
    if settings.max_llm_calls_per_day < 0:
        raise ConfigError("ALTEREGO_MAX_LLM_CALLS_PER_DAY must be >= 0.")


@lru_cache
def get_settings() -> Settings:
    return Settings()
