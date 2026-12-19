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
    # Host names treated as "local" in addition to loopback, RFC 1918 and ULA addresses.
    # Add the docker-compose service name here (``localhost,ollama``) only if that name
    # really resolves to your own container.
    local_llm_hosts: str = "localhost"
    max_llm_calls_per_day: int = 200  # 0 = no LLM calls at all
    llm_timeout_seconds: float = 120.0
    llm_max_output_tokens: int = 1024
    llm_max_input_chars: int = 24_000  # transcript text beyond this is cut before sending

    # Language the LLM should write titles, summaries, etc. in.
    language: str = "English"
    # IANA time zone that defines "a day" for daily summaries (e.g. Europe/Rome).
    timezone: str = "UTC"
    sync_page_size: int = 100
    max_tags_per_conversation: int = 4
    # After this many failed LLM attempts a conversation is set aside until you ask to retry.
    max_enrichment_attempts: int = 3

    # --- the optional HTTP API (omi-alterego serve) ---
    api_host: str = "127.0.0.1"
    api_port: int = 8800
    api_token: SecretStr = SecretStr("")
    allow_insecure_no_api_token: bool = False
    # Extra Host header values accepted in insecure (no-token) mode; loopback names always are.
    api_allowed_hosts: str = ""
    api_max_body_bytes: int = 65_536
    ask_max_sources: int = 8

    # --- the optional twin (talk to a model of yourself, built from your own words) ---
    twin_enabled: bool = False
    # Display name used when the twin says what it is ("I am Alex's automated twin").
    twin_owner_name: str = ""
    # Put in front of every twin answer. It may be changed but never emptied; the
    # `generated_by` field of API answers is always present regardless.
    twin_prefix: str = "[Twin] "
    # Trust Omi's own `is_user` flag as "this is the owner" (off: only your manual labels).
    twin_trust_is_user: bool = False
    twin_max_history_turns: int = 6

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


_LOCAL_NETWORKS = [
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
]


def _is_local_host(host: str, local_names: set[str]) -> bool:
    """Loopback, RFC 1918 / ULA addresses and explicitly listed names.

    Deliberately NOT local: link-local (169.254.0.0/16 includes the cloud metadata
    address), the unspecified address, carrier-grade NAT, and anything else.
    """
    if not host:
        return False
    if host in local_names:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or any(ip in net for net in _LOCAL_NETWORKS)


def redact_url(url: str) -> str:
    """Drop user info, query string and fragment (they may hold credentials)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = host + (f":{parts.port}" if _safe_port(parts) else "")
    return f"{parts.scheme}://{netloc}{parts.path}" if parts.scheme and host else "(invalid URL)"


def _safe_port(parts) -> int | None:
    try:
        return parts.port
    except ValueError:
        return None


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
    if remote and urlsplit(base).scheme != "https":
        raise ConfigError(
            "A non-local LLM endpoint must use https: your key and transcript text "
            "would otherwise travel in clear text."
        )
    if provider == "anthropic" and not settings.llm_api_key.get_secret_value():
        raise ConfigError("ALTEREGO_LLM_API_KEY is required for the anthropic provider.")
    if provider == "openai" and remote and not settings.llm_api_key.get_secret_value():
        raise ConfigError("ALTEREGO_LLM_API_KEY is required for a remote OpenAI endpoint.")
    if settings.max_llm_calls_per_day < 0:
        raise ConfigError("ALTEREGO_MAX_LLM_CALLS_PER_DAY must be >= 0.")


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def validate_api(settings: Settings) -> None:
    """Fail closed: the HTTP API exposes your transcripts' derivatives, so it needs a token."""
    if not settings.api_token.get_secret_value() and not settings.allow_insecure_no_api_token:
        raise ConfigError(
            "ALTEREGO_API_TOKEN is not set. Set it in .env (see .env.example) or, for local "
            "experiments only, set ALTEREGO_ALLOW_INSECURE_NO_API_TOKEN=true."
        )
    if not 1 <= settings.api_port <= 65535:
        raise ConfigError("ALTEREGO_API_PORT must be a valid port.")
    if not settings.api_token.get_secret_value() and not _is_loopback(settings.api_host):
        raise ConfigError(
            "ALTEREGO_ALLOW_INSECURE_NO_API_TOKEN is only allowed on a loopback address "
            "(ALTEREGO_API_HOST=127.0.0.1): without a token anyone who can reach the port "
            "can read and change your data."
        )


def validate_twin(settings: Settings) -> None:
    """Checks for the opt-in twin; only called when it is enabled."""
    prefix = settings.twin_prefix
    if not prefix.strip() or len(prefix) > 40 or any(ord(c) < 32 or ord(c) == 127 for c in prefix):
        raise ConfigError(
            "ALTEREGO_TWIN_PREFIX must be 1-40 printable characters: it marks every twin "
            "answer as automatically generated and cannot be empty."
        )
    if len(settings.twin_owner_name) > 60 or any(
        ord(c) < 32 or ord(c) == 127 for c in settings.twin_owner_name
    ):
        raise ConfigError("ALTEREGO_TWIN_OWNER_NAME must be at most 60 printable characters.")
    if not 0 <= settings.twin_max_history_turns <= 12:
        raise ConfigError("ALTEREGO_TWIN_MAX_HISTORY_TURNS must be between 0 and 12.")


def validate_common(settings: Settings) -> None:
    """Checks that apply whether or not an LLM is configured."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        ZoneInfo(settings.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ConfigError(
            f"ALTEREGO_TIMEZONE={settings.timezone!r} is not an IANA time zone."
        ) from None
    base = settings.bridge_url
    if urlsplit(base).scheme not in ("http", "https") or not urlsplit(base).hostname:
        raise ConfigError("ALTEREGO_BRIDGE_URL must be an http(s) URL.")
    if settings.max_enrichment_attempts < 1:
        raise ConfigError("ALTEREGO_MAX_ENRICHMENT_ATTEMPTS must be >= 1.")
    if not 1 <= settings.sync_page_size <= 500:
        raise ConfigError("ALTEREGO_SYNC_PAGE_SIZE must be between 1 and 500.")


@lru_cache
def get_settings() -> Settings:
    return Settings()
