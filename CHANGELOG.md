# Changelog

## 0.1.0 – unreleased
- Configuration from `ALTEREGO_*` environment variables, validated at startup (fail closed).
- Provider-agnostic LLM client: Anthropic, OpenAI-compatible (OpenAI, vLLM, …) and Ollama, plus a mock for tests. Plain `httpx`, no vendor SDKs.
- Privacy guard: a non-local LLM endpoint is refused unless `ALTEREGO_ALLOW_REMOTE_LLM=true`.
- Daily LLM call budget kept in the database; prompt-injection fence for untrusted text; tolerant JSON parsing of model output.
- `omi-alterego check [--ping]`.
