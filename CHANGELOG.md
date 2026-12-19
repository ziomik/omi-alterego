# Changelog

## 0.2.0 – 2026-12-19
- Opt-in **twin** (off by default): per-speaker segment sync (`twin sync`, needs bridge 0.3.0), textual who-is-who labels (`twin speakers|label|label-all|status`, `/v1/twin/*`), owner-only selection of segments. No biometrics; Omi's `is_user` is ignored unless enabled.
- Twin chat uses only the owner's own sentences, profile notes and goals as sources (never statements extracted from whole conversations); contact data is redacted; the first reply of a dialogue carries a fixed disclosure; identity questions and human-claims are detected much more broadly.
- Talk to your twin (`twin ask|chat`, `POST /v1/twin/chat`): first person, answers only from numbered sources (memory, matching profile items, goals), "I don't know" instead of inventing, every answer marked (`generated_by: "twin"` + non-empty prefix), honest fixed answer to "are you human?", no connectors to anyone.
- Twin profile (`twin profile build|show|add|edit|delete|clear`, `/v1/twin/profile`): built only from the owner's own labelled sentences, every item cites them, items about other named people are dropped; the owner can view, edit and delete everything; deleted items stay deleted.

## 0.1.0 – 2026-12-19
- Configuration from `ALTEREGO_*` environment variables, validated at startup (fail closed).
- Provider-agnostic LLM client: Anthropic, OpenAI-compatible (OpenAI, vLLM, …) and Ollama, plus a mock for tests. Plain `httpx`, no vendor SDKs.
- Privacy guard: a non-local LLM endpoint is refused unless `ALTEREGO_ALLOW_REMOTE_LLM=true`.
- Daily LLM call budget kept in the database; prompt-injection fence for untrusted text; tolerant JSON parsing of model output.
- `omi-alterego check [--ping]`.
- Bridge client with an `api_version` contract check; crash-safe incremental sync into a local mirror (`sync`).
- LLM tags per conversation and a tag cloud (`tag`, `tags`); daily summaries (`summarize`, `summary`); `nightly` runs all of it idempotently.
- Memory (episodes/facts, SQLite FTS5 search) and a knowledge graph with relation validity, extracted by the LLM, idempotent and rebuilt when a conversation changes (`extract`, `search`, `kg`); tag cloud uses entity mentions as salience. Schema v3 (v2 databases migrate in place).
- Action-item approval queue, goals (human-set progress, model-attached evidence only) and daily suggestions; schema v5.
- `ask` (cited, third-person answers from extracted statements only) and an optional HTTP API (`serve`, token required, localhost, body/input limits).
- Review fixes for the API: tokenless mode only on loopback plus Host/Origin guard; `grounded` no longer overstates (invented references removed); NaN/Infinity bodies give a clean 422; no redirect before auth.
- Hardening from review: the database and its directory are created owner-only; control/format characters are stripped from model output and again when printing; results computed for an outdated version of a conversation are discarded; conversations that keep failing are set aside (`--retry-failed`); `resync` after restoring the bridge; `kg invalidate` decisions survive re-extraction.
- Review fixes: provider errors carry only the HTTP status; "local" excludes link-local; remote endpoints must use https; printed URLs are redacted.
