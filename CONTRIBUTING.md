# Contributing

Thanks for helping! Keep changes focused.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest -q
```

The HTTP API tests need FastAPI, which the `dev` extra installs. No API keys, GPU or running bridge are needed: tests use `httpx.MockTransport` and a mock LLM provider.

## Guidelines

* **Tests for every behaviour change**, including the failure paths (bad config, quota, malformed model output).
* **The model is untrusted.** Whatever it returns is parsed tolerantly and *validated*; transcript text is data and goes through `untrusted_block()`. Never let model output choose a file, URL, SQL or command.
* **Privacy first.** Never log tokens, API keys, transcript text or model output at INFO level. Nothing may send text to a remote endpoint unless the operator acknowledged it (`ALTEREGO_ALLOW_REMOTE_LLM`).
* No keys, real transcripts, personal names or private domains in code, tests, fixtures or docs.
* Style: `ruff check .` must pass (line length 100). Python 3.10+.

## Pull requests

Describe the problem, the change and how you tested it.

## Security

Please report vulnerabilities privately (GitHub "Report a vulnerability") rather than in a public issue.
