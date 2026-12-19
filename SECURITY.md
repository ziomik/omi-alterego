# Security policy

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security tab), not in a public issue. Include what you found, how to reproduce it, and the version.

## What this project protects, and how

* **Your transcripts and what is derived from them** are stored in a local SQLite file created readable by its owner only. It is not encrypted; use disk encryption.
* **LLM traffic**: nothing is sent to a non-local endpoint unless you set `ALTEREGO_ALLOW_REMOTE_LLM=true`; remote endpoints must use https; keys come only from the environment and never appear in logs, errors or output.
* **The model is untrusted**: transcript text is fenced as data, model output is validated and stripped of control characters, and the program has no way to act on the outside world (no messaging, no calendars, no commands).
* **The optional HTTP API** requires a token, listens on localhost by default and has no docs/schema routes.

## Out of scope

Anyone who can read the machine's files or the `.env` file can read your data and keys. Protect the host.
