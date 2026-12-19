# Security policy

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security tab), not in a public issue. Include what you found, how to reproduce it, and the version.

## What this project protects, and how

* **Your transcripts and what is derived from them** are stored in a local SQLite file created readable by its owner only. It is not encrypted; use disk encryption.
* **LLM traffic**: nothing is sent to a non-local endpoint unless you set `ALTEREGO_ALLOW_REMOTE_LLM=true`; remote endpoints must use https; keys come only from the environment and never appear in logs, errors or output.
* **The model is untrusted**: transcript text is fenced as data, model output is validated and stripped of control characters, and the program has no way to act on the outside world (no messaging, no calendars, no commands).
* **The optional HTTP API** requires a token, listens on localhost by default and has no docs/schema routes.

## The twin (opt-in)

* Off by default; when off its routes do not exist and no model call is made for it.
* It is built **only from the owner's own words**, identified by textual labels the owner sets (no voice recognition, no biometrics). Other speakers' words are never sent to the model for building a profile, and items naming other known people are dropped (a heuristic: review your profile).
* Every answer is marked as generated (`generated_by: "twin"` plus a prefix that cannot be emptied) and the twin states that it is an automated model when asked; a model claiming to be human is overridden.
* Answers must cite real sources or say "I don't know". Sources, dialogue and messages are fenced as data; output is cleaned of control characters.
* There is no connector to any messaging service and no outbound channel other than the LLM endpoint you configured (remote ones need your explicit acknowledgement). Misusing a twin to impersonate someone towards other people is outside what this project supports.

## Out of scope

Anyone who can read the machine's files or the `.env` file can read your data and keys. Protect the host.
