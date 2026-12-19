# omi-alterego

The optional **intelligence layer** for [omi-selfhost-bridge](https://github.com/ziomik/omi-selfhost-bridge). The bridge receives and stores what your Omi wearable records; this project reads that data through the bridge's HTTP API and adds LLM-powered features on top, with **its own database** and **no code dependency** on the bridge.

> **Status: early (v0.2).** Implemented: configuration, the LLM provider layer with its privacy and cost guards, incremental sync from the bridge, tags and a tag cloud, daily summaries, searchable memory, a knowledge graph, goals, an action-item approval queue, suggestions, "ask" with citations and an optional HTTP API (see [Roadmap](#roadmap) for what is still open). The ideas come from the author's personal setup, which was used daily with a real Omi pendant (firmware 3.0.19) until the device failed (battery). This repository is a clean rewrite for public use: it is tested with the simulator, a fake bridge, a mock LLM and automated tests, and has **not** been run against real hardware or a real LLM provider; the author's pendant is out of service. Requires `omi-selfhost-bridge` 0.2.0 or newer ([compatibility](docs/compatibility.md)).

## What exists today

* **Sync from the bridge**: reads new and edited conversations through the bridge's HTTP API (token auth, versioned contract checked on every run, incremental cursor that survives crashes) into this project's own SQLite file. Works without any LLM.
* **Tags and tag cloud**: 2-4 short topic tags per conversation, cloud over the last N days.
* **Memory**: short "episode" and "fact" statements extracted from each conversation, searchable with SQLite full-text search (accent- and case-insensitive), each traced back to its conversation.
* **Knowledge graph**: entities (person, place, organization, project, topic, event, thing) and typed relations such as `works_on`, with a validity period you can end (`kg invalidate`). Tags that name a known entity rank higher in the tag cloud.
* **Action-item queue**: things people said someone should do are *proposed* (never acted on). Nothing leaves "pending" until you approve or discard it (`tasks approve|discard|done|reopen`). Your decisions survive re-extraction.
* **Goals**: you enter them and you set their progress. The model may only attach evidence notes ("mentioned on this day") and a last-mentioned date; it never edits a goal.
* **Suggestions**: up to three small next steps a day from your goals, approved tasks and recent recaps. Practical and low-stakes by instruction, generated at most once a day, dismissible. They are model output: use your judgement.
* **Ask**: `omi-alterego ask "..."` answers questions about your recordings using only the extracted statements, in the third person, with numbered citations back to the conversations. If nothing relevant was extracted it says so without calling the model. `grounded` means *the answer cites at least one real source and contains no invented reference* (invented `[n]` markers are removed). It does **not** mean every sentence is supported by the sources: read the cited statements, and treat an ungrounded answer with caution.
* **HTTP API** (optional): `omi-alterego serve` exposes the same data (search, graph, tags, summaries, tasks, goals, suggestions, ask) over HTTP for your own tools. Token required, localhost by default, no CORS, no docs routes.
* **Daily summaries**: headline, overview, highlights and action items for a local day; regenerated only when that day's conversations changed.

* **Provider-agnostic LLM client**: Anthropic, any OpenAI-compatible server (OpenAI, vLLM, LM Studio, …) and Ollama. Plain `httpx`, no vendor SDKs.
* **Privacy guard**: if the LLM endpoint is not local, the program **refuses to start** until you set `ALTEREGO_ALLOW_REMOTE_LLM=true`. Transcripts are other people's speech too; sending them to a third party must be a conscious choice.
* **Cost guard**: a hard daily budget of LLM calls (`ALTEREGO_MAX_LLM_CALLS_PER_DAY`, default 200, counted in the database before each call).
* **Prompt-injection hygiene**: transcript text is fenced as untrusted data; model output is parsed tolerantly and never trusted.
* **Secrets**: keys come only from the environment, are never logged, and do not appear in `repr()` or error messages (errors carry only the HTTP status; nothing from the server's reply is copied into them). URLs printed by `check` have user info and query strings removed.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

omi-alterego check            # validates the configuration
pytest -q
```

Then, with the bridge running and its token in `.env` (`ALTEREGO_BRIDGE_URL`, `ALTEREGO_BRIDGE_TOKEN`):

```bash
omi-alterego sync             # read new/edited conversations (no LLM needed)
omi-alterego tag              # tag them (LLM)
omi-alterego summarize        # yesterday and today (or --date YYYY-MM-DD, --force)
omi-alterego extract          # memory statements + graph facts (LLM)
omi-alterego search "plumber" # full-text search over what was extracted
omi-alterego kg list          # entities, most mentioned first (kg list mar --type person)
omi-alterego kg show Marco    # one entity with its relations (--all includes ended ones)
omi-alterego kg invalidate Marco works_on "Project X" --date 2026-06-30
omi-alterego tasks                      # proposed action items (--status approved|done|discarded|all)
omi-alterego tasks approve 3            # approve | discard | done | reopen
omi-alterego goals add "Run 200 km" --target 200 --unit km --deadline 2026-06-30
omi-alterego goals progress 1 80        # you decide the progress; goals list/notes/done/drop/reopen
omi-alterego goals check                # attach evidence notes from recent conversations (LLM)
omi-alterego suggest                    # today's suggestions (LLM, once a day)
omi-alterego suggestions                # list; "suggestions dismiss 2"
omi-alterego ask "What did I decide about the kitchen?"   # cited answer from your own data
omi-alterego tags --days 30   # the tag cloud
omi-alterego summary --date 2026-03-01
omi-alterego nightly          # sync + tag + extract + summarize (+ goals check); idempotent, safe to run from cron
```

Everything is idempotent: running a command twice costs no extra LLM calls. Example cron line (daily at 23:30): `30 23 * * * cd /path/to/omi-alterego && .venv/bin/omi-alterego nightly`. The day boundary for summaries follows `ALTEREGO_TIMEZONE`.

With a local model (recommended: nothing leaves your machine), put this in `.env`:

```bash
ALTEREGO_LLM_PROVIDER=ollama
ALTEREGO_LLM_MODEL=<a model you have pulled in Ollama>
```

```bash
omi-alterego check --ping     # one tiny call to confirm the model answers
```

A remote provider needs an explicit acknowledgement:

```bash
ALTEREGO_LLM_PROVIDER=anthropic
ALTEREGO_LLM_MODEL=<model name>
ALTEREGO_LLM_API_KEY=<your key>        # only ever in .env or the environment
ALTEREGO_ALLOW_REMOTE_LLM=true         # "my transcript text may be sent to this provider"
```

## The twin (optional, off by default)

> **Your twin speaks as you, from your own data.** Nothing about any person is built in: no name, no style, no facts, no persona. A twin only exists once *you* turn it on, tell it which speaker in your recordings is you, and let it learn from **your own words**.

The twin is a model of yourself that you can talk to ("talk to your twin"): it answers in the first person, in your style, grounded in what you actually said and in your memory, knowledge graph and goals, with sources, and it says so when it does not know. It is **not** a way to speak for you to other people, and it never builds a profile of anyone but you. Everything below is switched off unless `ALTEREGO_TWIN_ENABLED=true`; when off, the twin routes do not exist (404), the `twin` commands refuse to run, and no model call is ever made for it.

What the twin is built from, step by step (the example user is the fictional "Alex"):

1. **Segments.** `omi-alterego twin sync` fetches per-speaker segments from the bridge (needs omi-selfhost-bridge 0.3.0 or newer).
2. **Who is Alex.** There is no voice recognition and there never will be (that would be biometric data, also of other people). You say which speaker is you, by text:
   ```bash
   omi-alterego twin speakers <conversation-id>          # speakers, how much they said, a short sample
   omi-alterego twin label <conversation-id> SPEAKER_00 owner
   omi-alterego twin label-all "Alex (app)" owner       # a STABLE speaker name, everywhere it is not labelled yet
   omi-alterego twin status
   ```
   **Warning:** generated names such as `SPEAKER_00` are numbered *per conversation*: `SPEAKER_00` in one conversation is usually a different person from `SPEAKER_00` in the next. That is why `label-all` refuses such names (unless you also pass `--only-conversations ID ...`): label them one conversation at a time with `twin label`. `twin speakers` shows a short sample of what each speaker said (including other people) only so that you can recognise yourself.

   Omi's own `is_user` flag is **ignored** unless you set `ALTEREGO_TWIN_TRUST_IS_USER=true`; your explicit labels always win. Speakers you label `other`, and every unlabelled speaker, never contribute to anything the twin learns.
3. **Your profile.** `omi-alterego twin profile build` asks the model to describe *you* (how you write, what you talk about, opinions and facts you stated, habits) from **your labelled sentences only**: other speakers' words are never sent for this. Each item must cite your own words as evidence, and items that mention named other people are dropped, so the profile is never a profile of anyone else (this last filter is a heuristic: review the result). You can see, add, edit and delete everything:
   ```bash
   omi-alterego twin profile show
   omi-alterego twin profile add habits "I run every morning"
   omi-alterego twin profile edit 3 "I run at dawn"      # an edited item counts as yours and is never overwritten
   omi-alterego twin profile delete 5                      # a deleted item does not come back on rebuild
   omi-alterego twin profile clear --yes                   # delete everything
   ```
4. **Talk to your twin.**
   ```bash
   omi-alterego twin ask "What did I decide about the release?"
   omi-alterego twin chat                                   # interactive; empty line to leave
   curl -H "Authorization: Bearer $ALTEREGO_API_TOKEN" -H 'Content-Type: application/json' \
        -d '{"message": "Do you run every morning?"}' http://127.0.0.1:8800/v1/twin/chat
   ```
   The twin answers in the first person, in the way your own sentences and style notes show, **using only numbered sources**: *your own sentences* (the segments you labelled as yours), the profile items related to the question, and your goals. It deliberately does **not** use the statements extracted from whole conversations (those also contain what other people said, and the twin must never repeat or characterise them): what others told you stays out unless you yourself said it. E-mail addresses, `http(s)://` and `www.` links and long digit runs in your sentences, profile notes and goals are replaced by `[email]`, `[link]`, `[number]` before they reach a prompt, a stored quote or an answer (spelled-out forms such as "alex at example dot com" or bare domains are not caught). Every answer has `generated_by: "twin"` and starts with the prefix (default `[Twin] `). If the sources do not contain the answer it says it does not know; an answer that cites no real source is **discarded** and replaced by "I'm not sure". With nothing relevant to go on, no model call is made at all. The first reply of every dialogue opens with a fixed "(automated twin of ...)" note. Questions about what or who it is ("are you human / a bot / a computer / really Alex / is there a person behind this?", in English and Italian only) are detected generously, even at the price of a few false alarms, and get a fixed honest answer without the model; any answer in which the model claims to be human, or to be the person ("it's me, in the flesh", "not a bot", "I am Alex"...) is replaced by that statement. These checks are pattern based: they are a safety net, not a guarantee, which is why the prefix and the `generated_by` field are always there as well.

   Example (invented user "Alex"):
   ```text
   $ omi-alterego twin ask "Do you run in the morning?"
   [Twin] Yes, I run every morning before breakfast [1].
       [1] 2026-03-01 (memory) I run every morning before breakfast
   $ omi-alterego twin ask "What is your favourite opera?"
   [Twin] I don't have anything about that.
   ```

### What the twin is, and what it is not

* **It is** a convenience for you: a way to query and hear back your own recordings in your own voice, with sources.
* **It is not you.** It can be wrong, it only knows what was recorded, and it says it is automated.
* **"Cited" does not mean "proven".** Profile items and answers must point to real sentences of yours, and the program checks that the pointers exist, but it cannot check that the text really follows from the cited sentence (the model may overstate "once" as "every day"). Read the cited evidence before relying on anything.
* **It is only ever a model of you.** It cannot be set up to speak as anyone else, and using it to pass yourself off as a different person, or to pass its output off as yours to others, is outside what this project supports.
* **It repeats what *you* said, including what you said about other people.** Your own sentences that mention others are usable sources, and whoever you let chat with the twin (anyone holding your API token or terminal) can get them back. Do not give access to people you would not tell those things.
* **It never speaks for you to other people.** There is no connector to any messaging service and no way for this program to send anything anywhere; the chat is available only to whoever holds your API token or your terminal. Do not paste its answers to others as if you had written them.
* **It never profiles anyone else.** The profile is built from your sentences only, the model is told never to describe or judge other people (it may repeat, with the source, what the sources say they said or did), and items naming other known people are dropped. No voice cloning, no voice recognition, no biometrics.
* **No medical, legal or financial instructions**: on those topics it only repeats what you said.
* **Privacy.** Everything stays in your own database. With a remote LLM provider, excerpts of your sentences, memory and profile are sent to that provider for each answer (you must have acknowledged this with `ALTEREGO_ALLOW_REMOTE_LLM=true`). A local model keeps everything on your machine.

Settings (all optional):

| Variable | Default | Purpose |
|---|---|---|
| `ALTEREGO_TWIN_ENABLED` | `false` | Master switch |
| `ALTEREGO_TWIN_OWNER_NAME` | – | How the twin refers to you when it says what it is ("Alex's automated twin") |
| `ALTEREGO_TWIN_PREFIX` | `[Twin] ` | Put in front of every twin answer; can be changed, never emptied |
| `ALTEREGO_TWIN_TRUST_IS_USER` | `false` | Treat Omi's `is_user` flag as "this is me" when you have not labelled the speaker |
| `ALTEREGO_TWIN_MAX_HISTORY_TURNS` | `6` | Dialogue turns the chat remembers |

### Known limitations of the twin

* **The safety filters are heuristics, not guarantees.** The detection of "are you human?" questions and of answers in which the model claims to be human or to be you works on patterns, in **English and Italian only**; other languages, spaced-out spellings ("h u m a n") and unusual phrasings can slip through. That is why every answer also carries the prefix and the `generated_by: "twin"` field, and why the first reply of a dialogue opens with a fixed note. The note depends on the dialogue the caller sends: a client can fake an earlier twin turn to skip it. The caller is you.
* **Personal-data masking is partial.** E-mail addresses, `http(s)://`/`www.` links and long digit runs are masked; "alex at example dot com", bare domains, addresses, names and other identifying details in your sentences are not.
* **Items naming other people are filtered by a heuristic** (known person entities only), so review your profile.
* **"Cited" is not "proven"**: see above. Small local models make more mistakes.
* **Your responsibility.** You decide who is "you" in each conversation, who may use the twin, and what happens to other people's words that your transcripts contain. The people recorded are entitled to be told and to consent where the law says so; deleting a conversation on the bridge and re-syncing is how their words leave the system. The twin is for **you speaking for yourself**, never for anyone else.

**Consent.** The twin learns from words *you* said. Conversations also contain other people's speech: that stays in the mirror like any other transcript, but it is never used to describe those people. Recording other people has legal obligations in many countries; they are yours.

## HTTP API (optional)

```bash
pip install -e ".[api]"
# .env: ALTEREGO_API_TOKEN=<long random string>   (required; the server refuses to start without it)
omi-alterego serve                    # http://127.0.0.1:8800
curl -H "Authorization: Bearer $ALTEREGO_API_TOKEN" "http://127.0.0.1:8800/v1/search?q=plumber"
curl -H "Authorization: Bearer $ALTEREGO_API_TOKEN" -H 'Content-Type: application/json' \
     -d '{"question": "Who fixed the sink?"}' http://127.0.0.1:8800/v1/ask
```

| Route | |
|---|---|
| `GET /healthz` | status and versions (no token) |
| `GET /v1/search?q=` | memory search |
| `GET /v1/entities`, `GET /v1/entities/{name}` | knowledge graph |
| `GET /v1/tags?days=`, `GET /v1/summaries`, `GET /v1/summaries/{day}` | tag cloud, daily summaries |
| `GET /v1/tasks?status=`, `POST /v1/tasks/{id}/{approve\|discard\|done\|reopen}` | action-item queue |
| `GET/POST /v1/goals`, `POST /v1/goals/{id}/progress`, `POST /v1/goals/{id}/status`, `GET /v1/goals/{id}/notes` | goals |
| `GET /v1/suggestions`, `POST /v1/suggestions/{id}/dismiss` | suggestions |
| `POST /v1/ask` | cited answer (one budgeted LLM call; 429 when the budget is used up) |

The token is accepted as `Authorization: Bearer` or `X-API-Token`, **never in the URL**. The server binds to `127.0.0.1`. **If you leave localhost, put a TLS reverse proxy in front**: the API itself speaks plain HTTP and the token would otherwise travel in clear text.

If a local web frontend calls the API, use the same host name in its address bar and in its requests (`127.0.0.1` or `localhost`, not a mix): the same-origin check compares them literally. `ALTEREGO_ALLOW_INSECURE_NO_API_TOKEN=true` is for local experiments only: it is refused on any non-loopback address, and in that mode the server additionally rejects requests whose `Host` is not a loopback name (DNS rebinding) and cross-origin `POST`s (a website you visit could otherwise approve tasks or change goals on your behalf). Request bodies are capped (64 KB), inputs are bounded, interactive docs and the schema route are disabled, and access logging is off.

## Configuration

All variables are listed with comments in [`.env.example`](.env.example). Without any LLM provider configured the program does nothing that needs a model.

| Variable | Default | Purpose |
|---|---|---|
| `ALTEREGO_LLM_PROVIDER` | `none` | `none`, `ollama`, `openai` or `anthropic` |
| `ALTEREGO_LLM_MODEL` | – | Model name (required with a provider) |
| `ALTEREGO_LLM_BASE_URL` | provider default | Endpoint; `http(s)` only |
| `ALTEREGO_LLM_API_KEY` | – | Required for `anthropic` and remote OpenAI endpoints |
| `ALTEREGO_ALLOW_REMOTE_LLM` | `false` | Must be `true` for any non-local endpoint |
| `ALTEREGO_MAX_LLM_CALLS_PER_DAY` | `200` | Daily budget (UTC); `0` = no calls |
| `ALTEREGO_BRIDGE_URL` / `ALTEREGO_BRIDGE_TOKEN` | `http://127.0.0.1:8000` / – | The bridge's read API and its token |
| `ALTEREGO_API_TOKEN` | – | Required to run `serve` (`ALTEREGO_ALLOW_INSECURE_NO_API_TOKEN=true` only for local experiments) |
| `ALTEREGO_API_HOST` / `ALTEREGO_API_PORT` | `127.0.0.1` / `8800` | Where `serve` listens |
| `ALTEREGO_TIMEZONE` | `UTC` | IANA zone that defines "a day" (e.g. `Europe/Rome`) |
| `ALTEREGO_LANGUAGE` | `English` | Language of tags and summaries |
| `ALTEREGO_DATABASE_PATH` | `./data/alterego.db` | This project's own SQLite file |

"Local" means a loopback address, an RFC 1918 / ULA private address, `localhost`, or a host name you list in `ALTEREGO_LOCAL_LLM_HOSTS`. Link-local addresses (such as the cloud metadata address 169.254.169.254) are never local. In docker compose, list the service name (`localhost,ollama`) only if it really resolves to your own container. A non-local endpoint must also use `https`.

## Operations notes

* **After restoring the bridge from a backup** (its `received_at` values may be lower than before), run `omi-alterego resync` and then `omi-alterego sync`: conversations whose version differs are refreshed, unchanged ones keep their tags and memory.
* Do not run `sync` and `tag`/`extract` at the same time on the same database for best results; if you do, results computed from an outdated version of a conversation are discarded and redone on the next run.
* A conversation whose enrichment fails repeatedly (`ALTEREGO_MAX_ENRICHMENT_ATTEMPTS`, default 3) is set aside so it cannot burn your daily budget; `omi-alterego tag --retry-failed` tries again.

## Known limitations of memory and the graph

* **Entities are merged by name** (case-insensitive). Two different people called "Marco" become one node, and their relations mix; `kg show` lists the conversations behind every entity so you can tell them apart. There is no disambiguation yet.
* `kg invalidate` decisions are remembered and re-applied if the source conversation is re-extracted, but they match by names: renaming an entity in a new extraction starts a new relation.
* Extraction quality depends on the model you choose; small local models make more mistakes. Nothing is inferred beyond what was said, but what was said may be wrong, joking or about someone else.

## Docker

```bash
docker build -t omi-alterego .
docker run --rm --env-file .env -v alterego-data:/data -p 127.0.0.1:8800:8800 omi-alterego          # the API
docker run --rm --env-file .env -v alterego-data:/data omi-alterego omi-alterego nightly           # the nightly job
```

The image runs as a non-root user and keeps its database in `/data`. The single-command setup of everything together (bridge, STT, this project, optional Ollama) is the job of [omi-selfhost-stack](https://github.com/ziomik/omi-selfhost-stack). The Dockerfile here is built and run by that stack's end-to-end test (simulator → bridge → omi-alterego, with a fake LLM); it has not been run with a real LLM provider, and the rewrite has not been repeated on real Omi hardware (the author's pendant is out of service).

## Privacy and security

* **A full local copy of your transcripts is kept.** `omi-alterego sync` mirrors every conversation, including the complete transcript text, into this project's own SQLite file (`ALTEREGO_DATABASE_PATH`). That file is **not encrypted**. It is created readable by its owner only (directory `0700`, file `0600`), but you should still protect it with disk encryption and backups you control. The bridge's own database has the same sensitivity.
* Your transcripts contain other people's speech. Recording-consent laws differ by country; you are responsible for complying with them.
* With a remote provider, transcript excerpts are sent to that provider. Read their terms. With Ollama or another local server, they are not.
* No telemetry, no analytics. This project makes no network calls other than to the bridge you configure and the LLM endpoint you configure.
* Only titles, overviews and (for tags) a bounded excerpt of each transcript are sent to the model, never more than `ALTEREGO_LLM_MAX_INPUT_CHARS` per call.
* Memory and the graph hold statements *about people* (including third parties) derived from recordings. They are stored only in your own SQLite file, every statement points to the conversation it came from, and everything derived from a conversation is rebuilt or removed when that conversation changes. Only what the conversation actually says is extracted; there is no inference or profiling.
* Goals, tasks and suggestions are never executed or sent anywhere: this project has no way to message anyone, change calendars, spend money or call other services on your behalf. They are lists you read.
* The model is treated as an untrusted component: it only returns data that the code validates; it never triggers actions on its own.
* Voice identification (voiceprints) is deliberately **not** part of this project: it is biometric data, also of third parties.

## The three projects

| Project | Role | Version used together |
|---|---|---|
| [omi-selfhost-bridge](https://github.com/ziomik/omi-selfhost-bridge) | webhooks, STT server, read API | 0.2.x or 0.3.x (`api_version` 1); the twin needs 0.3.x |
| **omi-alterego** (this repo) | intelligence layer (+ optional twin) | 0.2.x |
| [omi-selfhost-stack](https://github.com/ziomik/omi-selfhost-stack) | one docker-compose, one `.env`, end-to-end test | 0.2.x |

Details and the contract this project relies on: [docs/compatibility.md](docs/compatibility.md).

## Roadmap

- [x] Config, LLM providers, privacy/cost guards
- [x] Reading the bridge API (versioned contract, incremental sync)
- [x] Tags and daily summaries
- [x] Memory (full-text search) and a knowledge graph
- [x] Goals, action-item approval queue, suggestions
- [x] "Ask" over your own transcripts, with citations; optional HTTP API
- [ ] `omi-selfhost-stack`: one docker-compose for bridge + STT + this project (+ Ollama), with an end-to-end test

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
