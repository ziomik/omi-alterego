# Compatibility between the projects

`omi-alterego` talks to `omi-selfhost-bridge` over HTTP only; there is no shared code. The only coupling is the **read-API contract**, whose version the bridge reports as `api_version` in `GET /healthz`.

| omi-alterego | needs bridge | `api_version` | tested together in |
|---|---|---|---|
| 0.1.x | 0.2.0 or newer | 1 | omi-selfhost-stack 0.1.x (`scripts/e2e.sh`) |
| 0.2.x | 0.2.0 or newer; **0.3.0 or newer for the twin** (`include=segments`) | 1 | omi-selfhost-stack 0.2.x |

`omi-alterego` checks the version before every sync and stops with a clear message if the bridge is older (no `api_version`) or speaks a version it does not know.

## What version 1 of the contract guarantees (relied upon here)

* `GET /healthz` returns `{"status", "version", "api_version"}`, no authentication.
* `GET /api/conversations?order=updated_asc&updated_since=<epoch>&include=transcript,received_at&limit=N` (Bearer token):
  * rows come oldest write first, with `received_at`;
  * `updated_since` is exclusive; `received_at` is strictly increasing per write, so using the last row's `received_at` as the next cursor never skips a row;
  * re-sending a conversation gives it a new, greater `received_at` (edits are picked up);
  * with `include=transcript`, `limit` is at most 100.

New optional parameters or fields do not change `api_version`; an incompatible change would.
