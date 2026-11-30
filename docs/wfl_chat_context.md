# Focused chat snapshot: WFL → streaming dictation

`GET http://127.0.0.1:18100/api/dictation/chat-context` is a local, read-only snapshot. The client sends no session ID, text, or credentials. WFL owns the foreground/visibility decision, independently of other windows, tabs, clients, and session activity. A Chrome window focused on a different tab must give no context even if it still has a dashboard tab open. A selected but hidden or background tab, a dashboard pane with no chat, an unknown focus state, or multiple competing claims must also give no context. Invalidate the snapshot on focus, visibility or chat loss; an expiring focus attestation is the backstop, not the normal invalidation path. Never use a previous session or previous focus as a fallback.

Return HTTP 200, UTF-8 `application/json`, `Cache-Control: no-store`, no redirect. Examples (the timestamps are illustrative):

```json
{"version":1,"context":null}
{"version":1,"context":{"surface":"chrome_tab","active_origin":"http://127.0.0.1:18100","updated_at":1800000000000,"focused_at":1799999999800,"text":"Elodie doet de GPIO kalibratie."}}
{"version":1,"context":{"surface":"pi_dash_app","active_origin":"http://127.0.0.1:18100","updated_at":1800000000000,"focused_at":1799999999800,"keywords":["GPIO","Elodie"]}}
```

- `surface` must be `pi_dash_app` or `chrome_tab`. `active_origin` must be the exact observed origin `http://127.0.0.1:18100`, without a path. Both must be from the **same foreground-chat observation** as `focused_at`. `chrome_tab` means the actual active tab in the foreground Chrome window, not the browser process, a background dashboard client, or a remembered active tab. If WFL cannot attest both fields it must return `context: null`. Dictation rejects missing fields, unknown surface types and other origins; it does not inspect titles or trust the Chrome app ID as proof on its own.
- `text` is the latest agent reply shown in the focused chat, not a tool result, reasoning trace, user prompt or entire transcript. It is bounded to 32,000 Unicode characters. Alternatively supply at most 32 strings of 1–120 characters in `keywords`. Exactly one representation is required. Do not send session or window identifiers. Do not send secret-looking replies or keywords; the dictation client has a second fail-closed filter.
- Both timestamps are integer Unix milliseconds on the local server. `updated_at` attests that the snapshot still describes the current latest reply, not the publication time of that reply. `focused_at` attests a current observation that the dashboard chat is visible and foregrounded. Refresh the attestations while observation is valid, including for an unchanged reply (e.g. every 250 ms). Dictation rejects either timestamp if older than 1,000 ms or in the future.
- The wire-body limit is 192,000 bytes. Return `context: null` if there is no verified focused reply or if WFL cannot provide one within the bound. The client does not retry, follow redirects, or persist the response. HTTP/transport errors, malformed payloads, stale attestations, secret matches and responses not ready before the first normal decode all leave the legacy rolling prompt unchanged.
- One background request starts after the microphone starts, with a 50 ms monotonic acceptance deadline plus a transport deadline bounded to the remaining time. It uses the system `curl` with local-only options and a subprocess timeout. If `curl` is absent, recognition works as before. No Python dependencies are added. The endpoint remains off in dictation settings until the producer is ready.

The fixture at `tests/fixtures/wfl_chat_context.json` and the tests in `tests/test_chat_context.py` exercise the consumer contract. They do not prove browser focus tracking on the producer side.

## Consumer source interface

`wfl_chat_source.py` alone knows the WFL transport, wire format, and freshness rules. Streaming `App(args, context_source=...)` can take another `chat_context.ContextSource(name, read)`; without one it uses WFL. `read(deadline)` must enforce the monotonic I/O deadline, prove permissions, focus and freshness for its own source, and return a `ContextInput` with either text or a tuple of terms, or `None` when it cannot prove context. `name` is a static identifier for metadata, never input data. The common pipeline applies the same secret check, extraction, token limit, and rolling prompt for every source. This does not ship a screen reader or grant screen access.
