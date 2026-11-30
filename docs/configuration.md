# Configuration

All settings live in one optional YAML file. Without it the application runs
with the defaults in the code; command-line options still work and win.

## Where the file is

| Route | Path |
|---|---|
| Default | `$XDG_CONFIG_HOME/faster-whisper-dictation/config.yaml`, usually `~/.config/faster-whisper-dictation/config.yaml` |
| Environment | `DICTATION_CONFIG=/path/to/config.yaml` |
| Command line | `dictation.py --config /path/to/config.yaml` |

The installed service sets `DICTATION_CONFIG` to
`%h/.config/faster-whisper-dictation/config.yaml`. `install.sh` creates that
file **once**, with the installer's choices (`large-v3`, `cuda`, `float16`,
language `nl`, no short recording limit); it never overwrites an existing file
or symlink. `install.sh --check` reports `NOT CURRENT` when the file is missing,
because the service starts without command-line options and would otherwise fall
back to the code defaults (`base` on CPU, language auto-detect).

[`config.example.yaml`](../config.example.yaml) lists every key, commented out,
with its default. Copy it, or add only the keys you change. A change takes effect
after `systemctl --user restart spraakherkenning`; the file is not watched.
Restart only when no dictation is running.

## Installer dependencies

Every `install.sh` run checks the venv's installed distribution versions against
`requirements.txt`, plus `requirements-wayland.txt` with `--wayland` (also selected
automatically in a Wayland session). Missing or incompatible requirements trigger
one `venv/bin/python3 -m pip install -r ...` for the selected files, followed by
verification. Satisfied requirements skip pip, including in an existing venv.
The installer still applies the service and restarts it as before: run it only
when no dictation is running.

`install.sh --check` performs the same metadata/version check offline, without
pip installation or application imports, before reporting `CURRENT`. It checks
the selected direct requirements, not all transitive dependencies or binary
library health. The checker uses pip's bundled PEP 508 parser and supports the
repository's flat package/version requirements and environment markers. URLs,
extras and pip directives fail closed; extend the checker before using them.
No hash stamp is needed, so removing a package after installation is detected.

## Precedence

From high to low:

1. **Command line** (`-m`, `-l`, `--silence-ms`, ...).
2. **Environment variable**: only the existing `DICTATION_REWRITE_*` variables,
   for example from the older `rewrite.env` (see below). There is no variable per
   key. An empty variable counts as absent.
3. **`config.yaml`**.
4. **Default in the code.**

Options such as `--no-hallucination-filter` or `--transcribe-vad` can only switch
*to* the non-default on the command line; in the YAML file they are plain
booleans (`output.hallucination_filter: false`, `transcription.vad_filter: true`).

## Errors never stop the service

| Situation | Behaviour | Journal line (`DCT-COVERAGE`, kind) |
|---|---|---|
| No file | all defaults | `config_loaded` with `source=defaults` |
| Unreadable, or not valid YAML | all defaults | `config_unreadable` with `reason=yaml_error` and line/column only |
| Top level is not a mapping | all defaults | `config_unreadable` with `reason=not_a_mapping` |
| PyYAML not installed | all defaults | `config_unreadable` with `reason=pyyaml_missing` |
| Unknown key (typo) | ignored | `config_unknown_key` with the key path |
| Wrong type, out of range, not an allowed choice | default for that key | `config_invalid` with key and reason |
| Key name or value that looks like a credential | ignored, never passed on | `config_secret_refused` with the key path |
| Same key set by a higher source | the higher source wins | `config_override` with key and `source=env` or `source=cli` |
| Every start | – | `config_loaded`: `source` (defaults, yaml, unreadable), `file_exists`, number of keys from the file, number refused, and `sources`: for each setting not at its default, which source decided it (`yaml`, `env`, `cli`) |

The journal never shows a value from this file: only key paths, sources and
reasons. The usual start lines (`Loading Whisper model ...`, `Streaming dictation
mode (... language: nl)`, `Rewrite mode: model ...`) still show the effective
model, language, rewrite model and context limit.

```sh
journalctl --user -u spraakherkenning -b | grep -E 'config_|Rewrite mode|language:'
```

The rewrite mode keeps its own checks after merging: an endpoint that is not
https (or loopback), a missing model or an unreadable key file make the mode
unavailable with the same reasons as before (`endpoint_not_https`, ...).

## Secrets

Never put a key, token or password in this file. `rewrite.key_file` is the path
of a file that holds the key; the key is read from it per request and never
logged. Keep that key file at `chmod 600`. The settings file itself holds no
secret and may be readable by others.

## What is deliberately not configurable

Formatting is a per-session key choice, not a setting: Left Alt requests rich
AI rewriting; Left Ctrl requests one-line plain AI rewriting and wins over Alt.
Left Shift selects English. Ordinary dictation remains one-line plain without
AI. All plain MIME payloads are flattened, independent of window detection.
See the full [key table and clipboard safety rules](rewrite_mode.md#use).

Audio formats (16 kHz, 512/1024 frames), helper-program time-outs, the recovery
heuristics, the voice-activity and level thresholds, prompts and the silence
artefact list stay in the code. So do the safety and privacy gates: the secret
filter on the reply context, the https-only endpoint rule, the
zero-data-retention / no-data-collection provider flags, and the LLM log's
secret filter and password-window skip ([llm_log.md](llm_log.md)). A configuration file
must not be able to switch those off.

## Keys

Generated from `settings.py` (`python3 settings.py --doc`); a test keeps this
table and `config.example.yaml` in step with the code.

<!-- settings-table:begin -->
| Key | Type | Default | Range | CLI | Environment | Effect |
|---|---|---|---|---|---|---|
| `model.name` | string | `base` |  | `-m` |  | Whisper model: tiny ... large-v3, or a CTranslate2 model path or ID. |
| `model.device` | string | `cpu` |  | `-v` |  | Inference device: cpu, cuda or auto. |
| `model.compute_type` | string | `int8` |  | `-c` |  | Precision: int8, float16 or float32. |
| `language.default` | string or null | `null` |  | `-l` |  | Recognition language, e.g. nl; null = auto-detect. |
| `language.shift` | string | `en` |  | `--shift-language` |  | Language for a session started with Left-Shift held. |
| `keys.double_key` | string or null | `null` |  | `-d` |  | Key to double-tap; null = <ctrl_r> on Linux, <cmd_r> on macOS. |
| `keys.key_combo` | string or null | `null` |  | `-k` |  | Key combination that toggles instead, e.g. <ctrl>+<alt>+a; null = <win>+z on Windows. |
| `keys.tap_window_s` | float | `0.3` | 0.05–2 |  |  | Most seconds between the two taps of a double tap. |
| `mouse.buttons` | list of strings | `[button8, button9, button10, button11]` |  | `--mouse-buttons` |  | pynput mouse buttons that toggle dictation; [] disables. |
| `mouse.coalesce_s` | float | `0.4` | 0–5 |  |  | Presses within this many seconds count as one. |
| `recording.max_time_s` | int | `30` | ≥ 0 | `-t` |  | Recording limit in seconds; 0 = only the 30-minute session cap. |
| `recording.auto_stop_silence_s` | int | `10` | ≥ 0 | `--auto-stop-silence` |  | Stop after this many seconds of silence; 0 = never. |
| `recording.batch_mode` | bool | `false` |  | `--batch-mode` |  | Original batch mode instead of streaming. |
| `streaming.silence_ms` | int | `1000` | ≥ 1 | `--silence-ms` |  | Pause in milliseconds that ends a speech chunk. |
| `streaming.min_chunk_s` | float | `2.5` | ≥ 0 | `--min-chunk-s` |  | Eager-flush floor in seconds; 0 disables eager flushing. |
| `streaming.max_chunk_s` | float | `10` | ≥ 0.5 | `--max-chunk-s` |  | Eager-flush ceiling in seconds. |
| `streaming.eager_prob` | float | `0.35` | 0–1 | `--eager-prob` |  | Speech probability at or below which a pause is cut early. |
| `streaming.paste_min_s` | float | `12.0` | ≥ 0 | `--paste-min-s` |  | Seconds of audio merged before one paste; 0 = per chunk. |
| `streaming.context_chars` | int | `500` | ≥ 0 | `--context-chars` |  | Characters of earlier text given to Whisper as prompt; 0 = off. |
| `transcription.vad_filter` | bool | `false` |  | `--transcribe-vad` |  | Gate decoding with VAD (off: the phrase filter is used). |
| `recognition.replacements_file` | string or null | `null` |  |  |  | Path of a replacement list (wrong form -> right form) applied to every recognised chunk; null = none. |
| `recognition.chat_context` | bool | `false` |  |  |  | Bias streaming recognition using a verified visible Pi-Dash chat. No effect without a verified chat source. |
| `recognition.chat_context_tokens` | int | `200` | 16–200 |  |  | Maximum Whisper prompt tokens in chat-context mode. |
| `recognition.chat_context_selection_max_age_s` | int | `600` | ≥ 0 |  |  | Maximum age of an add-to-chat selection; 0 = off. |
| `output.hallucination_filter` | bool | `true` |  | `--no-hallucination-filter` |  | Drop chunks that are only a known silence artefact. |
| `output.space_rule_runs` | bool | `true` |  | `--no-space-rule-runs` |  | Type '***' as '* * *' so it never renders as Markdown. |
| `output.ellipsis_style` | string | `space` | space \| single \| keep | `--ellipsis-style` |  | How '...' is typed: space, single or keep. |
| `output.stop_status` | bool | `true` |  |  |  | Paste a [Controle: ...] line after a session with a correction. |
| `output.status_box` | bool | `true` |  |  |  | Wayland: a status box top right while dictation runs (mode, phase, counts; never text). Replaces the context badge; false = badge only (rewrite.context.badge). |
| `output.hold_after_input` | bool | `true` |  |  |  | After stop, a mouse press or typed key may have moved the cursor: text still to come goes to CopyQ/clipboard instead of being pasted. |
| `output.extra_terminal_classes` | list of strings | `[]` |  |  |  | Extra window classes that paste with Ctrl+Shift+V (added to the built-in list). |
| `sounds.start` | string | `assets/granted-04.wav` |  |  |  | Start sound (WAV); relative to the working directory. |
| `sounds.stop` | string | `assets/beepbeep.wav` |  |  |  | Stop sound (WAV); relative to the working directory. |
| `rewrite.endpoint` | string or null | `null` |  |  | `DICTATION_REWRITE_ENDPOINT` | Chat completions URL, https (or loopback); rewrite mode needs it. |
| `rewrite.model` | string or null | `null` |  |  | `DICTATION_REWRITE_MODEL` | Model id; rewrite mode needs it. |
| `rewrite.key_file` | string or null | `null` |  |  | `DICTATION_REWRITE_KEY_FILE` | Path of the file holding the API key; never the key itself. |
| `rewrite.style_file` | string or null | `null` |  |  | `DICTATION_REWRITE_STYLE_FILE` | Path of a short preferences file sent with every call. |
| `rewrite.terms_file` | string or null | `null` |  |  | `DICTATION_REWRITE_TERMS_FILE` | Path of a term list, one term per line. |
| `rewrite.timeout_s` | float | `30` | 1–120 |  | `DICTATION_REWRITE_TIMEOUT_S` | Hard total time-out in seconds. |
| `rewrite.word_factor` | float | `0` | 0–1 |  | `DICTATION_REWRITE_WORD_FACTOR` | Word maximum for long dictations as factor x words; 0 = off. |
| `rewrite.reasoning` | string | `never` | never \| email \| always |  | `DICTATION_REWRITE_REASONING` | Model reasoning before writing: never, email (only when an email may be built) or always. Better order and fewer repetitions, but about 4 s slower. |
| `rewrite.provider_order` | list of strings | `[]` |  |  | `DICTATION_REWRITE_PROVIDER_ORDER` | OpenRouter provider preference, e.g. [together, fireworks]. |
| `rewrite.signature` | string | `""` |  |  | `DICTATION_REWRITE_SIGNATURE` | Name under the sign-off of an email; may span lines. |
| `rewrite.context.max_chars` | int | `100000` | 1000–500000 |  | `DICTATION_REWRITE_CONTEXT_MAX_CHARS` | Most characters of reply context sent. |
| `rewrite.context.primary_max_age_s` | float | `20` | 0–3600 |  |  | Oldest highlighted text (PRIMARY) used as context. |
| `rewrite.context.clipboard_max_age_s` | float | `120` | 0–3600 |  |  | Oldest clipboard text used as context. |
| `rewrite.context.release_selection` | bool | `true` |  |  |  | After a Ctrl+A selection was taken as context, send one Ctrl+Home once the start keys are released. |
| `rewrite.context.badge` | bool | `true` |  |  |  | Show a small corner badge when context was taken (length only). |
| `log.enabled` | bool | `false` |  |  |  | Keep a local, searchable log of every LLM call with its text (docs/llm_log.md). The secret filter and the password-window skip always apply. |
| `log.producer` | string | `DCT` |  |  |  | Producer code written in every llm-call/1 record: 2-6 capitals or digits, starting with a letter. |
| `log.path` | string or null | `null` |  |  |  | Log database; null = $XDG_DATA_HOME/faster-whisper-dictation/llm_log.db. |
| `log.text_days` | int | `90` | 0–36500 |  |  | Days the text (context, dictation, answer) is kept; then wiped, metadata stays; 0 = keep text. |
| `log.meta_days` | int | `730` | 0–36500 |  |  | Days a row (time, model, duration, cost, status) is kept; 0 = keep. |
| `log.context_max_chars` | int | `0` | 0–500000 |  |  | Most characters of context stored per call (beginning and end); 0 = all that was sent. |
| `benchmark.enabled` | bool | `false` |  |  |  | Store complete eligible streaming sessions locally (docs/benchmark.md). |
| `benchmark.directory` | string or null | `null` |  |  |  | Folder name benchmark[-suffix] in ~/.cache/faster-whisper-dictation. |
| `benchmark.max_sessions` | int | `40` | 1–1000 |  |  | At most this many complete benchmark sessions. |
| `benchmark.max_days` | int | `7` | 1–30 |  |  | Benchmark retention in days while the service runs. |
| `benchmark.max_bytes` | int | `268435456` | 65536–1073741824 |  |  | Benchmark byte budget (WAV and JSON). |
| `research.enabled` | bool | `false` |  |  |  | Research mode (AltGr + double tap): the dictation starts one autonomous Pi session in the background and its result is pasted (docs/research.md). Off: AltGr dictates normally. |
| `research.pi_bin` | string or null | `null` |  |  |  | Absolute path of the pi executable; research mode needs it. |
| `research.node_bin` | string or null | `null` |  |  |  | Absolute path of node when it is not on the service PATH (e.g. nvm); null = node from PATH. |
| `research.model` | string | `anthropic/claude-sonnet-5-5` |  |  |  | Pi model as provider/id. Allowed providers: anthropic, openai-codex, openrouter; any other is refused. |
| `research.thinking` | string | `medium` | off \| minimal \| low \| medium \| high \| xhigh \| max |  |  | Pi thinking level. |
| `research.cwd` | string or null | `null` |  |  |  | Working directory of the session (its AGENTS.md and skills apply); research mode needs it. |
| `research.notes_dir` | string | `research_notes` |  |  |  | Directory, relative to research.cwd, where the session may write its own note; nothing else is writable. |
| `research.proposals` | bool | `true` |  |  |  | The session may also add a new file in a folder named issues/ or insert (never change or delete) lines in a PLAN.md under research.cwd. |
| `research.timeout_s` | int | `600` | 30–3600 |  |  | Hard stop of a session in seconds. |
| `research.visible` | bool | `true` |  |  |  | Show the session in the Pi dashboard (PI_DASHBOARD_VISIBLE=1). |
| `research.escape_cancels` | bool | `true` |  |  |  | Escape cancels a running session (AltGr + double tap always does). |
<!-- settings-table:end -->

Notes:

- `language.default: null` means auto-detect; `keys.double_key` and
  `keys.key_combo` at `null` keep the platform defaults (`<ctrl_r>` on Linux).
- `output.extra_terminal_classes` adds window classes to the built-in terminal
  list (kitty, gnome-terminal, konsole, xterm, alacritty, terminator, st,
  wezterm, tilix, urxvt, rxvt); it never replaces it. It selects only the paste
  shortcut, never line breaks or HTML. Left Ctrl explicitly forces terminal
  paste (Ctrl+Shift+V), including for unknown terminals.
- Sound paths, `recognition.replacements_file` and the rewrite file paths may
  start with `~`.
- `recognition.replacements_file`: see [Replacement list](#replacement-list).
- `recognition.chat_context` is an opt-in streaming experiment. It starts one
  background loopback read of the [focused-chat snapshot](wfl_chat_context.md)
  after audio starts, with an 800 ms deadline. The first decode never waits.
  Leave it off until the dashboard serves that contract. It never
  guesses from the window title, Chrome app class, or recent sessions. Terms
  from a fresh add-to-chat selection get first use of the prompt budget, then
  terms from the latest reply. The selection expires after 600 seconds by
  default; `recognition.chat_context_selection_max_age_s: 0` ignores it. The
  feature never changes batch mode or the prompt-free recovery pass. A zero
  `streaming.context_chars` also disables it. Its own journal events and benchmark
  fields contain only counts, source, skip reasons, and timing, not prompt or
  answer text.
- `rewrite.signature` may be a multi-line YAML string; each line goes on its own
  line under the sign-off.

## Replacement list

Whisper tends to mishear the same names the same way, for example a product
name as a similar-sounding word or an acronym as a neighbouring one. A
replacement list fixes those spellings after recognition and changes nothing
else. It is off by default (`recognition.replacements_file: null`).

The list applies to every recognised chunk, right after the silence-artefact
filter and before anything else uses the text: pasting, the rolling Whisper
context, the corrections of the stop check and rewrite mode. For ordinary chunks the raw decode in the
coverage record (`outcome`, field `raw`) stays as Whisper heard it, so a later
review can still count the wrong forms. Batch mode applies the same list.

File format: UTF-8 text, one rule per line, `wrong form -> right form` (or `→`
instead of `->`), with whitespace around the arrow. Blank lines and lines that
start with `#` are ignored.

```text
# Neutral example: two mishearings of one product name and one acronym.
foo ?bar|fubar -> FooBar
xyz -> XYZ
```

- The left side is a Python regular expression, matched **case-insensitively**
  and only **as whole words**: `xyz` matches `Xyz` and `XYZ`, never the inside
  of `xyzzy`. Use `|` for alternatives, `?` for an optional character.
- The right side is literal text, inserted exactly as written.
- Rules apply in file order, each on the result of the rules above it.
- Keep only forms that can mean nothing else in your dictation. A common word
  (`cloud`, `pc`) on the left side changes every sentence that uses it.

Errors never stop dictation:

| Situation | Behaviour | Journal line (`DCT-COVERAGE`, kind) |
|---|---|---|
| Key not set | no list | – |
| File missing, unreadable, a directory, larger than 256 KiB or not UTF-8 | no list | `replacements_unavailable` with `reason` |
| A line without arrow, an empty side, a bad regular expression, or a pattern that matches empty text | that line is skipped | `replacements_rule_skipped` with `line` and `reason` |
| Loaded at start | – | `replacements_loaded` with the number of rules |
| A rule changed a chunk | – | `replacement` with `rule` (`L` + line number) and `count` |

These journal lines never contain a pattern, a replacement or dictated text.
The list is read once at start; after editing it, restart the service when no
dictation runs.

`install.sh --replacements-file=PATH` writes the key into a **new**
`config.yaml` (the path must exist). An existing `config.yaml` is never touched;
add the key by hand:

```yaml
recognition:
  replacements_file: ~/path/to/replacements.txt
```

## The older `rewrite.env`

Before this file existed, the rewrite mode was configured only through
`DICTATION_REWRITE_*` variables in `~/.config/faster-whisper-dictation/rewrite.env`,
which the service reads as an `EnvironmentFile`. That still works and, being an
environment variable, wins over `config.yaml`.

To move it into `config.yaml`:

```sh
venv/bin/python3 settings.py --migrate-env          # show the rewrite: block
venv/bin/python3 settings.py --migrate-env --write  # append it to config.yaml
mv ~/.config/faster-whisper-dictation/rewrite.env ~/.config/faster-whisper-dictation/rewrite.env.bak
systemctl --user restart spraakherkenning           # only when no dictation runs
```

`--write` only appends to an existing `config.yaml` that has no `rewrite:`
section yet; it never creates or overwrites the file. The key file is never
opened, only its path is copied. As long as `rewrite.env` is in place, its
variables still win; the journal then shows `config_override ... source=env`.
