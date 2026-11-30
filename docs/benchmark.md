# Local benchmark corpus

The streaming service keeps no benchmark audio by default. Only enable this for a bounded comparison with the speaker's consent. It captures **whole eligible dictations**, not excerpts, for comparison, not training. Batch mode is not supported.

```yaml
benchmark:
  enabled: true
  directory: null       # ~/.cache/faster-whisper-dictation/benchmark
  max_sessions: 40
  max_days: 7
  max_bytes: 268435456  # 256 MiB of WAV + JSON
```

`directory` may instead be a name like `benchmark-november` under the same local cache parent. Absolute paths, traversal, symlinks and an existing corpus directory not owned by the user with mode `0700` are refused. Verify the cache is on a local filesystem outside all backups and sync roots on the deployment host; the program cannot discover a backup client or exclude this folder from one. Do not copy corpus files elsewhere.

Each session has `audio.wav` (PCM16 mono, 16 kHz, 115.2 MB/109.9 MiB per hour) and `session.json`. Audio comes from the complete coverage ledger, not the trimmed streaming VAD buffer. It includes leading, intervening and trailing silence until the recorder stops, including the final accepted input block. Start/stop refer to captured samples, not audio before the stream opens. A capture with a known input gap is not published. JSON includes the stop trigger and sample count, VAD observations and emitted ranges, effective ASR/streaming options and a replacement-list fingerprint, ASR before/after replacements, stop recovery, paste attempts and the actual plain clipboard text for shortcuts reported sent (and offered HTML separately). The receiving application does not acknowledge paste. Rewrite and research input/output are separate from recognition and actual delivery. Clipboard-only and failed delivery are not counted as pasted. Research captures are published only when the background result finishes, or as a start failure if it could not launch.

Password-manager windows, unidentified targets, secret context hints and text that matches the LLM log's secret detector cause the entire session to be skipped, including WAV. It is a heuristic: ASR can miss a secret and a secret need not match any pattern. **Do not dictate sensitive material while the benchmark is enabled.** Reply context is never stored in this corpus. Existing CopyQ, LLM-log and research/Pi behaviour is unchanged and has independent retention and destinations. Benchmark service journal output is metadata-only; do not use replay `--show-words` in a service or captured terminal.

A bounded background writer publishes complete directories atomically with files `0600`. It prunes the oldest records for byte/count limits and checks expiration at startup, on write and at idle intervals. A full queue, inaccessible directory, or failed write drops the benchmark record, not the dictation. A record that cannot fit is dropped instead of truncated. A killed service can leave a private staging directory until next opt-in start; no age cleanup runs when disabled or stopped. At the end of the trial, disable the setting, restart when no session is active, and remove the selected corpus folder, including any staging data (no recycle-bin copy).

The optional `code` block identifies the recording service, not the replay code. `revision` is the 12-character `DICTATION_REVISION` from the unit, or Git HEAD in the service checkout, or `unknown`. `dirty`, when available, reports Git-tracked changes and non-ignored untracked files relative to checkout HEAD at startup; it does not certify that HEAD matches the installed unit's revision. `service_started_at` is the UTC time at Python entry. `settings_sha256` hashes the resolved startup inputs (defaults, YAML, parsed CLI and rewrite environment), not source labels, YAML formatting, runtime state or the contents of referenced files. The replacement rules retain their separate fingerprint. All four fields are sampled once at startup. Replay reports these under `live.code`, or `null` for older sessions.

## Offline replay

From the checkout containing the harness, using the installed dependencies:

```sh
timeout 600 /path/to/venv/bin/python benchmark_replay.py --model turbo --latest 5 \
  --compute-type int8 --silence-ms 1000 --vad-threshold 0.5 --auto-stop-silence 12
```

The model must already be cached, or `--model` must point at a local model directory. No download, desktop input, clipboard or LLM calls. The CLI is CPU-only, loads one model with two CPU threads, and exits; it never starts a resident GPU model. Use `--session ID` repeatedly for an explicit selection, `--directory benchmark-suffix` for an alternate corpus, and `--replacements FILE` to reproduce the live rules. Check the fingerprint warning. `--transcribe-vad`/`--no-transcribe-vad` override Whisper's own VAD separately from the streaming VAD. `--auto-stop-silence 0` disables simulated silence-stop.

Replays the live VAD, chunking, decoder, filters, replacements and stop-check with a virtual paste target and recorded VAD observation positions. A shorter simulated silence stop can truncate the replay; a longer one cannot recover input beyond the live recording. Simulation cuts at the observed decision, not after live beep/thread delay. No real clipboard, focus or application timing is simulated. Times are sequential processing times, excluding model load, beside measured live first-paste/finalisation times, not equivalent end-to-end latency. A mid-session language change is flagged but not reproduced. Live GPU-OOM fallback is not simulated. Research and rewrite are compared both against actual live paste and against the saved pre-LLM input; replay does not reissue the external request. Word alignment reports missing, extra and changed spans, not a ground-truth error rate. Output is JSON lines; `--show-words` adds private words to spans for local review.
