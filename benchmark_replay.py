"""Offline CPU replay: local Whisper only, no desktop input, clipboard or LLM."""
import argparse
import contextlib
import difflib
import json
import os
import queue
import re
import sys
import time
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from benchmark import RATE, SESSION_ID, corpus_path, replacements_digest
from rich_text import single_line


def word_diff(live, replay, show_words=False):
    a, b = (re.findall(r"\w+(?:['’]\w+)*", s.casefold()) for s in (live, replay))
    counts = dict(missing=0, extra=0, changed=0)
    pieces = []
    for tag, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        changed = min(j-i, l-k)
        counts['changed'] += changed
        counts['missing'] += j-i-changed
        counts['extra'] += l-k-changed
        piece = dict(kind=tag, live_range=[i, j], replay_range=[k, l])
        if show_words:
            piece.update(live=a[i:j], replay=b[k:l])
        pieces.append(piece)
    return dict(live_words=len(a), replay_words=len(b), difference_words=sum(counts.values()),
                **counts, pieces=pieces)


def recorded_prompt_inputs(frames, meta):
    """Yield the exact live prompt and audio slice per attempt, in call order.

    Pass PCM16LE WAV data (without the header). This path intentionally does
    not rerun VAD or regenerate prompts from different model outputs.
    """
    import numpy as np

    if 'decodes' not in meta:
        raise ValueError('session did not record decode prompts')
    if len(frames) != 2 * meta['samples']:
        raise ValueError('incomplete WAV')
    for decode in meta['decodes']:
        start, end = decode['start'], decode['end']
        if not 0 <= start < end <= meta['samples']:
            raise ValueError('invalid recorded decode range')
        audio = np.frombuffer(frames, dtype='<i2', count=end - start, offset=2 * start)
        options = dict(beam_size=5, initial_prompt=decode['prompt'], vad_filter=decode['vad_filter'])
        if decode['language']:
            options['language'] = decode['language']
        yield audio.astype(np.float32) / 32768, options


def replay_recorded_prompts(model, frames, meta):
    """Run exact recorded requests on a local model; yield raw text privately."""
    for audio, options in recorded_prompt_inputs(frames, meta):
        segments, _ = model.transcribe(audio, **options)
        yield ''.join(segment.text for segment in segments).lstrip()


def replay(dct, worker, frames, meta, cfg):
    """Feed original frame boundaries and VAD observation positions, not the mic."""
    t0 = time.perf_counter()
    app = dct.App.__new__(dct.App)
    app.args = SimpleNamespace(paste_min_s=cfg['paste_min_s'])
    app.benchmark_private = True
    app.transcription_worker = worker
    app.active = False
    ledger = dct.CoverageLedger()
    ledger.benchmark_private = True
    tq, pq = queue.Queue(), queue.Queue()
    recorder = dct.StreamingRecorder(tq, silence_ms=cfg['silence_ms'],
                                     auto_stop_silence_s=cfg['auto_stop_silence'],
                                     on_auto_stop=lambda: None, min_chunk_s=cfg['min_chunk_s'],
                                     max_chunk_s=cfg['max_chunk_s'], eager_prob=cfg['eager_prob'], ledger=ledger)
    vad = dict(meta['streaming_vad'], min_silence_duration_ms=cfg['silence_ms'])
    if vad['max_speech_duration_s'] is None:
        vad['max_speech_duration_s'] = float('inf')
    if cfg.get('vad_threshold') is not None:
        vad['threshold'] = cfg['vad_threshold']
    recorder.vad_options = replace(recorder.vad_options, **vad)
    worker.reset_context()
    worker.language = meta['language']
    for name in ('context_chars', 'ellipsis_style'):
        setattr(worker, name, cfg[name])
    worker.vad_filter = cfg['transcribe_vad']
    worker.filter_hallucinations = not cfg['no_hallucination_filter']
    worker.space_rule_runs = not cfg['no_space_rule_runs']
    # Replay the observed scheduler, including a repeated check at one sample index.
    iter_ticks = iter(t['at_sample'] for t in meta['vad'])
    tick = next(iter_ticks, None)
    stop = 'recorded_end'
    for start in range(0, len(frames), recorder.FRAMES_PER_BUFFER * 2):
        frame = frames[start:start + recorder.FRAMES_PER_BUFFER * 2]
        recorder._raw_frames.append(ledger.capture(frame))
        while tick is not None and tick <= ledger.samples:
            if recorder._check_and_send_chunks(spawn_stop=False):
                stop = 'simulated_silence'
                break
            tick = next(iter_ticks, None)
        if stop == 'simulated_silence':
            break
    tail = recorder._get_all_audio_fp32()
    processed = recorder._vad_processed_samples
    if tail is not None and len(tail) > processed:
        recorder._enqueue(tail[processed:], True, processed)
    tq.put(None)
    held = meta['rewrite_mode']
    session = dct.App.Session(tq, pq, ledger, recorder, rewrite=held)
    app.session = session
    out = []
    first = None

    def output(text, status=None):
        nonlocal first
        if first is None:
            first = time.perf_counter() - t0
        out.append(single_line(text))
        return dict(ok=True, path='copyq')

    app._paste = lambda session, text, **_: output(text)
    app._deliver_rewrite = lambda session, text, status: output(text) if text else None
    # Never load a second model or retry with CUDA during replay.
    app._stop_check = lambda ledger, deliver, **kw: ledger.finish(
        lambda audio: worker.transcribe_chunk(audio, recovery=True), deliver,
        is_artifact=dct.is_hallucination, discard_recovery=dct.transcript_discard_reason, **kw)
    app._await_previous = lambda session: None  # no desktop target or session handover
    app._transcription_loop(session)
    if held:
        app._rewrite_session(session)
    else:
        app._typing_session(session)
    return ''.join(out), dict(stop=stop, samples=ledger.samples, first_output_compute_s=first,
                              total_compute_s=time.perf_counter() - t0)


def positive(value):
    num = int(value)
    if num < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return num


def nonnegative(value):
    num = int(value)
    if num < 0:
        raise argparse.ArgumentTypeError('must be non-negative')
    return num


def probability(value):
    num = float(value)
    if not 0 < num < 1:
        raise argparse.ArgumentTypeError('must be between 0 and 1')
    return num


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', help='benchmark[-suffix] under the local cache')
    p.add_argument('--model', required=True, help='existing local model directory or cached model name')
    p.add_argument('--compute-type', default='int8')
    p.add_argument('--session', action='append', help='session directory ID, repeatable')
    p.add_argument('--latest', type=positive, default=5)
    p.add_argument('--silence-ms', type=positive)
    p.add_argument('--auto-stop-silence', type=nonnegative, help='seconds; 0 disables')
    p.add_argument('--vad-threshold', type=probability)
    p.add_argument('--transcribe-vad', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--replacements', type=Path, help='existing replacement list (pass the live version)')
    p.add_argument('--show-words', action='store_true', help='include private words in stdout; use a private terminal')
    args = p.parse_args(argv)
    try:
        root = corpus_path(args.directory)
        if root.resolve() != root:
            raise ValueError('symlink in corpus path')
        names = args.session or [d.name for d in sorted(root.iterdir(), reverse=True)
                                 if SESSION_ID.fullmatch(d.name) and not d.is_symlink() and d.is_dir()][:args.latest]
        if not names or any(not SESSION_ID.fullmatch(name) for name in names):
            raise ValueError('no valid session selection')
        if args.replacements and not args.replacements.is_file():
            raise ValueError('missing replacement list')
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    # Use the import-safe backend on headless systems. No Wayland client is created.
    os.environ['XDG_SESSION_TYPE'] = 'wayland'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import dictation as dct
    import replacements
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        dct.REPLACEMENTS = replacements.load(str(args.replacements)) if args.replacements else None
        model = dct.TranscriptionWorker(args.model, 'cpu', args.compute_type,
                                        model_options=dict(local_files_only=True, cpu_threads=2))
    errors = False
    for name in names:
        try:
            session = root / name
            if any(p.is_symlink() for p in (session, session / 'session.json', session / 'audio.wav')):
                raise ValueError('symlink in session')
            meta = json.loads((session / 'session.json').read_bytes())
            if meta['schema'] != 1:
                raise ValueError('incompatible session schema')
            with wave.open(str(session / 'audio.wav'), 'rb') as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
                        1, 2, RATE, meta['samples']):
                    raise ValueError('incompatible WAV')
                frames = wav.readframes(meta['samples'])
                if len(frames) != 2 * meta['samples']:
                    raise ValueError('incomplete WAV')
            cfg = dict(meta['config'])
            for key in ('silence_ms', 'auto_stop_silence', 'vad_threshold', 'transcribe_vad'):
                value = getattr(args, key)
                if value is not None:
                    cfg[key] = value
            with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
                text, measured = replay(dct, model, frames, meta, cfg)
            row = dict(session=name, mode=meta['mode'], model=args.model, compute_type=args.compute_type,
                       reference='live output, not ground truth',
                       live=dict(code=meta.get('code'), stop=meta['stop_source'], samples=meta['samples'],
                                 first_paste_s=next((p['since_start_s'] for p in meta['pastes']), None),
                                 finished_s=meta['finished_s'],
                                 chat_context=meta.get('chat_context'),
                                 chat_seeded_chunks=sum((c.get('chat_context') or {}).get('keywords', 0) > 0
                                                        for c in meta['chunks'])),
                       replay=dict(measured, chat_context='off'),
                       replacements_warning=replacements_digest(dct.REPLACEMENTS) != meta['replacements_sha256'],
                       language_changed_live=any(c['language'] != meta['language'] for c in meta['chunks']),
                       vs_live_paste=word_diff(meta['final_text'], text, args.show_words))
            if 'llm_input' in meta:
                row['vs_live_llm_input'] = word_diff(meta['llm_input'], text, args.show_words)
                row['note'] = 'Only ASR and inline recovery replayed, not the LLM.'
            print(json.dumps(row, ensure_ascii=False))
        except Exception as exc:
            errors = True
            print(json.dumps(dict(session=name, error=type(exc).__name__)), file=sys.stderr)
    return int(errors)


if __name__ == '__main__':
    raise SystemExit(main())
