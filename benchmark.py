"""Opt-in session corpus. The live path never writes files itself."""
import fcntl
import hashlib
import json
import os
import queue
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from llm_log import filter_secrets, is_password_window
from rich_text import single_line
from settings import SCHEMA

RATE = 16000
CAPTURE_ARGS = ('model_name', 'device', 'compute_type', 'context_chars', 'transcribe_vad',
                'no_hallucination_filter', 'no_space_rule_runs', 'ellipsis_style',
                'paste_min_s', 'silence_ms', 'min_chunk_s', 'max_chunk_s', 'eager_prob',
                'auto_stop_silence', 'max_time')
SESSION_ID = re.compile(r'[0-9]{20}-[0-9a-f]{32}')
REVISION = re.compile(r'[0-9a-f]{12}')
SETTINGS_SHA256 = re.compile(r'[0-9a-f]{64}')


def cache_root():
    # Do not follow XDG_CACHE_HOME into a synced directory.
    return Path.home() / '.cache' / 'faster-whisper-dictation'


def corpus_path(name=None):
    name = 'benchmark' if name is None else name
    if not re.fullmatch(r'benchmark(?:-[a-z0-9_-]+)?', name):
        raise ValueError('benchmark.directory must be a benchmark[-suffix] folder name')
    return cache_root() / name


def replacements_digest(replacements):
    if not replacements:
        return None
    data = [(pattern.pattern, pattern.flags, text) for _, pattern, text in replacements.rules]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def git_at_start(root, *args):
    # A linked worktree has a .git file. Do not resolve an enclosing repo
    # if the service was copied out of its checkout.
    if not (root / '.git').exists():
        return None
    try:
        return subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), *args],
                                       stderr=subprocess.DEVNULL, timeout=1).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def settings_digest(args, rewrite_environ):
    # Hash merged startup inputs, not YAML bytes, source labels, or the
    # contents of referenced files (in particular the rewrite key file).
    values = {}
    for setting in SCHEMA:
        if setting.dest:
            value = getattr(args, setting.dest)
        elif setting.env:
            value = rewrite_environ.get(setting.env)
        else:
            value = args.settings.get(setting.path)
        values[setting.path] = float(value) if setting.kind == 'float' and isinstance(value, int) else value
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def code_at_start(args, rewrite_environ, service_started_at):
    root = Path(__file__).resolve().parent
    revision = os.environ.get('DICTATION_REVISION', '')
    if not REVISION.fullmatch(revision):
        head = git_at_start(root, 'rev-parse', '--verify', 'HEAD')
        candidate = head[:12].decode('ascii', errors='replace') if head else ''
        revision = candidate if REVISION.fullmatch(candidate) else 'unknown'
    code = dict(revision=revision,
                service_started_at=datetime.fromtimestamp(service_started_at, timezone.utc).isoformat(),
                settings_sha256=settings_digest(args, rewrite_environ))
    status = git_at_start(root, 'status', '--porcelain=v1', '--untracked-files=normal')
    if status is not None:
        code['dirty'] = bool(status)
    return code


def from_settings(args, diagnostic, *, rewrite_environ, service_started_at):
    loaded = args.settings
    if not loaded.get('benchmark.enabled'):
        return None
    return Store(corpus_path(loaded.get('benchmark.directory')),
                 loaded.get('benchmark.max_sessions'), loaded.get('benchmark.max_days'),
                 loaded.get('benchmark.max_bytes'), diagnostic,
                 code=code_at_start(args, rewrite_environ, service_started_at)).start()


class Store:
    def __init__(self, path, count, days, size, diagnostic, *, code=None):
        self.path, self.count, self.age, self.size = path, count, days * 86400, size
        self.diagnostic = diagnostic
        self.code = code
        self.jobs = queue.Queue(maxsize=2)

    def warn(self, reason, exc=None):
        try:
            self.diagnostic('benchmark_dropped', reason=reason,
                            **({'error': type(exc).__name__} if exc else {}))
        except Exception:
            pass

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def submit(self, frames, metadata):
        try:
            self.jobs.put_nowait((frames, metadata))
        except queue.Full:
            self.warn('queue_full')

    @contextmanager
    def _locked(self):
        if self.path.resolve() != self.path:
            raise PermissionError('corpus path traverses a symlink')
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.path.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError('corpus directory must be owned by user and mode 0700')
        fd = os.open(self.path / '.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for p in self.path.glob('.stage-*'):
                if not p.is_symlink() and p.is_dir():
                    shutil.rmtree(p)
            yield

    def _prune(self, incoming=0):
        rows = []
        cutoff = time.time() - self.age
        for p in sorted(self.path.iterdir()):
            if not SESSION_ID.fullmatch(p.name) or p.is_symlink() or not p.is_dir():
                continue
            if int(p.name.split('-')[0]) / 1e9 < cutoff:
                shutil.rmtree(p)
            else:
                rows.append((p, sum(f.lstat().st_size for f in p.iterdir())))
        total = sum(size for _, size in rows)
        limit = self.count - bool(incoming)
        for index, (p, size) in enumerate(rows):
            if len(rows) - index <= limit and total + incoming <= self.size:
                break
            shutil.rmtree(p)
            total -= size

    def _write(self, frames, metadata):
        with self._locked():
            # If a recognisable secret is in any stage, drop audio too: masking
            # text alone still leaves the spoken value in the WAV.
            if self.code is not None:
                metadata = dict(metadata, code=self.code)
            if metadata_contains_secret(metadata):
                self._prune()
                self.warn('secret')
                return
            payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode()
            audio_bytes = sum(map(len, frames))
            if audio_bytes != 2 * metadata['samples']:
                self.warn('incomplete_audio')
                return
            incoming = audio_bytes + 44 + len(payload)
            if incoming > self.size or time.time() - metadata['created_ns'] / 1e9 > self.age:
                self._prune()
                self.warn('size_or_age')
                return
            self._prune(incoming)
            name = f"{metadata['created_ns']:020d}-{uuid.uuid4().hex}"
            with tempfile.TemporaryDirectory(prefix='.stage-', dir=self.path) as stage:
                stage = Path(stage)
                with private_file(stage / 'session.json') as out:
                    out.write(payload)
                with private_file(stage / 'audio.wav') as out, wave.open(out, 'wb') as wav:
                    wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                    wav.setnframes(audio_bytes // 2)
                    for frame in frames:
                        wav.writeframesraw(frame)
                stage.rename(self.path / name)

    def _run(self):
        try:
            with self._locked():
                self._prune()
        except Exception as exc:
            self.warn('storage_error', exc)
        while True:
            try:
                try:
                    frames, metadata = self.jobs.get(timeout=60)
                except queue.Empty:
                    frames = metadata = None
                if frames is None:
                    with self._locked():
                        self._prune()
                else:
                    self._write(frames, metadata)
            except Exception as exc:
                self.warn('storage_error', exc)
            finally:
                frames = metadata = None


def private_file(path):
    return os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb')


def metadata_contains_secret(metadata):
    # Exempt only these technical fields at their exact schema paths. Keep
    # scanning every other value, including any newly added content fields.
    for key, value in metadata.items():
        if key == 'replacements_sha256':
            continue  # Generated SHA-256, not dictation content.
        if key == 'code' and isinstance(value, dict):
            digest = value.get('settings_sha256')
            if isinstance(digest, str) and SETTINGS_SHA256.fullmatch(digest):
                value = {k: v for k, v in value.items() if k != 'settings_sha256'}
        if key == 'config' and isinstance(value, dict):
            # A local ASR model path can contain a snapshot digest.
            value = {k: v for k, v in value.items() if k != 'model_name'}
        if contains_secret(value):
            return True
    # The source also filters a keyword array as one string. Apply the same
    # check to the retained wire arrays, even to an expired selection.
    chat = metadata.get('chat_capture') or {}
    observation = chat.get('observation') or {}
    context = observation.get('response', {}).get('context') or {}
    return any(contains_secret(' '.join(part.get('keywords', ())))
               for part in (context, context.get('selection') or {}))


def contains_secret(value):
    if isinstance(value, str):
        return bool(filter_secrets(value)[1])
    if isinstance(value, dict):
        return any(map(contains_secret, value.values()))
    if isinstance(value, (list, tuple)):
        return any(map(contains_secret, value))
    return False


class Capture:
    def __init__(self, store, args, session, replacements):
        self.store = store
        self.started = session.started_at
        self.frames = ()
        self.excluded = False
        self.deferred = False
        self.meta = dict(schema=1, created_ns=time.time_ns(), mode=session.mode,
                         rewrite_mode=session.rewrite,
                         output_language=session.output_language if isinstance(session.output_language, str) else None,
                         config={key: getattr(args, key) for key in CAPTURE_ARGS},
                         replacements_sha256=replacements_digest(replacements),
                         vad=[], queue_ranges=[], chunks=[], recovery_decodes=[], pastes=[], delivery=[],
                         decodes=[], chat_capture=dict(lookup=dict(reason='disabled', ms=0.0),
                                                       observation=None, keywords=[], seeded=False, budget=None))

    def check_focus(self, replayer, expected):
        if not expected:
            self.excluded = True
        elif getattr(replayer, 'shell', None) is not None:
            wid, window_class = replayer.shell.focus()
            if wid != expected:
                self.excluded = True
            self.focus(window_class)
        elif replayer.window_id() == expected:
            self.focus(replayer._get_active_window_class())
        else:
            self.excluded = True

    def focus(self, window_class):
        if not isinstance(window_class, str) or not window_class or is_password_window(window_class):
            self.excluded = True
        if window_class == 'chrome-cgblkoehdlkipfpmndielbgnchanlhop-default':
            self.meta['pi_dash_app_seen'] = True  # app detection, not chat/session proof

    def vad(self, offset, size, timestamps, trailing, stop):
        self.meta['vad'].append(dict(at_sample=offset + size, buffer_start=offset,
                                     speech=[(offset + int(t['start']), offset + int(t['end']))
                                             for t in timestamps],
                                     trailing_s=trailing, stop=bool(stop)))

    def enqueue(self, start, size, boundary):
        self.meta['queue_ranges'].append(dict(start=start, end=start + size, boundary=boundary))

    def chat_lookup(self, lookup, reason, budget, seeded):
        if self.excluded:
            return
        if lookup is not None and lookup.reason == 'secret':
            self.excluded = True
            self.store.warn('secret')
            return
        self.meta['chat_capture'] = dict(
            lookup=dict(reason=reason, ms=lookup.ms if lookup else 0.0,
                        source=lookup.source if lookup else None,
                        source_reason=lookup.reason if lookup else None),
            observation=lookup.observation if lookup else None,
            keywords=list(lookup.keywords) if lookup else [], seeded=seeded, budget=budget)

    def chat_completion(self, lookup):
        """Record an unapplied but completed observation without changing the live outcome."""
        if self.excluded or lookup is None:
            return
        if lookup.reason == 'secret':
            self.excluded = True
            self.store.warn('secret')
            return
        chat = self.meta['chat_capture']
        if (chat['observation'] is None and chat['lookup']['reason'] in
                ('first_chunk_before_lookup', 'language_changed', 'no_normal_decode')):
            chat.update(observation=lookup.observation, keywords=list(lookup.keywords),
                        completion=dict(reason=lookup.reason, ms=lookup.ms, source=lookup.source))

    def decode(self, start, size, kind, prompt, keywords, tokens, language, vad_filter):
        if not self.excluded:
            self.meta['decodes'].append(dict(start=start, end=start + size, kind=kind,
                                             prompt=prompt, keywords=keywords, tokens=tokens,
                                             language=language, vad_filter=vad_filter))

    def chunk(self, start, size, worker, raw, delivered, seconds):
        self.meta['chunks'].append(dict(start=start, end=start + size, raw=raw,
                                        before_replacements=getattr(worker, 'last_before_replacements', raw),
                                        after_replacements=getattr(worker, 'last_after_replacements', delivered),
                                        after_discard=delivered, seconds=seconds,
                                        chat_context=getattr(worker, 'last_chat_prompt', None),
                                        language=getattr(worker, 'language', None)))

    def recovery(self, worker, audio, text):
        self.meta['recovery_decodes'].append(dict(samples=len(audio), raw=getattr(worker, 'last_raw', text),
                                                 before_replacements=getattr(worker, 'last_before_replacements', text),
                                                 after_replacements=text))

    def paste(self, text, result, html=None):
        if not result:
            return
        self.focus(result.get('app'))
        pasted = bool(result.get('ok')) and not result.get('held')
        self.meta['delivery'].append('pasted' if pasted else 'held' if result.get('held') else 'failed')
        if pasted:
            self.meta['pastes'].append(dict(text=single_line(text),
                                            html=html if result.get('html_offered') else None,
                                            since_start_s=time.monotonic() - self.started))

    def snapshot(self, session, worker):
        if self.excluded or getattr(session, 'context_secret', False):
            return
        self.frames = tuple(session.ledger.frames)
        vad = asdict(session.recorder.vad_options)
        if vad['max_speech_duration_s'] == float('inf'):
            vad['max_speech_duration_s'] = None  # JSON null = unlimited
        self.meta.update(samples=session.ledger.samples, language=worker.language,
                         chat_context=getattr(session, 'chat_lookup', None),
                         streaming_vad=vad,
                         stop_source=('sample_limit' if getattr(session.recorder, 'benchmark_sample_limit', False)
                                      else getattr(session, 'benchmark_stop_source', 'unknown')),
                         stop_request_s=(session.stopped_at - self.started if session.stopped_at else None))

    def finish(self, session, context=None):
        try:
            if (self.excluded or not self.frames or getattr(session, 'context_secret', False)
                    or getattr(session.recorder, 'benchmark_incomplete', False)):
                return
            self.meta['coverage'] = [dict(start=e['start'], end=e['end'], outcome=e['outcome'],
                                          recovery={k: v for k, v in (e['recovery'] or {}).items()
                                                    if k in ('raw', 'text', 'duplicate', 'silent')})
                                     for e in session.ledger.entries]
            if contains_secret(context):
                return
            self.meta['final_text'] = ''.join(p['text'] for p in self.meta['pastes'])
            if any(contains_secret(' '.join(c[key] for c in self.meta['chunks']))
                   for key in ('raw', 'before_replacements', 'after_replacements')):
                self.store.warn('secret')
                return
            self.meta['finished_s'] = time.monotonic() - self.started
            self.store.submit(self.frames, self.meta)
        finally:
            self.frames = ()


def event(obj, method, *args):
    """No benchmark exception is allowed to affect live dictation."""
    capture = getattr(obj, 'benchmark_capture', None)
    if capture is not None:
        try:
            getattr(capture, method)(*args)
        except Exception as exc:
            capture.excluded = True
            capture.store.warn('capture_error', exc)
