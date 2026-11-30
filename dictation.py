import time

# Capture the start of the Python entry point before importing the audio stack.
SERVICE_STARTED_AT = time.time()

import enum
import os
import threading
import queue
import argparse
import platform
import subprocess
import re
import pyaudio
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps, VadOptions, get_vad_model
WAYLAND: bool = os.environ.get('XDG_SESSION_TYPE') == 'wayland'
if WAYLAND:
    from wayland_io import keyboard, mouse
else:
    from pynput import keyboard
    from pynput import mouse
from transitions import Machine
from coverage_ledger import (CoverageLedger, diagnostic, MAX_SECONDS, RATE, audio_stats, silent_audio,
                             HELD_FOR_REWRITE)
import context_badge
import context_capture
import rewrite
import selection_release
import settings

# PortAudio paInputOverflowed: input samples were dropped by the driver.
INPUT_OVERFLOWED_ERRNO = -9981  # pyaudio.paInputOverflowed


# Sentinel: distinguishes "caller passed no language" (keep current) from an
# explicit language=None ("auto-detect this session"). Used by App.start /
# BatchApp.start so the momentary hotkey selection sets the language every
# session without the combo-mode toggle() path resetting a forced -l language.
_UNSET = object()

# Set once at start by apply_settings() from config.yaml; these defaults keep
# the behaviour without a settings file.
SOUND_START = 'assets/granted-04.wav'
SOUND_STOP = 'assets/beepbeep.wav'
REWRITE_ENVIRON = None    # None: rewrite.load_config reads os.environ
CONTEXT_MAX_AGES = None   # None: context_capture's own PRIMARY/CLIPBOARD limits
RELEASE_SELECTION = True  # rewrite.context.release_selection
CONTEXT_BADGE = True      # rewrite.context.badge
STATUS_BOX = True         # output.status_box (Wayland only; replaces the badge)
HOLD_AFTER_INPUT = True   # output.hold_after_input
# A mouse press this long after a thumb-button stop or start is that gesture
# itself (mouse.coalesce_s 0.4 plus margin), not a click that moved the caret.
GESTURE_PRESS_S = 0.5
REPLACEMENTS = None       # recognition.replacements_file, as a replacements.ReplacementList

# ---------------------------------------------------------------------------
# Output hygiene: hallucination filter + horizontal-rule guard
# ---------------------------------------------------------------------------
#
# Whisper was trained on subtitled video, so a chunk without real speech does
# not decode to an empty string -- it decodes to the most likely *subtitle* for
# silence. On this machine (nl, large-v3) that is a small, stable set: a
# broadcaster ident, a sign-off, and a literal '***' filler. Measured over 60
# days of journal output: 93x '***', 29x 'TV Gelderland 2021', 33x a
# 'dank u/je wel' variant, nearly all on chunks shorter than two seconds.
#
# First line of defence is vad_filter on the transcribe call, so silence never
# reaches the decoder. This list is the second net, for chunks carrying just
# enough noise to pass VAD. Only a chunk that is *entirely* one of these
# phrases is dropped, never a phrase inside a real sentence, and every drop is
# printed so nothing disappears silently from the journal.
# Standalone thanks are ambiguous without labelled audio: reject the exact
# phrases regardless of level. Thanks inside a longer sentence are unaffected.
THANK_PHRASES = (
    'dank u wel', 'dank je wel', 'dankjewel',
    'dank u wel voor het kijken', 'dank je wel voor het kijken',
    'bedankt voor het kijken', 'dank u wel voor het luisteren',
    'thank you for watching', 'thanks for watching',
)

HALLUCINATION_PHRASES = (
    'tv gelderland 2021',
    'ondertiteling door de amara.org gemeenschap',
    'ondertiteld door de amara.org gemeenschap',
    'ondertiteling',
    'muziek',
    'applaus',
    # Subtitle sound captions (17/10: 'ZANG EN MUZIEK' on 10.5 s of silence).
    'zang',
    'zang en muziek',
    'geluid van machines',
    'muziek en zang',
    'muziek speelt',
    'rustige muziek',
    'spannende muziek',
    'vrolijke muziek',
    'gelach',
    'stilte',
    'ondertitels ingevoegd door de amara.org gemeenschap',
    'ondertiteling ingevoegd door de amara.org gemeenschap',
    'subtitles by the amara.org community',
)

# A run of three or more of these characters renders as a horizontal rule in
# Markdown (and as a table separator, setext heading or bullet elsewhere), so a
# dictated pause must never survive as an unbroken run.
_RULE_RUN_RE = re.compile(r'([*\-_=~#])\1{2,}')

# Dots are handled separately: they never form a Markdown rule on their own,
# but a dictated pause still gets auto-formatted into a dash by editors and
# chat clients. --ellipsis-style decides what a pause becomes.
_ELLIPSIS_RE = re.compile(r'\.{3,}|\u2026+')


def _phrase_key(text):
    """Normalise a chunk for comparison: lowercase, letters/digits only."""
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


_THANK_KEYS = frozenset(_phrase_key(p) for p in THANK_PHRASES)
_HALLUCINATION_KEYS = frozenset(_phrase_key(p) for p in HALLUCINATION_PHRASES)

# Families rather than single strings, still whole-chunk only:
# a broadcaster ident with any year, a subtitle credit line ("Ondertiteling
# door ...", "Subtitles by ..."), and a chunk made only of sound-caption words
# ("MUZIEK. ZANG.", "muziek en applaus").
_IDENT_RE = re.compile(r'^tv gelderland(?: \d{2,4})?$')
_CREDIT_RE = re.compile(r'^(?:ondertitel\w*|subtitle[sd]?)\b.*\b(?:door|by|amara|ingevoegd|gemeenschap|community)\b')
_SOUND_WORDS = frozenset(('muziek', 'zang', 'applaus', 'gelach', 'gejuich', 'stilte',
                          'music', 'applause', 'laughter', 'silence', 'singing'))
# "(muziek speelt)", "[Gelach]", "*zucht*": a short chunk wholly in caption brackets.
_BRACKETED_RE = re.compile(r'^[\[(\u266a*]+[^\[\]()]{1,40}[\])\u266a*]+[.!]?$')


def is_hallucination(text):
    """True when the whole chunk is a known silence artefact rather than speech."""
    stripped = text.strip()
    if not stripped:
        return False
    # A chunk of pure punctuation ('***', '...', '.') carries no words at all.
    if not re.search(r'[a-zA-Z0-9]', stripped):
        return True
    key = _phrase_key(stripped)
    if key in _HALLUCINATION_KEYS or _IDENT_RE.match(key):
        return True
    words = key.split()
    if _CREDIT_RE.match(key) and len(words) <= 10:
        return True
    if any(w in _SOUND_WORDS for w in words) and all(w in _SOUND_WORDS or w in ('en', 'and') for w in words):
        return True
    return bool(_BRACKETED_RE.match(stripped)) and len(words) <= 4


def break_rule_runs(text):
    """Space out '...', '***', '---' so a dictated pause cannot render as a line."""
    def space_out(match):
        run = match.group(0)
        return ' '.join(run)
    return _RULE_RUN_RE.sub(space_out, text)


def format_ellipsis(text, style='space'):
    """Render a dictated pause so no formatter can turn it into a line.

    space  -> '. . .'  (a visible pause, impossible to read as a rule)
    single -> '\u2026'      (one ellipsis character, same protection, tidier prose)
    keep   -> unchanged
    """
    if style == 'keep':
        return text
    replacement = '\u2026' if style == 'single' else '. . .'
    return _ELLIPSIS_RE.sub(replacement, text)


# Never teach the next decode a pause, subtitle artefact or repetition loop.
_PAUSE_RUN_RE = re.compile(r'(?:\.\s*){3,}|\u2026+|(?:[*_~#=\-]\s*){3,}')
_REPEAT_RE = re.compile(r'\b(.{2,80}?)(?:\s+\1){3,}(?=\W|$)', re.IGNORECASE)


def prompt_text(text):
    """Context is a hint, not an output archive. Omit suspect material."""
    if is_hallucination(text) or _phrase_key(text) in _THANK_KEYS or _REPEAT_RE.search(text):
        return ''
    return re.sub(r'\s+', ' ', _PAUSE_RUN_RE.sub(' ', text)).strip()


def suspect_decode(text, duration):
    """Bounded recovery trigger, not proof that speech was lost."""
    if not text.strip() or is_hallucination(text):
        return True
    if _PAUSE_RUN_RE.search(text) or _REPEAT_RE.search(text):
        return True
    return duration >= 8 and len(re.findall(r'\w+', text)) < duration / 2


# Peak below this on a silent range means nothing near speech level arrived.
SILENT_PEAK_DBFS = -50.0


def is_standalone_thanks(text):
    """Conservative whole-chunk filter, including deliberately spoken thanks.

    Aggregate energy/peak figures cannot reliably distinguish quiet speech from
    noise. Do not invent an audio threshold without labelled recordings.
    """
    return _phrase_key(text) in _THANK_KEYS


def transcript_discard_reason(text, audio, drop_phrases=True):
    """One acceptance gate for ordinary output and each stop-recovery window."""
    if drop_phrases and text.strip() and (
            is_hallucination(text)
            or is_standalone_thanks(text)):
        return 'known_silence_artifact'
    # WP11: exactly two identical multiword phrases on short, near-idle audio.
    # Zero energy alone is not speech absence: quiet real words must survive.
    words = _phrase_key(text).split()
    half = len(words) // 2
    if (audio and 1 <= audio['seconds'] <= 3 and audio['voiced_s'] == 0
            and audio['rms_dbfs'] <= -60 and 6 <= len(words) <= 12
            and len(words) % 2 == 0 and words[:half] == words[half:]):
        return 'silent_repeated_phrase'
    if text.strip() and audio and silent_audio(audio) and (
            suspect_decode(text, audio['seconds'])
            or audio['peak_dbfs'] < SILENT_PEAK_DBFS):
        return 'silent_audio'
    return None


def sanitize_transcript(text, drop_phrases=True, space_runs=True, ellipsis_style='space', audio=None):
    """Clean one transcribed chunk before it is typed.

    Returns '' when the chunk should not be typed at all.
    """
    if drop_phrases and (is_hallucination(text) or is_standalone_thanks(text)):
        print('[filter] Dropped silence artefact')
        return ''
    cleaned = text
    if space_runs:
        cleaned = break_rule_runs(cleaned)
    cleaned = format_ellipsis(cleaned, ellipsis_style)
    if cleaned != text:
        print('[filter] Rewrote pause run')
    return cleaned


def is_cuda_oom(exc):
    message = str(exc).lower()
    return 'cuda' in message and 'out of memory' in message


def log_cuda_oom_snapshot():
    """One read-only, time/output-bounded diagnostic; never obscure the OOM."""
    fields = dict(pid=os.getpid())
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=1, check=False)
        fields.update(status='ok' if result.returncode == 0 else 'query_failed',
                      returncode=result.returncode,
                      compute_apps=result.stdout[:8192], stderr=result.stderr[:512],
                      truncated=len(result.stdout) > 8192)
    except Exception as exc:
        fields.update(status='unavailable', error=type(exc).__name__)
    diagnostic('cuda_oom_snapshot', **fields)

if platform.system() == 'Windows':
    import winsound
    def playsound(s, wait=True):
        # SND_ASYNC winsound cannot play asynchronously from memory
        winsound.PlaySound(s, winsound.SND_MEMORY)
    def loadwav(filename):
        with open(filename, "rb") as f:
            data = f.read()
        return data
else:
    import soundfile as sf
    import sounddevice

    def playsound(s, wait=True):
        """Play sound on a dedicated OutputStream so concurrent beeps don't cancel each other."""
        done = threading.Event()
        pos = [0]

        def callback(outdata, frames, time_info, status):
            end = pos[0] + frames
            chunk = s[pos[0]:end]
            if len(chunk) < frames:
                outdata[:len(chunk)] = chunk
                outdata[len(chunk):] = 0
                done.set()
                raise sounddevice.CallbackStop
            outdata[:] = chunk
            pos[0] = end

        channels = s.shape[1] if s.ndim > 1 else 1
        stream = sounddevice.OutputStream(
            samplerate=44100, channels=channels,
            callback=callback, blocksize=1024,
            finished_callback=done.set
        )
        stream.start()
        if wait:
            done.wait()
            stream.close()
        else:
            # Fire-and-forget: clean up after playback finishes
            threading.Thread(target=lambda: (done.wait(), stream.close()), daemon=True).start()

    def loadwav(filename):
        data, fs = sf.read(filename, dtype='float32')
        return data


def tone(frequency, ms, volume=0.25, channels=2, rate=44100):
    """A short sine tone with soft edges, shaped like the loaded WAV files."""
    n = int(rate * ms / 1000)
    t = np.arange(n) / rate
    wave = np.sin(2 * np.pi * frequency * t) * volume
    edge = max(1, min(n // 4, int(rate * 0.005)))
    ramp = np.linspace(0.0, 1.0, edge)
    wave[:edge] *= ramp
    wave[-edge:] *= ramp[::-1]
    wave = wave.astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1) if channels > 1 else wave


def rewrite_sounds(start):
    """Rewrite-mode cues built from the start sound plus synthetic tones.

    start twice              rewrite mode, no reply context
    start twice + high pip   rewrite mode with context
    short mid tone           rewritten text pasted
    two low tones            rewrite failed or unavailable: raw text pasted
    three equal short tones  microphone delivers only digital silence (any mode)
    """
    channels = start.shape[1] if getattr(start, 'ndim', 1) > 1 else 1
    def gap(ms):
        return tone(1, ms, volume=0.0, channels=channels)
    twice = np.concatenate([start, gap(60), start])
    failed = np.concatenate([tone(330, 120, channels=channels), gap(60),
                             tone(220, 200, channels=channels)])
    return {
        'rewrite_start': twice,
        'rewrite_start_context': np.concatenate([twice, gap(60), tone(1320, 90, channels=channels)]),
        'rewrite_done': tone(880, 80, channels=channels),
        'rewrite_failed': failed,
        'rewrite_unavailable': np.concatenate([failed, gap(80), start]),
        'mic_silent': np.concatenate([tone(440, 80, channels=channels), gap(80),
                                      tone(440, 80, channels=channels), gap(80),
                                      tone(440, 80, channels=channels)]),
    }


# ---------------------------------------------------------------------------
# Batch-mode classes (original behaviour, kept for --batch-mode fallback)
# ---------------------------------------------------------------------------

class SpeechTranscriber:
    def __init__(self, callback, model_size='base', device='cpu', compute_type="int8", language=None,
                 vad_filter=False):
        self.callback = callback
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.language = language
        # Same opt-in silence gate as streaming mode (see TranscriptionWorker).
        self.vad_filter = vad_filter

    def transcribe(self, event):
        print('Transcribing...')
        audio = event.kwargs.get('audio', None)
        if audio is not None:
            # Force language if specified, otherwise auto-detect
            if self.language:
                segments, info = self.model.transcribe(audio, beam_size=5, language=self.language,
                                                       vad_filter=self.vad_filter)
                print("Using forced language: '%s'" % self.language)
            else:
                segments, info = self.model.transcribe(audio, beam_size=5, vad_filter=self.vad_filter)
                print("Detected language '%s' with probability %f" % (info.language, info.language_probability))
            self.callback(segments=segments)
        else:
            self.callback(segments=[])

class Recorder:
    def __init__(self, callback):
        self.callback = callback
        self.recording = False

    def start(self, language=None):
        print('Recording ...')
        thread = threading.Thread(target=self._record_impl, args=())
        thread.start()

    def stop(self):
        print('Done recording.')
        self.recording = False

    def _record_impl(self):
        self.recording = True

        frames_per_buffer = 1024
        p = pyaudio.PyAudio()
        stream = p.open(format            = pyaudio.paInt16,
                        channels          = 1,
                        rate              = 16000,
                        frames_per_buffer = frames_per_buffer,
                        input             = True)
        frames = []

        while self.recording:
            data = stream.read(frames_per_buffer)
            frames.append(data)

        stream.stop_stream()
        stream.close()
        p.terminate()

        audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
        audio_data_fp32 = audio_data.astype(np.float32) / 32768.0

        self.callback(audio=audio_data_fp32)


# ---------------------------------------------------------------------------
# Streaming-mode classes (new VAD-based pipeline)
# ---------------------------------------------------------------------------

class StreamingRecorder:
    """Records audio and uses Silero VAD to split on speech pauses.

    Two internal threads:
      - Recording thread: reads audio frames from PyAudio into a shared buffer.
      - VAD thread: periodically checks the buffer for completed speech segments
        and pushes them onto the transcription queue.
    """

    SAMPLE_RATE = 16000
    FRAMES_PER_BUFFER = 1024

    SPEECH_FRAME = 512  # Silero VAD analyses audio in 512-sample (~32ms) frames

    def __init__(self, transcription_queue, silence_ms=1000,
                 auto_stop_silence_s=10, on_auto_stop=None,
                 min_chunk_s=2.5, max_chunk_s=10, eager_prob=0.35, ledger=None):
        self.transcription_queue = transcription_queue
        self.ledger = ledger
        self._buffer_offset = 0
        self.silence_ms = silence_ms
        self.auto_stop_silence_s = auto_stop_silence_s
        self.on_auto_stop = on_auto_stop
        self.recording = False
        self._stop_lock = threading.Lock()

        # Eager flush: don't wait for a full silence_ms pause during a long
        # turn. Once min_chunk_s of speech has piled up since the last cut,
        # split on the next micro-pause so transcription starts early instead
        # of after a 1s pause that may never come. max_chunk_s is the upper
        # bound — cut at the latest pause still within it. Setting
        # min_chunk_s to 0 disables eager flushing.
        self.min_chunk_samples = int(min_chunk_s * self.SAMPLE_RATE) if min_chunk_s else 0
        self.max_chunk_samples = int(max_chunk_s * self.SAMPLE_RATE) if max_chunk_s else 0

        # Shared buffer (protected by lock)
        self._buffer_lock = threading.Lock()
        self._raw_frames = []  # list of int16 byte strings

        # VAD options tuned for streaming dictation
        self.vad_options = VadOptions(
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=silence_ms,
            speech_pad_ms=200,
        )

        # Eager split is chosen statistically: within the allowed window we cut
        # at the quietest moment (lowest Silero speech probability). If that
        # quietest point is below eager_prob it's a real pause → cut early; once
        # the window hits the ceiling we cut at the quietest point regardless,
        # so a fluent unbroken talker still gets cut on the best boundary
        # available rather than mid-word or not at all.
        self.eager_prob = eager_prob

        # Track how many samples we already processed in the VAD thread
        self._vad_processed_samples = 0

    def start(self):
        """Start recording + VAD threads."""
        self.recording = True
        self._raw_frames = []
        self._vad_processed_samples = 0
        self._buffer_offset = 0
        from capture_metadata import InputObservation
        self._input_observation = InputObservation()

        self._rec_thread = threading.Thread(target=self._record_loop, daemon=True)
        self._vad_thread = threading.Thread(target=self._vad_loop, daemon=True)
        self._rec_thread.start()
        self._vad_thread.start()

    def stop(self):
        """Stop recording and flush remaining audio."""
        with self._stop_lock:
            if not self.recording:
                return
            print('Done recording.')
            self.recording = False
            # The VAD writer must finish before the final snapshot/sentinel.
            # A timed-out join could previously enqueue audio AFTER the sentinel.
            self._rec_thread.join()
            self._vad_thread.join()

            remaining = self._get_all_audio_fp32()
            if remaining is not None and len(remaining) > self._vad_processed_samples:
                leftover = remaining[self._vad_processed_samples:]
                print('[flush] Sending remaining %.1fs audio' % (len(leftover) / self.SAMPLE_RATE))
                self._enqueue(leftover, True, self._vad_processed_samples)

            self.transcription_queue.put(None)

    def _record_loop(self):
        """PyAudio recording loop — runs in its own thread."""
        p = pyaudio.PyAudio()
        try:
            stream = p.open(
                format=pyaudio.paInt16, channels=1, rate=self.SAMPLE_RATE,
                frames_per_buffer=self.FRAMES_PER_BUFFER, input=True)
        except Exception as exc:
            p.terminate()
            self.benchmark_incomplete = True
            if self.ledger:
                self.ledger.incident('capture_open_error', error=str(exc))
            threading.Thread(target=self.on_auto_stop, daemon=True).start()
            return

        # Inspect the opened PortAudio default, then resolve the live PipeWire
        # stream asynchronously: pw-dump must never stall audio reads.
        from capture_metadata import log_capture_device, log_pipewire_capture
        capture_id = self._input_observation.capture_id
        log_capture_device(p, self.SAMPLE_RATE, capture_id)
        threading.Thread(target=log_pipewire_capture, args=(capture_id,), daemon=True).start()

        if self.ledger:
            latency = time.time() - self.ledger.started
            diagnostic('capture_ready', start_latency_seconds=latency)
            if latency > 0.5:
                self.ledger.incident('capture_start_delay', seconds=latency)
        try:
            while self.recording:
                # Surface overflow instead of silently accepting missing input,
                # but keep recording: stopping on an overflow would lose far
                # more speech than the overflow itself.
                try:
                    data = stream.read(self.FRAMES_PER_BUFFER, exception_on_overflow=True)
                except OSError as exc:
                    if getattr(exc, 'errno', None) != INPUT_OVERFLOWED_ERRNO:
                        self.benchmark_incomplete = True
                        if self.ledger:
                            self.ledger.incident('capture_error', error=type(exc).__name__)
                        threading.Thread(target=self.on_auto_stop, daemon=True).start()
                        break
                    # Log only: a notification per overflow would flood the desktop.
                    self.benchmark_incomplete = True
                    diagnostic('capture_overflow', error=type(exc).__name__)
                    continue
                except Exception as exc:
                    self.benchmark_incomplete = True
                    if self.ledger:
                        self.ledger.incident('capture_error', error=str(exc))
                    threading.Thread(target=self.on_auto_stop, daemon=True).start()
                    break
                if self.ledger:
                    data = self.ledger.capture(data)
                with self._buffer_lock:
                    if data:
                        self._raw_frames.append(data)
                if self.ledger and self.ledger.samples >= MAX_SECONDS * RATE:
                    self.benchmark_sample_limit = True
                    self.ledger.incident('duration_limit', seconds=MAX_SECONDS)
                    threading.Thread(target=self.on_auto_stop, daemon=True).start()
                    break
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
        return

    def _enqueue(self, audio, boundary, start):
        if getattr(self, 'benchmark_capture', None) is not None:
            import benchmark
            benchmark.event(self, 'enqueue', self._buffer_offset + start, len(audio), boundary)
        if getattr(self, 'ledger', None):
            self.transcription_queue.put((audio.copy(), boundary, self._buffer_offset + start))
        else:
            self.transcription_queue.put((audio, boundary))

    def _vad_loop(self):
        """Periodically check accumulated audio for completed speech segments."""
        # We need enough audio context for VAD to detect silence after speech.
        # Check every 300ms.
        while self.recording:
            time.sleep(0.3)
            if self._check_and_send_chunks():
                # auto-stop was triggered
                break

    def _get_all_audio_fp32(self):
        """Convert all buffered frames to float32 numpy array."""
        with self._buffer_lock:
            if not self._raw_frames:
                return None
            raw = b''.join(self._raw_frames)

        audio_int16 = np.frombuffer(raw, dtype=np.int16)
        return audio_int16.astype(np.float32) / 32768.0

    def _check_and_send_chunks(self, spawn_stop=True):
        """Run VAD on accumulated audio and send completed speech chunks.

        Returns True if auto-stop was triggered, False otherwise.
        """
        audio = self._get_all_audio_fp32()
        if audio is None or len(audio) < self.SAMPLE_RATE * 0.5:
            return False  # need at least 500ms of audio

        audio_end = len(audio)
        audio_duration_s = audio_end / self.SAMPLE_RATE

        timestamps = get_speech_timestamps(audio, self.vad_options, sampling_rate=self.SAMPLE_RATE)

        # Determine trailing silence duration from the audio buffer
        if timestamps:
            last_speech_end_s = timestamps[-1]['end'] / self.SAMPLE_RATE
            trailing_silence_s = audio_duration_s - last_speech_end_s
        else:
            # No speech detected at all — entire buffer is silence
            trailing_silence_s = audio_duration_s

        # Content-free observation before the unchanged auto-stop decision.
        stop = (self.auto_stop_silence_s and self.on_auto_stop
                and trailing_silence_s > self.auto_stop_silence_s)
        try:
            from capture_metadata import InputObservation
            if not hasattr(self, '_input_observation'):
                self._input_observation = InputObservation()
            self._input_observation.observe(
                audio, getattr(self, '_buffer_offset', 0), self._vad_processed_samples,
                timestamps, trailing_silence_s, self.vad_options.threshold,
                self.auto_stop_silence_s, stop)
        except Exception:
            pass  # diagnostics must not change delivery or the stop decision

        if getattr(self, 'benchmark_capture', None) is not None:
            import benchmark
            benchmark.event(self, 'vad', self._buffer_offset, audio_end, timestamps,
                            trailing_silence_s, stop)

        # Auto-stop if trailing silence exceeds threshold
        if stop:
            print('[VAD] %.0fs trailing silence — auto-stopping' % trailing_silence_s)
            # Fire callback in separate thread to avoid deadlock
            # (App._auto_stop() joins the VAD thread, which is us)
            if spawn_stop:
                threading.Thread(target=self.on_auto_stop, daemon=True).start()
            return True

        if not timestamps:
            return False

        # A speech segment is "complete" if there is enough silence after it.
        # We consider a segment complete if its end + silence_duration is before
        # the end of the current audio buffer (meaning silence has been observed).
        silence_samples = int(self.silence_ms * self.SAMPLE_RATE / 1000)

        for ts in timestamps:
            seg_end = ts['end']

            # Skip segments we've already sent
            if seg_end <= self._vad_processed_samples:
                continue

            # Only send if there's confirmed silence after this segment
            if seg_end + silence_samples <= audio_end:
                # This segment has enough trailing silence — it's complete.
                # Start no earlier than what we already flushed (an eager
                # flush may have split inside this segment).
                # VAD decides WHEN to send, never which captured samples to
                # discard. Quiet speech before seg_start must reach Whisper too.
                chunk_start = self._vad_processed_samples
                chunk = audio[chunk_start:seg_end]
                if len(chunk):
                    duration = len(chunk) / self.SAMPLE_RATE
                    print('[VAD] Speech chunk: %.1fs (samples %d-%d)' % (duration, chunk_start, seg_end))
                    # Boundary: a full >=silence_ms pause followed this segment,
                    # a natural sentence end — flush the paste buffer here.
                    self._enqueue(chunk, True, chunk_start)

                # Update processed marker to after this segment
                self._vad_processed_samples = max(self._vad_processed_samples, seg_end)

        # Eager flush: a long turn with only short (<silence_ms) pauses never
        # trips the trailing-silence test above, so the buffer would grow
        # until the speaker finally pauses for real. Once min_chunk_samples of
        # audio sits unsent, split it on a micro-pause and send that head so
        # transcription starts now instead of waiting.
        if self.min_chunk_samples:
            unsent_len = audio_end - self._vad_processed_samples
            if unsent_len > self.min_chunk_samples:
                split = self._find_split_point(audio, self._vad_processed_samples, audio_end)
                if split is not None and split > self._vad_processed_samples:
                    chunk = audio[self._vad_processed_samples:split]
                    if len(chunk) > self.SAMPLE_RATE * 0.1:
                        duration = len(chunk) / self.SAMPLE_RATE
                        print('[VAD] Eager chunk: %.1fs (samples %d-%d)'
                              % (duration, self._vad_processed_samples, split))
                        # Not a boundary: only a micro-pause inside fluent speech.
                        # The paste buffer keeps accumulating these until it
                        # reaches paste_min_s, then transcribes them merged.
                        self._enqueue(chunk, False, self._vad_processed_samples)
                    self._vad_processed_samples = split

        self._trim_buffer()
        return False

    def _trim_buffer(self):
        """Drop fully-processed frames so VAD cost and memory stay flat over a
        long turn instead of growing with session length (the VAD re-scans the
        whole buffer every tick). Buffer and processed-marker shift together by
        the same whole-frame amount, so every index stays relative to the
        current buffer and the rest of the pipeline is unaffected.
        """
        drop_frames = self._vad_processed_samples // self.FRAMES_PER_BUFFER
        if drop_frames <= 0:
            return
        with self._buffer_lock:
            # Keep at least the last frame; never outrun the recording thread.
            drop_frames = min(drop_frames, len(self._raw_frames) - 1)
            if drop_frames <= 0:
                return
            del self._raw_frames[:drop_frames]
        self._vad_processed_samples -= drop_frames * self.FRAMES_PER_BUFFER
        self._buffer_offset = getattr(self, '_buffer_offset', 0) + drop_frames * self.FRAMES_PER_BUFFER

    def _speech_probs(self, audio):
        """Per-frame Silero speech probability for audio (one value per
        SPEECH_FRAME samples, ~32ms). Low = silence, high = speech. One forward
        pass — cheaper than running get_speech_timestamps repeatedly."""
        model = get_vad_model()
        frame = self.SPEECH_FRAME
        pad = (frame - len(audio) % frame) % frame
        padded = np.pad(audio, (0, pad)) if pad else audio
        return np.asarray(model(padded.reshape(1, -1)).squeeze(0)).reshape(-1)

    def _find_split_point(self, audio, start, hard_end):
        """Locate a split point inside audio[start:hard_end] statistically.

        Within the allowed range [min_chunk_samples, ceiling] pick the quietest
        moment (lowest smoothed speech probability) and cut there when either it
        is a genuine pause (prob <= eager_prob) or the window has reached the
        ceiling (then cut at the quietest point regardless — best boundary
        available beats waiting). Returns an absolute sample index, or None to
        keep waiting (still below the ceiling and no quiet-enough point yet).
        """
        window = audio[start:hard_end]
        win_len = len(window)
        if win_len < self.SAMPLE_RATE * 0.5:
            return None

        upper = self.max_chunk_samples or win_len
        frame = self.SPEECH_FRAME

        probs = self._speech_probs(window)
        if len(probs) >= 3:  # smooth ~96ms so a single noisy frame isn't a false dip
            probs = np.convolve(probs, np.ones(3) / 3, mode='same')

        lo = int(self.min_chunk_samples // frame)
        hi = int(min(win_len, upper) // frame)
        if hi <= lo:
            return None

        rel = int(np.argmin(probs[lo:hi]))
        k = lo + rel
        quietest = float(probs[k])
        at_ceiling = win_len >= upper

        if quietest <= self.eager_prob or at_ceiling:
            split = k * frame
            if split <= 0:
                return None
            print('[VAD] split @ %.1fs (quietest p=%.2f%s, window %.1fs)'
                  % ((start + split) / self.SAMPLE_RATE, quietest,
                     ', ceiling' if at_ceiling and quietest > self.eager_prob else '',
                     win_len / self.SAMPLE_RATE))
            return start + split
        return None


class TranscriptionWorker:
    """Loads Whisper model once and transcribes audio chunks from a queue."""

    def __init__(self, model_size='base', device='cpu', compute_type='int8', language=None,
                 context_chars=500, vad_filter=False, filter_hallucinations=True,
                 space_rule_runs=True, ellipsis_style='space', model_options=None):
        print('Loading Whisper model: %s (device=%s, compute=%s)' % (model_size, device, compute_type))
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type,
                                  **(model_options or {}))
        self.language = language
        # Rolling tail of text transcribed earlier in this session, fed to the
        # next chunk as initial_prompt so eager-flush chunks keep cross-seam
        # context (Whisper's prompt window is 224 tokens; the char cap stays
        # well under that). 0 disables.
        self.context_chars = context_chars
        self._context = ''
        # Off by default, deliberately. Gating the decoder with VAD does remove
        # the subtitle artefacts at the source, but it also strips silence from
        # the audio and so shifts segment boundaries: measured on 5 minutes of
        # noisy far-field speech, 3 of 10 blocks decoded differently (neither
        # version better). The chunking in this app is heavily tuned for
        # continuous dictation, so recognition quality wins over elegance --
        # the artefacts are removed after the fact by sanitize_transcript,
        # which cannot alter a single recognised word. Enable with
        # --transcribe-vad only if the phrase filter proves insufficient.
        self.vad_filter = vad_filter
        self.filter_hallucinations = filter_hallucinations
        self.space_rule_runs = space_rule_runs
        self.ellipsis_style = ellipsis_style

    def reset_context(self):
        """Forget the rolling context (new session, language switch or suspect decode)."""
        self._context = ''
        self._chat_window = None

    def seed_chat_context(self, lookup, budget):
        from chat_context import PromptWindow
        tokenizer = getattr(self.model, 'hf_tokenizer', None)
        if not self.context_chars or tokenizer is None:
            return False
        self._chat_source = lookup.source
        self._chat_window = PromptWindow(lookup.keywords, tokenizer, budget)
        return True

    def transcribe_chunk(self, audio_fp32, recovery=False, *, on_decode=None):
        """Transcribe a single audio chunk. Returns text string."""
        prompt = (prompt_text(self._context) or None) if self.context_chars and not recovery else None
        self.last_chat_prompt = None
        window = getattr(self, '_chat_window', None) if self.context_chars and not recovery else None
        if window is not None:
            from chat_context import VERSION
            source = self._chat_source
            t_prompt = time.monotonic()
            try:
                prompt, keywords, tokens = window.build()
                self.last_chat_prompt = dict(source=source, version=VERSION, keywords=keywords,
                                             tokens=tokens, ms=round((time.monotonic() - t_prompt) * 1000, 3))
            except Exception:
                self._chat_window = window = None
                diagnostic('chat_context_prompt', source=source, version=VERSION, reason='tokenizer_error')
        def decode(initial_prompt, attempt='normal'):
            if on_decode is not None:
                chat = self.last_chat_prompt if attempt == 'normal' else None
                tokens = chat['tokens'] if chat else 0
                if initial_prompt and not chat:
                    try:
                        tokens = len(self.model.hf_tokenizer.encode(
                            ' ' + initial_prompt.strip(), add_special_tokens=False).ids)
                    except Exception:
                        tokens = None  # tokenizer missing or failed; do not change the prompt
                on_decode(attempt, initial_prompt, chat['keywords'] if chat else 0, tokens,
                          self.language, self.vad_filter)
            options = dict(beam_size=5, initial_prompt=initial_prompt,
                           vad_filter=self.vad_filter)
            if self.language:
                options['language'] = self.language
            try:
                segments, info = self.model.transcribe(audio_fp32, **options)
                return ''.join(segment.text for segment in segments).lstrip()
            except Exception as exc:
                if is_cuda_oom(exc):
                    log_cuda_oom_snapshot()
                raise

        duration = len(audio_fp32) / 16000
        if self.last_chat_prompt is not None:
            diagnostic('chat_context_prompt', **self.last_chat_prompt)
        text = decode(prompt)
        stats = audio_stats(audio_fp32)
        suspect = suspect_decode(text, duration) or is_standalone_thanks(text)
        if suspect and not recovery:
            # Reset BEFORE retry: even a failed retry must break the cascade.
            self.reset_context()
            print('[recovery] Suspect decode (%.1fs audio); retry once without prompt' % duration)
            try:
                retry = decode(None, 'suspect_retry')
                # Never replace useful first-pass words with a known artefact
                # or an even shorter suspect result.
                if (re.search(r'\w', retry) and not is_hallucination(retry)
                        and (not suspect_decode(retry, duration)
                             or is_hallucination(text)
                             or len(re.findall(r'\w+', retry)) >= len(re.findall(r'\w+', text)))):
                    text = retry
                elif not re.search(r'\w', text):
                    text = retry
            except Exception as exc:
                print('[recovery] Retry failed; retaining first decode: %s' % type(exc).__name__)
            if suspect_decode(text, duration):
                print('[recovery] Unresolved suspect decode; stop ledger will check')

        self.last_raw = text
        # Recovery keeps captions here so the ledger's per-window acceptance
        # gate can log the refusal before clean_correction/joining loses it.
        text = sanitize_transcript(text,
                                   drop_phrases=self.filter_hallucinations and not recovery,
                                   space_runs=self.space_rule_runs,
                                   ellipsis_style=self.ellipsis_style,
                                   audio=stats)
        # Fixed replacement list (recognition.replacements_file): after the
        # artefact filter, before delivery, the rolling context, the stop
        # check's corrections and rewrite mode, which all start from this text.
        # The raw decode (last_raw) stays as Whisper heard it.
        self.last_before_replacements = text
        replacements = getattr(self, 'replacements', None) or REPLACEMENTS
        if replacements:
            text = replacements.apply(text)
        self.last_after_replacements = text

        # A dropped artefact must not enter the rolling prompt either: feeding
        # 'TV Gelderland 2021' back as context makes the next chunk repeat it.
        context = prompt_text(text)
        if self.context_chars and context and not suspect_decode(text, duration):
            self._context = (prompt_text(self._context) + ' ' + context).strip()[-self.context_chars:]
            # reset_context() can invalidate the window during retry or language toggle.
            if window is not None and self._chat_window is window:
                try:
                    window.append(context)
                except Exception:
                    self._chat_window = None

        return text


class OomRecovery:
    """Stop-check decoding with one real second chance after a CUDA OOM.

    A short OOM clears within the ledger's 200 ms; a lasting one (another
    process holding the GPU) does not. Per stop check, the first OOM starts a
    budget: one GPU retry after GPU_WAIT_S, then the same model on the CPU,
    loaded only now and released when the stop check ends. No extra VRAM, no
    second resident model. BUDGET_S is a hard ceiling on the extra wait: a
    CPU window runs on its own thread and is abandoned at the deadline (the
    range then counts as not found back; the thread finishes in the background
    and releases the model). Measured offline (large-v3 int8, 6 threads): load
    1.5-5.4 s, 3.3-4.1 s per 10 s window, about 1.7-2.3 GB RAM while loaded.
    """
    GPU_WAIT_S = 2.0
    BUDGET_S = 60.0
    CPU_THREADS = 6

    class BudgetExceeded(RuntimeError):
        pass

    def __init__(self, gpu_decode, load_cpu_worker, clock=time.monotonic, sleep=time.sleep, on_cpu_decode=None):
        self.on_cpu_decode = on_cpu_decode
        self.gpu_decode = gpu_decode
        self.load_cpu_worker = load_cpu_worker
        self.clock, self.sleep = clock, sleep
        self.deadline = None
        self.gpu_retried = False
        self.gpu_gave_up = False
        self.cpu_worker = None
        self.thread = None
        self.closed = False
        self.lock = threading.Lock()
        self.slowest_window_s = 0.0
        self.counts = dict(gpu_retry_ok=0, gpu_retry_oom=0, cpu_ok=0, cpu_failed=0,
                           cpu_abandoned=0, budget_refused=0)

    def _remaining(self):
        return self.deadline - self.clock()

    def decode(self, audio, *, on_attempt=None):
        if not self.gpu_gave_up:
            try:
                if on_attempt is not None:
                    on_attempt('stop_gpu')
                return self.gpu_decode(audio)
            except Exception as exc:
                if not is_cuda_oom(exc):
                    raise
            if self.deadline is None:
                self.deadline = self.clock() + self.BUDGET_S
            if not self.gpu_retried:
                self.gpu_retried = True
                wait = max(0.0, min(self.GPU_WAIT_S, self._remaining()))
                self.sleep(wait)
                try:
                    if on_attempt is not None:
                        on_attempt('stop_gpu_retry')
                    text = self.gpu_decode(audio)
                    self.counts['gpu_retry_ok'] += 1
                    diagnostic('oom_recovery', route='gpu_retry', ok=True, wait_s=wait)
                    return text
                except Exception as exc:
                    if not is_cuda_oom(exc):
                        raise
                    self.counts['gpu_retry_oom'] += 1
                    diagnostic('oom_recovery', route='gpu_retry', ok=False, wait_s=wait)
            self.gpu_gave_up = True  # The rest of this stop check goes to the CPU.
        return self._cpu(audio, on_attempt=on_attempt)

    def _cpu(self, audio, *, on_attempt=None):
        remaining = self._remaining()
        seconds = round(len(audio) / 16000, 2)
        busy = self.thread is not None and self.thread.is_alive()
        if busy or remaining <= 0 or remaining < self.slowest_window_s:
            self.counts['budget_refused'] += 1
            diagnostic('oom_recovery', route='cpu', ok=False, reason='budget',
                       window_s=seconds, remaining_s=round(max(0.0, remaining), 2))
            raise self.BudgetExceeded('oom_recovery_budget_exhausted')
        box = {}

        def run():
            try:
                t0 = self.clock()
                if self.cpu_worker is None:
                    self.cpu_worker = self.load_cpu_worker()
                    box['load_s'] = round(self.clock() - t0, 2)
                t1 = self.clock()
                if on_attempt is not None:
                    # Transfer the observation to the caller, even on failure.
                    # An abandoned worker must not write to submitted metadata.
                    box['cpu_attempt'] = (self.cpu_worker.language, self.cpu_worker.vad_filter)
                box['text'] = self.cpu_worker.transcribe_chunk(audio, recovery=True)
                box['decode_s'] = self.clock() - t1
            except Exception as exc:
                box['error'] = exc
            finally:
                with self.lock:
                    if self.closed:
                        self._release()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self.thread.join(remaining)
        cpu_attempt = box.get('cpu_attempt')
        if cpu_attempt is not None:
            on_attempt('stop_cpu', *cpu_attempt)
        if self.thread.is_alive():
            self.counts['cpu_abandoned'] += 1
            diagnostic('oom_recovery', route='cpu', ok=False, reason='deadline', window_s=seconds)
            raise self.BudgetExceeded('oom_recovery_deadline')
        if 'error' in box:
            self.counts['cpu_failed'] += 1
            diagnostic('oom_recovery', route='cpu', ok=False, reason='error',
                       error=type(box['error']).__name__, window_s=seconds)
            raise box['error']
        self.slowest_window_s = max(self.slowest_window_s, box['decode_s'])
        self.counts['cpu_ok'] += 1
        diagnostic('oom_recovery', route='cpu', ok=True, window_s=seconds,
                   load_s=box.get('load_s'), decode_s=round(box['decode_s'], 2))
        if self.on_cpu_decode is not None:
            self.on_cpu_decode(self.cpu_worker, audio, box['text'])
        return box['text']

    def _release(self):
        if self.cpu_worker is None:
            return
        self.cpu_worker = None
        import gc
        gc.collect()
        try:
            # glibc keeps freed model memory in its arenas until trimmed.
            import ctypes
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass
        diagnostic('oom_recovery_released')

    def close(self):
        """End of the stop check: release the CPU model, now or when its thread ends."""
        with self.lock:
            self.closed = True
            running = self.thread is not None and self.thread.is_alive()
            if not running:
                self._release()
        if self.deadline is not None:
            diagnostic('oom_recovery_summary', budget_s=self.BUDGET_S,
                       used_s=round(self.BUDGET_S - max(0.0, self._remaining()), 2),
                       cpu_still_running=running, **self.counts)


# ---------------------------------------------------------------------------
# Keyboard output (shared between batch and streaming mode)
# ---------------------------------------------------------------------------

class KeyboardReplayer():
    def __init__(self, callback=None):
        self.callback = callback
        self.kb = keyboard.Controller()
        # Window-ID waar de dictatie begon — paste landt hier ook als focus tussendoor verschuift.
        self.target_wid = None
        # Called right before our own key events (X11: the key listener hears
        # XTest, so the input trace must not count our Ctrl+V as typing).
        self.inject_hook = None

    def window_id(self):
        """Active window id, or None."""
        try:
            return subprocess.check_output(
                ['xdotool', 'getactivewindow'], timeout=2
            ).decode().strip()
        except Exception:
            return None

    def capture_target_window(self):
        """Save active window at recording-start so paste lands here, even if focus drifts."""
        self.target_wid = self.window_id()

    def _restore_target_window(self):
        """Activate the recording-start window before paste (no-op if not captured).

        Retries once if focus didn't actually land on the target (workspace switches,
        focus-stealing prevention, or slow WM compositors can make --sync return before
        focus is truly assigned). Without this, paste sometimes lands on the wrong window
        even though the clipboard is filled correctly.
        """
        if not self.target_wid:
            return False
        for attempt in range(2):
            try:
                subprocess.run(
                    ['xdotool', 'windowactivate', '--sync', self.target_wid],
                    timeout=2, check=False, stderr=subprocess.DEVNULL,
                )
                time.sleep(0.15)
                active = subprocess.check_output(
                    ['xdotool', 'getactivewindow'], timeout=2
                ).decode().strip()
                if active == self.target_wid:
                    return True
            except Exception:
                pass
        print('[warn] target window %s did not regain focus — paste may land elsewhere'
              % self.target_wid)
        return False

    def _get_active_window_class(self):
        """Detect active window class via xprop (returns lowercase)."""
        try:
            wid = subprocess.check_output(
                ['xdotool', 'getactivewindow'], timeout=2
            ).decode().strip()
            xprop = subprocess.check_output(
                ['xprop', '-id', wid, 'WM_CLASS'], timeout=2
            ).decode().strip().lower()
            # xprop output: wm_class(string) = "kitty", "kitty"
            if '"kitty"' in xprop:
                return 'kitty'
            # Extract second value (class name)
            parts = xprop.split('"')
            return parts[3] if len(parts) >= 4 else parts[1] if len(parts) >= 2 else ''
        except:
            return ''

    # Terminals paste with Ctrl+Shift+V; GUI apps with Ctrl+V.
    TERMINAL_CLASSES = {'kitty', 'gnome-terminal', 'konsole', 'xterm',
                        'alacritty', 'terminator', 'st', 'wezterm', 'tilix',
                        'urxvt', 'rxvt',
                        # Wayland app ids as GNOME reports them (lowercased)
                        'org.gnome.terminal', 'org.gnome.ptyxis', 'org.gnome.console', 'kgx',
                        'com.mitchellh.ghostty', 'org.wezfurlong.wezterm', 'foot'}

    # The one target the xclip fallback offers. Wayland overrides it: mutter's
    # bridge hands a bare text/plain to Wayland apps as nothing pasteable.
    XCLIP_TARGET = 'text/plain'

    def _set_clipboard(self, text: str, html: str | None = None) -> dict:
        """Place text on the system clipboard AND into CopyQ history.

        Clipboard-first injection: doing this for every app guarantees the
        dictation lands in clipboard history (so it is recoverable even if the
        paste keystroke fails) and lets us paste atomically instead of typing
        character-by-character. CopyQ is preferred because it records history;
        xclip is the fallback when CopyQ is unavailable. Returns command receipts;
        success is not an application acknowledgement.

        Note: 'copyq copy' sets the clipboard but the monitor skips its own
        writes, so it never reaches history; 'copyq add' records history but
        leaves the clipboard untouched. Both are needed — add for recovery,
        copy for the paste.
        """
        import uuid
        result = dict(ok=False, path='none', copyq_add=None, copyq_copy=None,
                      xclip=None, html_offered=False)
        token = uuid.uuid4().hex
        try:
            command = subprocess.run(['copyq', 'add', '--', text], timeout=3,
                                     check=False, stderr=subprocess.DEVNULL)
            result['copyq_add'] = command.returncode
            if command.returncode:
                raise RuntimeError('history_failed')
            payload = ['text/plain', text, 'application/x-dictation-owner', token]
            if html:
                payload += ['text/html', html]
            command = subprocess.run(['copyq', 'copy'] + payload, timeout=3,
                                     check=False, stderr=subprocess.DEVNULL)
            result['copyq_copy'] = command.returncode
            if command.returncode:
                raise RuntimeError('copy_failed')
            time.sleep(0.05)
            result.update(ok=True, path='copyq', html_offered=bool(html), owner_token=token)
            return result
        except Exception as exc:
            # Exception messages may contain subprocess arguments (private text).
            result['copyq_error'] = type(exc).__name__
            diagnostic('copyq_failure', **result)
        try:
            command = subprocess.run(['xclip', '-selection', 'clipboard', '-t', self.XCLIP_TARGET],
                                     input=text.encode('utf-8'), timeout=3, check=False,
                                     stderr=subprocess.DEVNULL)
            result['xclip'] = command.returncode
            result.update(ok=command.returncode == 0, path='xclip')
        except Exception as exc:
            result['xclip_error'] = type(exc).__name__
        diagnostic('clipboard_fallback', **result)
        return result

    def _clipboard_owned(self, text: str, html: str | None, path: str, token: str | None) -> bool:
        """Compare our actual MIME payload immediately before the shortcut.

        This is not atomic with paste; never restore or overwrite a new owner.
        Unknown/read-error means refusal, not permission.
        """
        try:
            if path == 'copyq':
                if not token:
                    return False
                def read(mime):
                    return subprocess.check_output(['copyq', 'clipboard', mime],
                                                   timeout=2, stderr=subprocess.DEVNULL)
                return (read('application/x-dictation-owner') == token.encode('utf-8')
                        and read('text/plain') == text.encode('utf-8')
                        and (read('text/html') == html.encode('utf-8') if html else
                             b'text/html' not in read('?').splitlines()))
            if path == 'xclip':
                return subprocess.check_output(
                    ['xclip', '-selection', 'clipboard', '-o', '-t', self.XCLIP_TARGET],
                    timeout=2, stderr=subprocess.DEVNULL) == text.encode('utf-8')
        except Exception:
            pass
        return False

    def _delivery_alert(self) -> None:
        """Two low tones: clipboard degradation or refused paste."""
        try:
            playsound(rewrite_sounds(loadwav(SOUND_START))['rewrite_failed'], wait=False)
        except Exception as exc:
            # Sound failure must not bypass the refusal or hide its receipt.
            diagnostic('paste_alert_failed', error=type(exc).__name__)

    def _send_paste(self, terminal):
        """Send the paste shortcut: Ctrl+Shift+V in terminals, Ctrl+V elsewhere."""
        hook = getattr(self, 'inject_hook', None)
        if hook:
            hook()
        self.kb.press(keyboard.Key.ctrl)
        if terminal:
            self.kb.press(keyboard.Key.shift)
        self.kb.press('v')
        self.kb.release('v')
        if terminal:
            self.kb.release(keyboard.Key.shift)
        self.kb.release(keyboard.Key.ctrl)

    def send_ctrl_home(self):
        """One Ctrl+Home via XTest, for selection_release only. No other key."""
        selection_release.send_ctrl_home(self.kb, keyboard.Key)

    def add_to_history(self, text):
        """Put text in CopyQ history only (no clipboard change, no paste)."""
        try:
            return subprocess.run(['copyq', 'add', '--', text], timeout=3, check=False,
                                  stderr=subprocess.DEVNULL).returncode
        except Exception as exc:
            return type(exc).__name__

    def type_text(self, text: str, echo: bool = True, rewrite_mode: bool = False,
                  html: str | None = None, terminal_mode: bool = False,
                  hold: str | None = None) -> dict | None:
        """Paste only; never synthesize character or Return key events.

        Plain MIME is always single-line, including recovery/status text.
        HTML requires explicit rich rewrite permission. WM_CLASS only selects
        the shortcut; terminal_mode forces Ctrl+Shift+V and forbids HTML.
        echo=False keeps rewritten content out of stdout/the journal.
        hold: a reason not to paste (the caret may have moved). The text then
        only goes to CopyQ and the clipboard: no window activation, no
        shortcut, two low tones.
        """
        if not text:
            return
        if echo:
            print(text)
        if hold:
            focus_ok, refocused = None, None
        else:
            target = getattr(self, 'target_wid', None)
            before = self.window_id() if target else None
            focus_ok = self._restore_target_window()
            # The target had lost focus and was activated again (focus moved).
            refocused = bool(target) and before != target
        wm_class = self._get_active_window_class()
        # For the LLM log only (password-manager skip); never journaled.
        self.last_window_class = wm_class
        terminal = terminal_mode or wm_class in self.TERMINAL_CLASSES
        # Central safety boundary: every paste, including correction/check lines.
        # Include all separators recognized by str.splitlines, not just CR/LF.
        separators = '\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029'
        flattened = sum(char in separators for char in text)
        text = re.sub(r'[ \t]*[\r\n\v\f\x1c-\x1e\x85\u2028\u2029][ \t\r\n\v\f\x1c-\x1e\x85\u2028\u2029]*',
                      ' ', text)
        if not rewrite_mode or terminal_mode:
            html = None
        mode = 'terminal' if terminal_mode else 'rich' if rewrite_mode else 'plain'
        diagnostic('paste_line_safety', flattened_line_breaks=flattened, terminal=terminal)
        result = self._set_clipboard(text, html) if html else self._set_clipboard(text)
        token = result.pop('owner_token', None)
        result.update(mode=mode, shortcut='Ctrl+Shift+V' if terminal else 'Ctrl+V',
                      ownership='not_checked')
        if html and not result.get('html_offered'):
            self._delivery_alert()
        result['paste'] = 'not_sent'
        result['focus_ok'] = focus_ok
        # Metadata only: the window class, never a title or text.
        result['app'] = wm_class or None
        result['refocused'] = refocused
        if hold:
            # Text is safe in CopyQ and on the clipboard; Mark pastes it himself.
            result.update(paste='held_' + hold, held=True)
            self._delivery_alert()
            diagnostic('paste_delivery', **result)
            return result
        if not focus_ok:
            result['ok'] = False
        if result['ok']:
            owned = self._clipboard_owned(text, html if result.get('html_offered') else None,
                                          result['path'], token)
            result['ownership'] = 'matched' if owned else 'mismatch_or_unreadable'
            if not owned:
                result.update(ok=False, paste='refused_clipboard_changed')
                self._delivery_alert()
        if result['ok']:
            try:
                self._send_paste(terminal)
                result['paste'] = 'shortcut_sent_not_acknowledged'
            except Exception as exc:
                result.update(ok=False, paste='failed', paste_error=type(exc).__name__)
        # No unverified character fallback: retained text goes to stop recovery.
        diagnostic('paste_delivery', **result)
        return result

    def replay(self, event):
        """Batch-mode interface (used by transitions state machine)."""
        print('Typing transcribed words...')
        segments = event.kwargs.get('segments', [])
        text = ''
        for segment in segments:
            segment_text = segment.text
            if text == '' and segment_text.startswith(' '):
                segment_text = segment_text[1:]
            text += segment_text

        text = sanitize_transcript(text)
        if REPLACEMENTS:
            text = REPLACEMENTS.apply(text)

        if text:
            self.type_text(text)

        print('')
        if self.callback:
            self.callback()


class KeyListener():
    def __init__(self, callback, key):
        self.callback = callback
        self.key = key
    def run(self):
        if WAYLAND:
            raise ValueError('Wayland supports only Right-Ctrl double-tap, not key combos')
        with keyboard.GlobalHotKeys({self.key : self.callback}) as h:
            h.join()


class MultiTapKeyListener():
    """Detect double-tap and single-tap on a modifier key, with momentary
    Left-Shift language selection.

    Ctrl_R:
    - Single tap   → deactivate_callback (stop recording, instant)
    - Double tap   → activate_callback(language) (start recording, instant)

    Left-Shift (momentary, no state kept):
    - Held while the double-tap fires → activate in `shift_language` (English)
    - Not held                        → activate in `default_language`
    The language is chosen at start time only; nothing is remembered between
    sessions. Right-Shift is deliberately ignored (name 'shift_r').

    Left-Alt (momentary, no state kept): held while the double-tap fires →
    rewrite mode for that session; Left-Shift then selects the language the
    rewrite is written in (the app decides what that means for recognition).
    With Shift already held, X reports the Left-Alt key as Meta_L (its second
    keymap level), so Meta_L counts as Left-Alt for press and release alike.

    Right-Alt (AltGr: 'alt_gr' on X11, 'alt_r' from evdev) held while the
    double-tap fires → research mode: keys gets research=True, rewrite stays
    False. AltGr wins over Left-Alt/Left-Ctrl; Left-Shift still selects the
    language. Escape calls escape_callback (if set) and is otherwise ignored.

    Left-Ctrl (vk 65507) also requests rewrite and selects terminal mode.
    It takes priority over Left-Alt; Right-Ctrl (vk 65508) only counts taps.
    Modifier flags are snapshotted at the second tap, never global Ctrl state.

    The double-tap calls activate_callback(language, rewrite, keys); keys is
    metadata about the modifiers at that moment (held flags, how long held or
    how long ago released), for the journal.

    toggle_language_callback / language_key remain for backward compatibility
    (old stateful AltGr toggle) but are unused by default.
    """

    TAP_WINDOW = 0.3   # max seconds between taps for double-tap
    # A second press later than TAP_WINDOW but within this is journalled as
    # 'double_tap_slow' (timing and modifier flags only): a missed start is
    # otherwise silent.
    SLOW_TAP_S = 1.0
    # Wayland: kernel time of the evdev event being handled, set by the input
    # hub around each callback. Tap timing then does not depend on how long an
    # earlier callback (stop, start) kept the reader busy. None on X11.
    event_time = None
    META_L_VK = 0xffe7  # keysym Meta_L: Left-Alt pressed or released while Shift is held
    ALTGR_VKS = (0xfe03, 0xffea)   # ISO_Level3_Shift, Alt_R (X11); evdev Key.alt_r is 65514 = 0xffea
    ESCAPE_VK = 0xff1b
    # Called (no arguments) on every Escape press; research mode cancels with it.
    escape_callback = None
    # Optional selection_release.InputTrace: Ctrl+A, other keys (no key text kept).
    trace = None

    def __init__(self, activate_callback, deactivate_callback,
                 toggle_language_callback=None, key=keyboard.Key.cmd_r,
                 language_key=None, default_language=None, shift_language='en'):
        self.activate_callback = activate_callback
        self.deactivate_callback = deactivate_callback
        self.toggle_language_callback = toggle_language_callback
        self.key = key
        self.language_key = language_key
        self.default_language = default_language
        self.shift_language = shift_language
        self.shift_held = False
        self.alt_held = False
        self.alt_as_meta = False
        self.ctrl_held = False
        self.altgr_held = False
        self.right_shift_held = False  # journal only: Right-Shift never selects a language
        self.right_ctrl_down = False  # only for recognising Ctrl+A, never a rewrite modifier
        self.main_down = False
        # Last press / release time per modifier, for the journal only.
        self.mod_times = {'shift': [None, None], 'alt': [None, None], 'ctrl': [None, None],
                          'shift_r': [None, None], 'altgr': [None, None]}
        self.last_press_time = 0
        self.last_release_time = None
        self.tap_count = 0
        self.lang_last_press_time = 0
        self.lang_tap_count = 0

    @staticmethod
    def _get_vk(k):
        """Get virtual key code from any pynput key representation."""
        if hasattr(k, 'vk') and k.vk is not None:
            return k.vk
        if hasattr(k, 'value') and hasattr(k.value, 'vk'):
            return k.value.vk
        return None

    def _key_matches(self, key, target):
        """Check if pressed key matches target using vk codes for precision."""
        # Always compare by vk code to distinguish left/right modifiers
        a, b = self._get_vk(key), self._get_vk(target)
        if a is not None and b is not None:
            return a == b
        return key == target

    def _is_left_alt(self, key, name):
        return name in ('alt', 'alt_l') or (name is None and self._get_vk(key) == self.META_L_VK)

    def _is_altgr(self, key, name):
        return name in ('alt_gr', 'alt_r') or (name is None and self._get_vk(key) in self.ALTGR_VKS)

    def _is_escape(self, key, name):
        return name in ('esc', 'escape') or self._get_vk(key) == self.ESCAPE_VK

    def _now(self):
        """Time of the event being handled: the evdev kernel time when the hub
        provides a plausible one, else now."""
        now = time.time()
        stamp = self.event_time
        if stamp is None or not -5 < now - stamp < 5:
            return now
        return stamp

    def _mod_event(self, mod, pressed):
        self.mod_times[mod][0 if pressed else 1] = self._now()

    def _journal_slow_tap(self, interval, now):
        """A double tap that came too late to start: metadata only, never raises."""
        try:
            info = dict(interval_s=round(interval, 3), window_s=self.TAP_WINDOW,
                        clock='event' if self.event_time is not None else 'process',
                        shift=self.shift_held, alt=self.alt_held, ctrl=self.ctrl_held)
            released = self.last_release_time
            if released is not None and self.last_press_time <= released <= now:
                info['first_hold_s'] = round(released - self.last_press_time, 3)
                info['gap_s'] = round(now - released, 3)
            diagnostic('double_tap_slow', **info)
        except Exception:
            pass

    def keys_info(self, now=None):
        """Modifier state at the second tap: metadata only, no key text."""
        now = time.time() if now is None else now
        info = {}
        for mod, held in (('shift', self.shift_held), ('alt', self.alt_held), ('ctrl', self.ctrl_held)):
            down, up = self.mod_times[mod]
            info[mod] = held
            if held and down is not None:
                info[mod + '_held_s'] = round(now - down, 3)
            elif up is not None:
                info[mod + '_released_s_ago'] = round(now - up, 3)
        if self.alt_held and self.alt_as_meta:
            info['alt_as_meta'] = True
        # AltGr (research mode): only when held or released before, so ordinary
        # starts keep their journal shape.
        if self.altgr_held or self.mod_times['altgr'][1] is not None:
            down, up = self.mod_times['altgr']
            info['altgr'] = self.altgr_held
            if self.altgr_held and down is not None:
                info['altgr_held_s'] = round(now - down, 3)
            elif up is not None:
                info['altgr_released_s_ago'] = round(now - up, 3)
        # Right-Shift is ignored for the language, but a start where the user meant
        # Shift and the service saw only Right-Shift must be recognisable.
        if self.right_shift_held or self.mod_times['shift_r'][1] is not None:
            down, up = self.mod_times['shift_r']
            info['shift_r'] = self.right_shift_held
            if self.right_shift_held and down is not None:
                info['shift_r_held_s'] = round(now - down, 3)
            elif up is not None:
                info['shift_r_released_s_ago'] = round(now - up, 3)
        return info

    def modifiers_held(self):
        """A start modifier (Left Alt, Left Ctrl, Left Shift, AltGr) is still down."""
        return self.alt_held or self.ctrl_held or self.shift_held or self.altgr_held

    def _trace_press(self, key):
        """Feed the input trace; cheap, never raises, keeps no key text."""
        try:
            kind = selection_release.classify_key(
                key, self.ctrl_held or self.right_ctrl_down, self._key_matches(key, self.key))
            if kind == 'select_all':
                self.trace.select_all()
            elif kind == 'other':
                self.trace.other_key()
        except Exception:
            pass

    def on_press(self, key):
        name = getattr(key, 'name', None)
        if self._get_vk(key) == 65508:
            self.right_ctrl_down = True
        if self.trace is not None:
            self._trace_press(key)
        if self._get_vk(key) == 65507:
            if not self.ctrl_held:
                self._mod_event('ctrl', True)
            self.ctrl_held = True
            return
        # Track Left-Shift held state for momentary language selection. Holding
        # Left-Shift while double-tapping the main key dictates in the shift
        # language (English) for that session only. Left-Shift reports name
        # 'shift' (vk 65505) on X11; Right-Shift ('shift_r') is ignored.
        if name in ('shift', 'shift_l'):
            if not self.shift_held:
                self._mod_event('shift', True)
            self.shift_held = True
            return
        if name == 'shift_r':
            if not self.right_shift_held:
                self._mod_event('shift_r', True)
            self.right_shift_held = True
            return
        # Left-Alt arrives as the generic name 'alt' (Alt_L), so it must be
        # tracked before the generic-modifier skip below; after Shift it
        # arrives as Meta_L (no name).
        if self._is_left_alt(key, name):
            if not self.alt_held:
                self._mod_event('alt', True)
                self.alt_as_meta = name is None
            self.alt_held = True
            return
        if self._is_altgr(key, name):
            if not self.altgr_held:
                self._mod_event('altgr', True)
            self.altgr_held = True
            return
        if self._is_escape(key, name):
            callback = self.escape_callback
            if callback is not None:
                try:
                    callback()
                except Exception:
                    pass
            return
        # Left-Ctrl was handled by vk above. Never derive it from a global
        # Ctrl state: that would also include the Right-Ctrl start key.
        if name in ('ctrl', 'alt'):
            return

        # Main key: Ctrl_R — double-tap start, single-tap stop
        if self._key_matches(key, self.key):
            if self.main_down:
                return  # autorepeat is not a second tap
            self.main_down = True
            current_time = self._now()
            interval = current_time - self.last_press_time
            if interval < self.TAP_WINDOW:
                self.tap_count += 1
            else:
                if self.tap_count == 1 and interval < self.SLOW_TAP_S:
                    self._journal_slow_tap(interval, current_time)
                self.tap_count = 1
            self.last_press_time = current_time

            if self.tap_count == 2:
                language = self.shift_language if self.shift_held else self.default_language
                self.tap_count = 0
                self.last_press_time = 0
                keys = self.keys_info(current_time)
                if self.altgr_held:
                    # Research wins over rewrite: AltGr is the most deliberate chord.
                    keys['research'] = True
                    self.activate_callback(language, False, keys)
                else:
                    self.activate_callback(language, self.alt_held or self.ctrl_held, keys)
            elif self.tap_count == 1:
                self.deactivate_callback()

        # Language key: Ctrl_L — double-tap toggles language
        elif self.language_key and self._key_matches(key, self.language_key):
            current_time = time.time()
            if current_time - self.lang_last_press_time < self.TAP_WINDOW:
                self.lang_tap_count += 1
            else:
                self.lang_tap_count = 1
            self.lang_last_press_time = current_time

            if self.lang_tap_count == 2:
                self.lang_tap_count = 0
                if self.toggle_language_callback:
                    self.toggle_language_callback()

    def on_release(self, key):
        name = getattr(key, 'name', None)
        if self._key_matches(key, self.key):
            if self.main_down:
                self.last_release_time = self._now()
            self.main_down = False
        if self._get_vk(key) == 65508:
            self.right_ctrl_down = False
        if self._get_vk(key) == 65507:
            if self.ctrl_held:
                self._mod_event('ctrl', False)
            self.ctrl_held = False
        elif name in ('shift', 'shift_l'):
            if self.shift_held:
                self._mod_event('shift', False)
            self.shift_held = False
        elif name == 'shift_r':
            if self.right_shift_held:
                self._mod_event('shift_r', False)
            self.right_shift_held = False
        elif self._is_left_alt(key, name):
            if self.alt_held:
                self._mod_event('alt', False)
            self.alt_held = False
        elif self._is_altgr(key, name):
            if self.altgr_held:
                self._mod_event('altgr', False)
            self.altgr_held = False

    def run(self):
        with keyboard.Listener(
                on_press=self.on_press,
                on_release=self.on_release) as listener:
            listener.join()


class MouseToggleListener():
    """Toggle dictation from the mouse side buttons.

    The keyboard trigger needs two hands: one on the mouse, one reaching for
    Ctrl_R. The thumb buttons are always under the hand that is already
    holding the mouse, so they carry the same start/stop action.

    Every configured button does the same thing -- there is no forward/back
    distinction here. A press starts a session when idle and stops it when
    recording, exactly like a double/single tap on Ctrl_R.

    Both thumb buttons pressed together (or one button bouncing) would
    otherwise read as start-then-immediate-stop, so presses inside
    COALESCE_WINDOW after an accepted press are swallowed.

    The listener does not suppress the button, so a browser still sees its
    normal back/forward navigation.
    """

    COALESCE_WINDOW = 0.4   # seconds; a second press inside this is the same intent

    def __init__(self, toggle_callback, button_names):
        self.toggle_callback = toggle_callback
        self.buttons = set()
        for raw in button_names:
            name = raw.strip()
            if not name:
                continue
            button = getattr(mouse.Button, name, None)
            if button is None:
                print('[mouse] Unknown button %r, ignored' % name)
                continue
            self.buttons.add(button)
        self.last_fire_time = 0.0

    def on_click(self, x, y, button, pressed):
        if not pressed or button not in self.buttons:
            return
        now = time.time()
        if now - self.last_fire_time < self.COALESCE_WINDOW:
            return
        self.last_fire_time = now
        # Journal metadata: which thumb button toggled (its name, no position).
        self.last_button = getattr(button, 'name', None)
        self.toggle_callback()

    def start(self):
        """Run the listener on its own daemon thread (non-blocking)."""
        if not self.buttons:
            return None
        listener = mouse.Listener(on_click=self.on_click)
        listener.daemon = True
        listener.start()
        print('Mouse toggle: %s starts/stops dictation.'
              % ', '.join(sorted(b.name for b in self.buttons)))
        return listener


def build_parser():
    parser = argparse.ArgumentParser(description='Dictation app powered by Faster whisper')
    parser.add_argument('--config', metavar='PATH',
                        help='''\
Settings file (YAML). Default: $DICTATION_CONFIG, else
~/.config/faster-whisper-dictation/config.yaml. Every option below can also be
set there; an option given here wins. See docs/configuration.md.''')
    parser.add_argument('-m', '--model-name', type=str, default='base',
                        help='''\
 Size of the model to use
 (tiny, tiny.en, base, base.en, small, small.en, medium, medium.en, large-v1, large-v2, or large).
 A path to a converted model directory, or a CTranslate2-converted Whisper model ID from the Hugging Face Hub.
 When a size or a model ID is configured, the converted model is downloaded from the Hugging Face Hub.
 Default: base.''')
    parser.add_argument('-k', '--key-combo', type=str,
                        help='''\
 Specify the key combination to toggle the app.
 
 See https://pynput.readthedocs.io/en/latest/keyboard.html#pynput.keyboard.Key for a list of keys supported.
 
 Examples: <cmd_l>+<alt>+x , <ctrl>+<alt>+a. Note on windows, the winkey is specified using <cmd>.
 
 Default: <win>+z on Windows (see below for MacOS and Linux defaults).''')
    parser.add_argument('-d', '--double-key', type=str,
                        help='''\
 If key-combo is not set, on macOS/linux the default behavior is double tapping a key to start recording.
 Tap the same key again to stop recording.
 
 On MacOS the key is Right Cmd and on Linux the key is Right Super (Right Win Key)
 
 You can set to a different key for double triggering.
 
 ''')
    parser.add_argument('-t', '--max-time', type=int, default=30,
                        help='''\
 Specify the maximum recording time in seconds.
 The app will automatically stop recording after this duration.
 Default: 30 seconds.''')
    parser.add_argument('-v', '--device', type=str, default='cpu',
                        help='''\
 By default we use 'cpu' for inference.
 If you have supported GPU with proper driver and libraries installed, you can set it to 'auto' or 'cuda'.''')
 
    parser.add_argument('-c', '--compute-type', type=str, default='int8',
                        help='''\
If your GPU stack supports it, you can set compute-type to 'float32' or 'float16' to improve accuracy. Default 'int8' ''')

    parser.add_argument('-l', '--language', type=str, default=None,
                        help='''\
Force a specific language for transcription (e.g., 'nl' for Dutch, 'en' for English).
This improves accuracy especially for short audio fragments where auto-detection can fail.
If not specified, language will be auto-detected.
Common codes: nl (Dutch), en (English), fr (French), de (German), es (Spanish).''')

    parser.add_argument('--shift-language', type=str, default='en',
                        help='''\
Language used for a session when Left-Shift is held while double-tapping the
start key (momentary, no state kept). The unshifted double-tap uses --language.
Default: en (English).''')

    parser.add_argument('--silence-ms', type=int, default=1000,
                        help='''\
Silence duration in milliseconds before splitting a speech chunk (streaming mode).
Lower values give faster feedback but may split mid-sentence.
Default: 1000 (1 second).''')

    parser.add_argument('--min-chunk-s', type=float, default=2.5,
                        help='''\
Eager-flush floor in seconds (streaming mode). Once you have spoken this long
since the last cut, the audio is split on the next micro-pause and transcription
starts immediately instead of waiting for a full >=silence-ms pause. Lower gives
faster feedback but shorter (less context) chunks; higher waits for more speech.
Set to 0 to disable eager flushing. Default: 2.5.''')

    parser.add_argument('--max-chunk-s', type=float, default=10,
                        help='''\
Eager-flush ceiling in seconds (streaming mode). Upper bound on an eager chunk:
the cut lands on the latest micro-pause still within this window, so Whisper gets
as much context as allowed. Higher = more context/quality, more latency on long
turns. Default: 10.''')

    parser.add_argument('--eager-prob', type=float, default=0.35,
                        help='''\
Speech-probability threshold for an early eager cut (streaming mode). Within the
allowed window the quietest moment is found; if its Silero speech probability is
at or below this value it counts as a real pause and is cut early. Lower = only
cut early on clearer silences (longer chunks); higher = cut early more eagerly.
At the ceiling a cut always happens at the quietest point. Default: 0.35.''')

    parser.add_argument('--paste-min-s', type=float, default=12.0,
                        help='''\
Hold-back paste buffer (streaming mode). Instead of transcribing and typing
every short eager chunk on its own, accumulate audio chunks until they total
this many seconds, then transcribe them merged in one pass and paste the result
in one go. More context per pass = better accuracy; the trade-off is text lands
in fewer, larger blocks with a bit more delay. A real >=silence-ms pause (natural
sentence end) always flushes early, as does the end of the turn. Set to 0 to
transcribe each chunk immediately (old behaviour). Default: 12.''')

    parser.add_argument('--context-chars', type=int, default=500,
                        help='''\
Carry a rolling tail of previously transcribed text (this session) into each next
chunk as Whisper's initial_prompt (streaming mode). Restores cross-chunk context
lost by eager-flush splitting, improving accuracy on fluent dictation. The tail
is capped at this many characters (well under Whisper's 224-token prompt window)
and resets on session start and language toggle. Set to 0 to disable. Default: 500.''')

    parser.add_argument('--auto-stop-silence', type=int, default=10,
                        help='''\
Automatically stop recording after this many seconds of silence (streaming mode).
Set to 0 to disable auto-stop. Default: 10 seconds.''')

    parser.add_argument('--batch-mode', action='store_true',
                        help='''\
Use original batch mode: record all audio first, then transcribe, then type.
By default, streaming mode with VAD is used for real-time feedback.''')

    parser.add_argument('--no-transcribe-vad', action='store_true',
                        help='''\
Deprecated no-op: the VAD gate is off by default. Kept so existing service
files and scripts keep working.''')

    parser.add_argument('--transcribe-vad', action='store_true',
                        help='''\
Gate the transcribe call with VAD, removing silence before decoding. This stops
subtitle artefacts at the source, but it also shifts segment boundaries and can
change how unclear passages are recognised, so it is OFF by default: the phrase
filter removes the same artefacts afterwards without touching recognition.
Enable only if a new artefact slips through that the filter does not catch.''')

    parser.add_argument('--no-hallucination-filter', action='store_true',
                        help='''\
Disable the phrase filter that drops a chunk consisting entirely of a known
silence artefact (see HALLUCINATION_PHRASES). Text inside a real sentence is
never touched; each drop is logged as [filter].''')

    parser.add_argument('--no-space-rule-runs', action='store_true',
                        help='''\
Disable spacing of character runs. By default '***' is typed as '* * *' and
'---' as '- - -', so dictated punctuation can never render as a horizontal
rule, table separator or heading underline in Markdown.''')

    parser.add_argument('--ellipsis-style', choices=['space', 'single', 'keep'], default='space',
                        help='''\
How a dictated pause ('...') is typed. 'space' writes '. . .' so no editor or
chat client can auto-format it into a dash; 'single' writes one ellipsis
character; 'keep' leaves it as typed. Default: space.''')
    parser.add_argument('--mouse-buttons', type=str, default='button8,button9,button10,button11',
                        help='''\
Comma-separated pynput mouse buttons that toggle dictation, so a session can be
started without letting go of the mouse. Every listed button does the same
thing: press once to start, press again to stop. Presses within 0.4s of each
other count as one, so hitting both thumb buttons together is harmless.
button8/button9 are the thumb buttons as the kernel reports them; button10/11
are what they become once X remaps them away from browser back/forward (see
the xinput set-button-map line in install.sh), so both pairs are listed and
the trigger survives with or without that remap.
Set to an empty string to disable. Default: button8,button9,button10,button11.''')
    return parser


def parse_args(argv=None, environ=None):
    """Command line on top of config.yaml (and DICTATION_REWRITE_*) on top of the code defaults."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config')
    explicit_path = pre.parse_known_args(argv)[0].config
    loaded = settings.load(environ, explicit_path)
    parser = build_parser()
    parser.set_defaults(**settings.cli_defaults(loaded))
    args = parser.parse_args(argv)
    # Which options were given explicitly: parse again with every default suppressed.
    probe = build_parser()
    for action in probe._actions:
        action.default = argparse.SUPPRESS
    settings.mark_cli(loaded, vars(probe.parse_args(argv)))
    args.settings = loaded
    return args


def apply_settings(loaded, environ=None):
    """Settings without a CLI option go to the module and class attributes that hold them."""
    global SOUND_START, SOUND_STOP, REWRITE_ENVIRON, CONTEXT_MAX_AGES, RELEASE_SELECTION, CONTEXT_BADGE
    global REPLACEMENTS, STATUS_BOX, HOLD_AFTER_INPUT
    import coverage_ledger
    import replacements
    MultiTapKeyListener.TAP_WINDOW = loaded.get('keys.tap_window_s')
    MouseToggleListener.COALESCE_WINDOW = loaded.get('mouse.coalesce_s')
    coverage_ledger.STOP_STATUS = loaded.get('output.stop_status')
    extra = loaded.get('output.extra_terminal_classes')
    if extra:
        KeyboardReplayer.TERMINAL_CLASSES = KeyboardReplayer.TERMINAL_CLASSES | set(extra)
    SOUND_START = os.path.expanduser(loaded.get('sounds.start'))
    SOUND_STOP = os.path.expanduser(loaded.get('sounds.stop'))
    REWRITE_ENVIRON = settings.rewrite_environ(loaded, environ)
    CONTEXT_MAX_AGES = (loaded.get('rewrite.context.primary_max_age_s'),
                        loaded.get('rewrite.context.clipboard_max_age_s'))
    RELEASE_SELECTION = loaded.get('rewrite.context.release_selection')
    CONTEXT_BADGE = loaded.get('rewrite.context.badge')
    STATUS_BOX = loaded.get('output.status_box')
    HOLD_AFTER_INPUT = loaded.get('output.hold_after_input')
    # A missing or broken list only gives a journal warning; never a stop.
    REPLACEMENTS = replacements.load(loaded.get('recognition.replacements_file'),
                                     coverage_ledger.diagnostic)


# ---------------------------------------------------------------------------
# Batch-mode App (original transitions state machine)
# ---------------------------------------------------------------------------

class States(enum.Enum):
    READY        = 1
    RECORDING    = 2
    TRANSCRIBING = 3
    REPLAYING    = 4


transitions = [
    {'trigger':'start_recording'     ,'source': States.READY        ,'dest': States.RECORDING    },
    {'trigger':'finish_recording'    ,'source': States.RECORDING    ,'dest': States.TRANSCRIBING },
    {'trigger':'finish_transcribing' ,'source': States.TRANSCRIBING ,'dest': States.REPLAYING    },
    {'trigger':'finish_replaying'    ,'source': States.REPLAYING    ,'dest': States.READY        },
]


class BatchApp():
    """Original batch-mode app using transitions state machine."""

    def __init__(self, args):
        m = Machine(states=States, transitions=transitions, send_event=True, ignore_invalid_triggers=True, initial=States.READY)

        self.m = m
        self.args = args
        self.recorder    = Recorder(m.finish_recording)
        self.transcriber = SpeechTranscriber(m.finish_transcribing, args.model_name, args.device,
                                             args.compute_type, args.language,
                                             vad_filter=args.transcribe_vad)
        self.replayer    = KeyboardReplayer(m.finish_replaying)
        self.timer = None

        m.on_enter_RECORDING(self.recorder.start)
        m.on_enter_TRANSCRIBING(self.transcriber.transcribe)
        m.on_enter_REPLAYING(self.replayer.replay)

        # https://freesound.org/people/leviclaassen/sounds/107786/
        # https://freesound.org/people/MATRIXXX_/
        self.SOUND_EFFECTS = {
            "start_recording": loadwav(SOUND_START),
            "finish_recording": loadwav(SOUND_STOP)
        }

    def beep(self, k, wait=True):
        playsound(self.SOUND_EFFECTS[k], wait=wait)

    def start(self, language=_UNSET, rewrite_mode=False, keys=None):
        # Rewrite mode exists only in streaming mode; batch mode ignores it.
        if self.m.is_READY():
            if language is not _UNSET:
                self.transcriber.language = language
            # Start recording BEFORE beep so no audio is missed
            if self.args.max_time:
                self.timer = threading.Timer(self.args.max_time, self.timer_stop)
                self.timer.start()
            self.m.start_recording()
            self.replayer.capture_target_window()
            self.beep("start_recording", wait=False)
            return True

    def stop(self):
        if self.m.is_RECORDING():
            self.recorder.stop()
            if self.timer is not None:
                self.timer.cancel()
            self.beep("finish_recording", wait=False)
            return True

    def timer_stop(self):
        print('Timer stop')
        self.stop()

    def toggle_language(self):
        """Toggle transcription language between nl and en."""
        current = self.transcriber.language
        new_lang = 'en' if current == 'nl' else 'nl'
        self.transcriber.language = new_lang
        lang_name = 'English' if new_lang == 'en' else 'Nederlands'
        print('[Language] Switched to %s (%s)' % (lang_name, new_lang))
        # Audio feedback: two quick beeps (distinct from single start/stop beep)
        self.beep("start_recording", wait=True)
        self.beep("start_recording", wait=False)

    def toggle(self):
        return self.start() or self.stop()

    def run(self):
        def normalize_key_names(keyseqs, parse=False):
            k = keyseqs.replace('<win>', '<cmd>').replace('<win_r>', '<cmd_r>').replace('<win_l>', '<cmd_l>').replace('<super>', '<cmd>').replace('<super_r>', '<cmd_r>').replace('<super_l>', '<cmd_l>')
            if parse:
                k = keyboard.HotKey.parse(k)[0]
            print('Using key:', k)
            return k

        if (platform.system() != 'Windows' and not self.args.key_combo) or self.args.double_key:
            key = self.args.double_key or (platform.system() == 'Linux' and '<ctrl_r>') or '<cmd_r>'
            keylistener = MultiTapKeyListener(
                self.start, self.stop,
                key=normalize_key_names(key, parse=True),
                default_language=self.args.language,
                shift_language=self.args.shift_language,
            )
            self.m.on_enter_READY(lambda *_: print("Double tap %s to start/stop (language: %s). Hold Left-Shift + double tap to dictate in %s."
                                                   % (key, self.args.language or 'auto-detect', self.args.shift_language)))
        else:
            key = self.args.key_combo or '<win>+z'
            keylistener= KeyListener(self.toggle, normalize_key_names(key))
            self.m.on_enter_READY(lambda *_: print("Press ", key, " to start/stop recording."))
        self.mouse_listener = MouseToggleListener(
            self.toggle, (self.args.mouse_buttons or '').split(',')).start()
        self.m.to_READY()
        keylistener.run()


# ---------------------------------------------------------------------------
# Streaming-mode App (new VAD-based pipeline)
# ---------------------------------------------------------------------------

class App():
    """Streaming dictation app with VAD-based chunking.

    Architecture: 4 threads connected by queues.

      [Recording Thread] -> audio frames -> [VAD Thread] -> speech chunks
                                             (inside StreamingRecorder)
          -> transcription_queue -> [Transcription Thread]
          -> typing_queue -> [Typing Thread]

    Sentinel flow: recorder.stop() puts None on transcription_queue
                   -> transcription thread puts None on typing_queue
                   -> typing thread runs the stop check and sets session.done

    Sessions: stop() releases `active` as soon as the recorder is flushed, so
    a new start is never refused. The new session records at once, but its
    transcription waits for the previous session's done event: decoding,
    stop-check corrections and pastes stay strictly in session order.
    """

    class Session:
        """Per-session state, so a new start never shares queues, ledger,
        recorder or paste target with a previous session still finishing."""
        PREVIOUS_WAIT_S = 300

        def __init__(self, transcription_queue, typing_queue, ledger=None, recorder=None,
                     previous=None, language=_UNSET, target_wid=None, rewrite=False,
                     output_language=_UNSET, terminal_mode=False, research=False):
            self.transcription_queue = transcription_queue
            self.typing_queue = typing_queue
            self.ledger = ledger
            self.recorder = recorder
            self.previous = previous  # threading.Event of the previous session
            self.language = language
            self.target_wid = target_wid
            # Rewrite mode: nothing is pasted during the session; at stop the
            # full text is rewritten once and pasted into the window that is
            # active at stop (paste_wid). context lives only in this object
            # and is cleared when the session ends.
            self.rewrite = rewrite
            # Research mode records like rewrite mode (held text, context), but at
            # stop hands the dictation to a background Pi session (research.py).
            self.research = research
            self.terminal_mode = terminal_mode
            self.mode = ('research' if research else 'terminal' if terminal_mode
                         else 'rich' if rewrite else 'plain')
            # Language the rewrite is written in; by default the recognition language.
            self.output_language = language if output_language is _UNSET else output_language
            self.context = None
            # True when a context source was refused as secret (password
            # manager hint): the LLM log then keeps no row of this session.
            self.context_secret = False
            self.paste_wid = None
            self.held = []
            self.done = threading.Event()
            # Status box: (mode code, language code, context characters), and
            # counts only. Never any text of the session.
            self.status_info = ('research' if research else 'rewrite_line' if rewrite and terminal_mode
                                else 'rewrite' if rewrite else 'dictate', '', 0)
            self.status_final = False
            self.mic_silent = False
            self.pasted = 0
            self.paste_failed = 0
            # Paste guard (time.monotonic): when the session started and
            # stopped, the last paste, and text held instead of pasted.
            self.started_at = time.monotonic()
            self.stopped_at = None
            self.stop_mouse = False
            self.last_paste_at = None
            self.held_texts = []

    def __init__(self, args, *, context_source=None):
        self.args = args
        self.context_source = context_source
        # active = recording and accepting stop; a stopped session may still be
        # transcribing, running its stop check or pasting corrections.
        self.active = False
        self.session = None

        # Queues connecting the pipeline stages
        self.transcription_queue = queue.Queue()
        self.typing_queue = queue.Queue()

        # Workers
        self.transcription_worker = TranscriptionWorker(
            args.model_name, args.device, args.compute_type, args.language,
            context_chars=args.context_chars,
            vad_filter=args.transcribe_vad,
            filter_hallucinations=not args.no_hallucination_filter,
            space_rule_runs=not args.no_space_rule_runs,
            ellipsis_style=args.ellipsis_style,
        )
        self.replayer = KeyboardReplayer()
        self.recorder = None  # created fresh each session
        self.timer = None

        # Sound effects
        self.SOUND_EFFECTS = {
            "start_recording": loadwav(SOUND_START),
            "finish_recording": loadwav(SOUND_STOP)
        }
        self.SOUND_EFFECTS.update(rewrite_sounds(self.SOUND_EFFECTS["start_recording"]))

        # Rewrite mode (Left-Alt + double tap). Optional; without configuration
        # the hotkey falls back to ordinary dictation with a journal line.
        self.rewrite_config, self.rewrite_reason = rewrite.load_config(REWRITE_ENVIRON)
        self._announce_rewrite()
        # LLM log (log.* settings): a writer thread; the paste path only queues.
        self.llm_log = None
        if getattr(args, 'settings', None) is not None:
            try:
                import llm_log
                self.llm_log = llm_log.from_settings(args.settings, diagnostic)
            except Exception as exc:  # never stop dictation for the log
                diagnostic('llm_log_unavailable', error=type(exc).__name__)
        self.benchmark_store = None
        self.benchmark_private = bool(getattr(args, 'settings', None) is not None
                                      and args.settings.get('benchmark.enabled'))
        if self.benchmark_private:
            try:
                import benchmark
                self.benchmark_store = benchmark.from_settings(
                    args, diagnostic, rewrite_environ=REWRITE_ENVIRON,
                    service_started_at=SERVICE_STARTED_AT)
            except Exception as exc:
                diagnostic('benchmark_unavailable', error=type(exc).__name__)
        self.status = self._make_status_box()
        # Research mode (AltGr + double tap): optional; off by default.
        self.research_config, self.research_reason, self.research_runner = None, 'disabled', None
        self._paste_lock = threading.Lock()
        self._dictation_box_until = 0.0
        self._box_writes = 0
        if getattr(args, 'settings', None) is not None:
            try:
                import research
                self.research_config, self.research_reason = research.load_config(args.settings)
                if self.research_config is not None:
                    self.research_runner = research.Runner(self.research_config, log=diagnostic)
            except Exception as exc:  # never stop dictation for research mode
                self.research_reason = 'error_' + type(exc).__name__
        diagnostic('research_config', available=self.research_runner is not None, reason=self.research_reason)

    def _make_status_box(self):
        """Wayland: the status box through the helper; None elsewhere or when off."""
        replayer = self.replayer
        if not (WAYLAND and STATUS_BOX and hasattr(replayer, 'show_status')):
            return None
        import status_box
        box = status_box.StatusBox(replayer.show_status, replayer.clear_status,
                                   badge=replayer.show_badge if CONTEXT_BADGE else None,
                                   research=getattr(replayer, 'show_research', None),
                                   log=diagnostic)
        box.clear()  # a box left behind by a previous instance that died
        return box

    def _status(self, session, phase, final=False):
        """Show phase for session on the status box. Only the newest session
        shows; never raises. The box gets codes and counts only."""
        box = getattr(self, 'status', None)
        if box is None or session is None or session is not getattr(self, 'session', None):
            return
        try:
            if final:
                session.status_final = True
            mode, language, chars = session.status_info
            box.show(phase, mode, language, chars)
            # The research box waits until this phase has had its time on screen.
            self._dictation_box_until = (time.monotonic() + self.DICTATION_HOLD_S.get(phase, 3.1)
                                         if final else float('inf'))
            self._box_writes = getattr(self, '_box_writes', 0) + 1
        except Exception as exc:
            diagnostic('status_box', sent=False, error=type(exc).__name__)

    # Seconds a final dictation phase keeps the box (the extension's hide times).
    DICTATION_HOLD_S = {'pasted': 1.6, 'nothing': 3.1}

    def _status_end(self, session):
        """Final phase of a plain dictation session, from counts only."""
        if session.paste_failed:
            phase = 'paste_refused'
        elif session.pasted:
            phase = 'pasted'
        else:
            phase = 'mic_silent' if session.mic_silent else 'nothing'
        self._status(session, phase, final=True)

    def _announce_rewrite(self):
        if not self.rewrite_config:
            print('Rewrite mode: not available (%s); Left-Alt sessions dictate normally.'
                  % self.rewrite_reason)
            return
        cfg = self.rewrite_config
        limit, problem = cfg.context_max_chars, cfg.context_max_chars_invalid
        if problem:
            # The reason only, never the configured value.
            diagnostic('rewrite_setting_invalid', setting=rewrite.CONTEXT_MAX_CHARS_ENV,
                       reason=problem, default=limit)
        print('Rewrite mode: model %s, time-out %gs, reply context up to %d characters%s.'
              % (cfg.model, cfg.timeout_s, limit,
                 ' (%s invalid: %s, default used)' % (rewrite.CONTEXT_MAX_CHARS_ENV, problem)
                 if problem else ''))

    def beep(self, k, wait=True):
        playsound(self.SOUND_EFFECTS[k], wait=wait)

    def _mic_silent_alert(self, session=None):
        """Three equal tones: the microphone passes only exact zeros. Called
        from the recording thread, so the stream opens on a thread of its own."""
        if session is not None:
            session.mic_silent = True
            if getattr(session, 'recorder', None) is not None and getattr(self, 'active', False):
                self._status(session, 'recording_silent')
        threading.Thread(target=self.beep, args=('mic_silent', False), daemon=True).start()

    def _load_cpu_recovery_worker(self):
        """Same model on the CPU, for OomRecovery only; never kept after a stop check."""
        gpu = self.transcription_worker
        return TranscriptionWorker(
            self.args.model_name, 'cpu', 'int8', gpu.language, context_chars=0,
            vad_filter=gpu.vad_filter, filter_hallucinations=gpu.filter_hallucinations,
            space_rule_runs=gpu.space_rule_runs, ellipsis_style=gpu.ellipsis_style,
            model_options=dict(cpu_threads=OomRecovery.CPU_THREADS, local_files_only=True))

    def _stop_check(self, ledger, deliver, **options):
        capture = getattr(ledger, 'benchmark_capture', None)
        if capture is not None and not capture.excluded:
            import benchmark

            def observe(worker, audio, text):
                benchmark.event(ledger, 'recovery', worker, audio, text)

            def decode(audio):
                worker = self.transcription_worker
                text = worker.transcribe_chunk(audio, recovery=True)
                observe(worker, audio, text)
                return text

            recovery = OomRecovery(decode, self._load_cpu_recovery_worker, on_cpu_decode=observe)

            def decode_range(audio, start):
                worker = self.transcription_worker

                def on_attempt(kind, language=worker.language, vad_filter=worker.vad_filter):
                    benchmark.event(ledger, 'decode', start, len(audio), kind, None, 0, 0,
                                    language, vad_filter)

                return recovery.decode(audio, on_attempt=on_attempt)

            options['decode_range'] = decode_range
        else:
            recovery = OomRecovery(
                lambda audio: self.transcription_worker.transcribe_chunk(audio, recovery=True),
                self._load_cpu_recovery_worker)
        try:
            return ledger.finish(recovery.decode, deliver, is_artifact=is_hallucination,
                                 discard_recovery=transcript_discard_reason, **options)
        finally:
            recovery.close()

    def start(self, language=_UNSET, rewrite_mode=False, keys=None, button=None):
        """Begin a streaming dictation session.

        language: transcription language for THIS session, chosen at start
        time from the hotkey modifier (Left-Shift held -> English, otherwise
        the configured default). Set every session so nothing is remembered.
        None means auto-detect. _UNSET keeps the worker's current language;
        toggle() (thumb button, key combo) passes the configured -l instead.

        rewrite_mode: Left-Alt or Left-Ctrl was held. Left-Ctrl additionally
        forces terminal mode (no HTML, Ctrl+Shift+V). Without a usable configuration the
        session runs as ordinary dictation after an error tone. In rewrite
        mode `language` is only the language to write in (Left-Shift:
        English); recognition keeps the configured language (-l), so Dutch
        speech is recognised as Dutch and the rewrite writes English.

        keys: modifier metadata from the hotkey listener, for the journal.
        """
        if self.active:
            return None
        started_at = time.monotonic()
        start_sound = 'start_recording'
        research_mode = bool(keys and keys.get('research'))
        if research_mode:
            runner = getattr(self, 'research_runner', None)
            if runner is not None and runner.busy:
                # AltGr + double tap while a session runs: cancel it, record nothing.
                self._research_cancel('hotkey')
                return None
            if runner is None:
                diagnostic('research_unavailable', reason=getattr(self, 'research_reason', 'disabled'))
                research_mode = False
                start_sound = 'rewrite_unavailable'
            else:
                rewrite_mode = True   # record and hold like rewrite mode
        if rewrite_mode and not research_mode:
            unavailable = rewrite.availability(getattr(self, 'rewrite_config', None),
                                               getattr(self, 'rewrite_reason', None))
            if unavailable:
                diagnostic('rewrite_unavailable', reason=unavailable)
                rewrite_mode = False
                start_sound = 'rewrite_unavailable'

        self.active = True
        previous = self.session.done if self.session is not None else None
        if previous is not None and not previous.is_set():
            # Previous session still finishing: record now, decode and paste after it.
            diagnostic('start_while_finishing')

        # Fresh queues per session; a finishing session keeps its own.
        self.transcription_queue = queue.Queue()
        self.typing_queue = queue.Queue()

        self.ledger = CoverageLedger()
        # Publish the new session before anything slow (recorder start, xdotool):
        # a previous session that ends meanwhile must see it is no longer the
        # current one, or it would clear `active` while this one records.
        spoken = language
        if rewrite_mode and not research_mode and language is not _UNSET:
            spoken = getattr(getattr(self, 'args', None), 'language', None)
        session = self.Session(self.transcription_queue, self.typing_queue, self.ledger,
                               None, previous, spoken, None, rewrite=rewrite_mode,
                               output_language=language, research=research_mode,
                               terminal_mode=bool(keys and keys.get('ctrl')) and not research_mode)
        self.ledger.on_digital_silence = lambda: self._mic_silent_alert(session)
        self.session = session
        import status_box  # local: tests load App without module imports
        default = getattr(getattr(self, 'args', None), 'language', None)
        shown = language if rewrite_mode else spoken
        session.status_info = (
            'research' if research_mode else
            status_box.mode_of(rewrite_mode, session.terminal_mode, start_sound == 'rewrite_unavailable'),
            '' if shown is _UNSET or shown == default else status_box.language_code(shown), 0)
        start_meta = dict(language='unchanged' if spoken is _UNSET else spoken or 'auto')
        if rewrite_mode:
            start_meta['output_language'] = None if language is _UNSET else language
        if keys:
            start_meta['keys'] = keys
        if button:
            start_meta['button'] = button  # thumb-button start (name only)
        diagnostic('session_start', max_seconds=MAX_SECONDS, pcm_bytes_per_minute=RATE*2*60,
                   rewrite=rewrite_mode and not research_mode, research=research_mode, mode=session.mode,
                   **start_meta)
        # Create fresh recorder and start BEFORE beep so no audio is missed
        self.recorder = StreamingRecorder(
            self.transcription_queue,
            silence_ms=self.args.silence_ms,
            auto_stop_silence_s=self.args.auto_stop_silence or None,
            on_auto_stop=lambda: self._auto_stop(session),
            min_chunk_s=self.args.min_chunk_s,
            max_chunk_s=self.args.max_chunk_s,
            eager_prob=self.args.eager_prob,
            ledger=self.ledger,
        )
        session.recorder = self.recorder
        if getattr(self, 'benchmark_private', False):
            self.ledger.benchmark_private = True
        store = getattr(self, 'benchmark_store', None)
        if store is not None:
            try:
                import benchmark
                session.benchmark_capture = benchmark.Capture(store, self.args, session, REPLACEMENTS)
                self.recorder.benchmark_capture = self.ledger.benchmark_capture = session.benchmark_capture
            except Exception as exc:
                store.warn('capture_setup', exc)
        self.recorder.start()
        settings = getattr(self.args, 'settings', None)
        if settings is not None and settings.get('recognition.chat_context'):
            if self.args.context_chars:
                from chat_context import Pending
                source = getattr(self, 'context_source', None)
                if source is None:
                    from wfl_chat_source import wfl_source
                    source = wfl_source(settings.get('recognition.chat_context_selection_max_age_s'),
                                        keep_observation=getattr(session, 'benchmark_capture', None) is not None)
                session.chat_pending = Pending(source, on_timeout=lambda ms: diagnostic(
                    'chat_context_lookup_complete', reason='timeout', ms=ms))
                session.chat_budget = settings.get('recognition.chat_context_tokens')
            else:
                session.chat_lookup = dict(reason='rolling_disabled')
                diagnostic('chat_context_lookup', **session.chat_lookup)
                if getattr(session, 'benchmark_capture', None) is not None:
                    benchmark.event(session, 'chat_lookup', None, 'rolling_disabled', None, False)
        session.target_wid = self.replayer.window_id()
        if getattr(session, 'benchmark_capture', None) is not None:
            benchmark.event(session, 'check_focus', self.replayer, session.target_wid)
        if rewrite_mode:
            # Read once, now: after the recorder (no audio lost) and before
            # anything of this session pastes. Never read again.
            options = {} if CONTEXT_MAX_AGES is None else dict(max_ages=CONTEXT_MAX_AGES)
            read_at = time.monotonic()
            # Wayland: age and origin of the selection come from the shell extension.
            if globals().get('WAYLAND', False):
                options['shell'] = getattr(self.replayer, 'shell', None)
            max_chars = getattr(getattr(self, 'rewrite_config', None), 'context_max_chars', None) or 100_000
            context = context_capture.capture(max_chars=max_chars, **options)
            read_done = time.monotonic()
            session.context = context.text
            session.context_secret = 'secret_hint' in (context.reasons or {}).values()
            diagnostic('rewrite_context', **context.journal())
            start_sound = 'rewrite_start_context' if context.text else 'rewrite_start'
            if context.text:
                session.status_info = session.status_info[:2] + (context.chars,)
            # The status box shows the context count; the badge only without it.
            if context.text and CONTEXT_BADGE and getattr(self, 'status', None) is None:
                if globals().get('WAYLAND', False):
                    self._shell_badge(context.chars)
                else:
                    context_badge.launch(context.chars, log=diagnostic)
            self._plan_selection_release(session, context, started_at, read_at, read_done, previous)

        self._status(session, 'recording')
        self.beep(start_sound, wait=False)
        print('Recording (streaming mode) ...')

        # Start transcription and typing threads
        self._transcription_thread = threading.Thread(
            target=self._transcription_loop, args=(session,), daemon=True
        )
        self._typing_thread = threading.Thread(
            target=self._typing_loop, args=(session,), daemon=True
        )
        self._transcription_thread.start()
        self._typing_thread.start()

        # Hard wall-clock cap as well as the sample-count cap in the recorder.
        duration = min(self.args.max_time or MAX_SECONDS, MAX_SECONDS)
        self.timer = threading.Timer(duration, self.timer_stop)
        self.timer.start()

        return True

    def _shell_badge(self, chars):
        """Wayland: the extension draws the badge. Fire and forget; never raises."""
        def run():
            try:
                self.replayer.show_badge(chars)
                diagnostic('context_badge', started=True, backend='shell')
            except Exception as exc:
                diagnostic('context_badge', started=False, backend='shell', error=type(exc).__name__)
        try:
            threading.Thread(target=run, daemon=True).start()
        except Exception as exc:
            diagnostic('context_badge', started=False, backend='shell', error=type(exc).__name__)

    def _focus_reader(self):
        """Focus source for selection_release: X input focus, or the shell's window id."""
        if globals().get('WAYLAND', False):
            return self.replayer.focus_id
        return selection_release.focus_window

    def _plan_selection_release(self, session, context, started_at, read_at, read_done, previous):
        """Release a Ctrl+A selection taken as context (selection_release). Never raises.

        Plans now, on the listener thread; waits for the start chord to be
        released on a thread of its own, so the listener keeps seeing keys.
        """
        try:
            if not RELEASE_SELECTION:
                diagnostic('selection_release', fired=False, reason='disabled', wait_s=0)
                return
            trace = getattr(self, 'input_trace', None)
            listener = getattr(self, 'key_listener', None)
            if trace is None or listener is None:
                diagnostic('selection_release', fired=False, reason='keys_unknown', wait_s=0)
                return
            terminal = bool(session.terminal_mode)
            if not terminal and context.source == 'primary':
                wm_class = getattr(self.replayer, '_get_active_window_class', lambda: '')()
                terminal = wm_class in getattr(self.replayer, 'TERMINAL_CLASSES', ())
            start = selection_release.StartState(
                now=read_at, context_source=context.source,
                primary_age_s=context.age_s if context.source == 'primary' else None,
                focus_window=context.focus_window, focus_is_terminal=terminal,
                owner_same_client=context.owner_same_client, probe_done=read_done,
                previous_busy=previous is not None and not previous.is_set())
            ok, reason = selection_release.plan_release(trace.snapshot(), start)
            if not ok:
                diagnostic('selection_release', fired=False, reason=reason, wait_s=0)
                return
            def run():
                result = selection_release.wait_and_release(
                    trace, started_at, context.focus_window, listener.modifiers_held,
                    self.replayer.send_ctrl_home,
                    session_active=lambda: self.session is session and self.active,
                    focus=self._focus_reader())
                diagnostic('selection_release', **result)
            threading.Thread(target=run, daemon=True).start()
        except Exception as exc:
            diagnostic('selection_release', fired=False, reason='error', error=type(exc).__name__, wait_s=0)

    def stop(self, trigger='key', button=None):
        """Stop the current dictation session."""
        if not self.active:
            return None

        self._mark_stopped(getattr(self, 'session', None), trigger, button)
        print('Stopping ...')
        self.beep("finish_recording", wait=False)  # immediate feedback
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self._fix_paste_window(getattr(self, 'session', None))
        self._status(getattr(self, 'session', None), 'finishing')

        # Stop recorder — this flushes remaining audio and sends sentinel
        self.recorder.stop()
        # A new start may begin now; this session finishes on its own threads.
        self.active = False
        return True

    def _auto_stop(self, session=None, trigger='auto'):
        """Auto-stop: double beep to distinguish from manual stop."""
        if session is not None and session is not getattr(self, 'session', None):
            # Silence timeout of an older session: stop only its own recorder,
            # never the current session's.
            if session.recorder is not None and getattr(session.recorder, 'recording', False):
                diagnostic('stale_auto_stop')
                session.recorder.stop()
            return None
        if not self.active:
            return None

        self._mark_stopped(getattr(self, 'session', None), trigger)
        print('Auto-stopping (silence timeout) ...')
        self.beep("finish_recording", wait=True)
        self.beep("finish_recording", wait=False)
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self._fix_paste_window(getattr(self, 'session', None))
        self._status(getattr(self, 'session', None), 'finishing')

        self.recorder.stop()
        self.active = False
        return True

    def timer_stop(self):
        print('Timer stop')
        self.ledger.incident('timer_stop')
        self._auto_stop(trigger='timer')

    def _mark_stopped(self, session, trigger, button=None):
        """Remember when and how the session stopped, for the paste guard. Never raises."""
        try:
            if session is None or session.stopped_at is not None:
                return
            session.stopped_at = time.monotonic()
            session.stop_mouse = trigger == 'mouse'
            session.benchmark_stop_source = trigger
            meta = dict(button=button) if button else {}
            diagnostic('session_stop', trigger=trigger, **meta)
        except Exception:
            pass

    def _paste_guard(self, session):
        """(hold reason or None, metadata) for the next paste of session. Never raises.

        After stop, a mouse press or a typed key (Ctrl+A included) may have
        moved the caret or the focus: the paste would land where Mark clicked
        or typed, not after his dictation. Then the text is held in CopyQ and
        on the clipboard instead (output.hold_after_input). During recording
        the same input is only journaled. Metadata only, never text or keys.
        """
        meta = {}
        try:
            now = time.monotonic()
            stopped = getattr(session, 'stopped_at', None)
            if stopped is not None:
                meta['since_stop_s'] = round(now - stopped, 2)
            trace = getattr(self, 'input_trace', None)
            snap = trace.snapshot() if trace is not None else None
            if snap is None or not snap.keys_known:
                meta['guard'] = 'unknown'
                return None, meta
            for name, at in (('mouse_ago_s', snap.last_mouse_press_at), ('key_ago_s', snap.last_other_key_at)):
                if at is not None and 0 <= now - at <= 600:
                    meta[name] = round(now - at, 1)
            gesture = getattr(self, '_gesture_at', None)
            mouse_after = None if gesture is None else gesture + GESTURE_PRESS_S
            since_paste = getattr(session, 'last_paste_at', None) or getattr(session, 'started_at', now)
            meta['input_since_paste'] = selection_release.input_since(snap, since_paste, mouse_after)
            if stopped is None:
                meta['guard'] = 'recording'
                return None, meta
            if getattr(session, 'stop_mouse', False):
                mouse_after = max(mouse_after or stopped, stopped + GESTURE_PRESS_S)
            after = selection_release.input_since(snap, stopped, mouse_after)
            meta['input_after_stop'] = after
            if after and HOLD_AFTER_INPUT:
                meta['guard'] = 'held'
                return 'input_after_stop', meta
            meta['guard'] = 'off' if after else 'clear'
            return None, meta
        except Exception as exc:
            meta.update(guard='error', error=type(exc).__name__)
            return None, meta

    def _private_transcription(self, session):
        return (getattr(self, 'benchmark_private', False)
                or getattr(session, 'chat_lookup', {}).get('reason') == 'ready')

    def _paste(self, session, text, **kwargs):
        """Paste text for session through the guard; held text accumulates, so
        the clipboard always has everything of this session not pasted."""
        hold, meta = self._paste_guard(session)
        try:
            diagnostic('paste_guard', mode=getattr(session, 'mode', None), **meta)
        except Exception:
            pass  # the journal line must never block a paste
        if self._private_transcription(session):
            kwargs['echo'] = False
        try:
            if hold:
                if getattr(session, 'held_texts', None) is None:
                    session.held_texts = []
                session.held_texts.append(text)
                joined = ''.join(session.held_texts).strip()
                result = self.replayer.type_text(joined, hold=hold, **kwargs)
            else:
                result = self.replayer.type_text(text, **kwargs)
            if getattr(session, 'benchmark_capture', None) is not None:
                import benchmark
                benchmark.event(session, 'paste', text, result, kwargs.get('html'))
            return result
        finally:
            session.last_paste_at = time.monotonic()

    def _fix_paste_window(self, session):
        """Rewrite mode pastes where the focus is at stop, fixed from then on:
        the reply field may be in another window than the selected text."""
        if session is not None and getattr(session, 'rewrite', False) and session.paste_wid is None:
            session.paste_wid = self.replayer.window_id()
            if getattr(session, 'benchmark_capture', None) is not None:
                import benchmark
                benchmark.event(session, 'check_focus', self.replayer, session.paste_wid)

    def toggle_language(self):
        """Toggle transcription language between nl and en."""
        current = self.transcription_worker.language
        new_lang = 'en' if current == 'nl' else 'nl'
        self.transcription_worker.language = new_lang
        # Old-language context would steer Whisper the wrong way after a switch
        self.transcription_worker.reset_context()
        lang_name = 'English' if new_lang == 'en' else 'Nederlands'
        print('[Language] Switched to %s (%s)' % (lang_name, new_lang))
        # Audio feedback: two quick beeps (distinct from single start/stop beep)
        self.beep("start_recording", wait=True)
        self.beep("start_recording", wait=False)

    def toggle(self):
        """Mouse thumb button (and key-combo mode): stop a running session, or
        start ordinary dictation in the configured language (-l). Never the
        language of the previous session, which a Left-Shift start leaves on
        the shared transcription worker."""
        return self._toggle()

    def _toggle(self, button=None):
        if button:
            self._gesture_at = time.monotonic()
        if self.active:
            return self.stop('mouse', button) if button else self.stop()
        if button:
            return self.start(self.args.language, button=button)
        return self.start(self.args.language)

    def _session_from_attributes(self):
        return self.Session(self.transcription_queue, self.typing_queue,
                            getattr(self, 'ledger', None), getattr(self, 'recorder', None))

    def _await_previous(self, session):
        """Block until the previous session has pasted its corrections; then
        take over the shared worker and paste target. Audio keeps queueing."""
        if session.previous is not None and not session.previous.is_set():
            t0 = time.time()
            if not session.previous.wait(session.PREVIOUS_WAIT_S):
                diagnostic('previous_session_timeout', seconds=session.PREVIOUS_WAIT_S)
            diagnostic('waited_for_previous', seconds=time.time() - t0)
        if session.language is not _UNSET:
            self.transcription_worker.language = session.language
        self.transcription_worker.reset_context()
        # Always this session's window, also when none was found: an unknown
        # target refuses the paste instead of reusing the previous session's.
        self.replayer.target_wid = session.target_wid

    def _transcription_loop(self, session=None):
        """Consumer: takes audio chunks from transcription_queue, transcribes, puts text on typing_queue.

        Chunks arrive as (audio, is_boundary) tuples. Rather than transcribing
        every short eager chunk on its own, they are held in a paste buffer and
        merged into one longer audio segment before a single transcribe+type,
        so Whisper sees more context per pass (better accuracy) and text lands
        in fewer, larger pastes. The buffer flushes when it reaches
        paste_min_s of audio, when a boundary (real >=silence_ms pause) arrives,
        or at end of stream. Nothing already typed is ever revised — the merge
        happens *before* the paste. paste_min_s=0 falls back to per-chunk.
        """
        if session is None:
            session = self._session_from_attributes()  # direct call, no start()
        else:
            self._await_previous(session)
        paste_min_samples = int(self.args.paste_min_s * StreamingRecorder.SAMPLE_RATE) if self.args.paste_min_s else 0
        pending = []
        pending_samples = 0
        range_start = 0
        ledger = session.ledger
        transcription_queue, typing_queue = session.transcription_queue, session.typing_queue
        start_language = getattr(self.transcription_worker, 'language', None)
        benchmark_pending = (getattr(session, 'chat_pending', None)
                             if getattr(session, 'benchmark_capture', None) is not None else None)

        def flush():
            nonlocal pending, pending_samples
            if not pending:
                return
            merged = np.concatenate(pending) if len(pending) > 1 else pending[0]
            n_parts = len(pending)
            pending = []
            pending_samples = 0
            entry = None
            entry_start = range_start
            if ledger:
                covered = ledger.entries[-1]['end'] if ledger.entries else 0
                if entry_start > covered:
                    ledger.outcome(covered, entry_start, error='queue_gap')
                elif entry_start < covered:
                    ledger.incident('queue_overlap', start=entry_start, covered=covered)
                    merged = merged[covered-entry_start:]
                    entry_start = covered
                    if not len(merged):
                        return
            try:
                chat_pending = getattr(session, 'chat_pending', None)
                if chat_pending is not None:
                    from chat_context import VERSION
                    session.chat_pending = None  # never apply a late result on the second chunk
                    lookup = (chat_pending.take() if self.transcription_worker.language == start_language
                              else chat_pending.skip('language_changed'))
                    reason = lookup.reason
                    seeded = False
                    if lookup.keywords:
                        seeded = self.transcription_worker.seed_chat_context(lookup, session.chat_budget)
                        if not seeded:
                            reason = 'rolling_or_tokenizer_unavailable'
                    session.chat_lookup = dict(source=lookup.source, version=VERSION, reason=reason,
                                               keywords=len(lookup.keywords), ms=lookup.ms)
                    diagnostic('chat_context_lookup', **session.chat_lookup)
                    if getattr(session, 'benchmark_capture', None) is not None:
                        import benchmark
                        benchmark.event(session, 'chat_lookup', lookup, reason, session.chat_budget, seeded)
                t0 = time.time()
                capture = getattr(session, 'benchmark_capture', None)
                worker = self.transcription_worker
                if capture is not None and not capture.excluded:
                    import benchmark
                    text = worker.transcribe_chunk(merged, on_decode=lambda *args: benchmark.event(
                        session, 'decode', entry_start, len(merged), *args))
                else:
                    text = worker.transcribe_chunk(merged)
                raw = getattr(self.transcription_worker, 'last_raw', text)
                audio = audio_stats(merged)
                # Phrase filtering is opt-in for ordinary output, as before;
                # recovery always rejects captions (also in clean_correction).
                discard = transcript_discard_reason(
                    text, audio, drop_phrases=getattr(
                        self.transcription_worker, 'filter_hallucinations', True))
                if discard:
                    # No 150 ms of speech energy in the whole range, and either
                    # the text is already suspect (too few words for the audio)
                    # or not one sample came near speech level: whatever Whisper
                    # made of it is not Mark's voice. Never paste it, and keep it
                    # out of the next decode's prompt. Quiet but plausible short
                    # text (peak above the floor) is still pasted.
                    if self._private_transcription(session):
                        print('[filter] Dropped text on silent audio')
                    else:
                        print('[filter] Dropped text on silent audio: %r (%s)' % (text.strip(), audio))
                    raw, text = raw or text, ''
                    reset = getattr(self.transcription_worker, 'reset_context', None)
                    if reset:
                        reset()
                if ledger:
                    entry = ledger.outcome(entry_start, entry_start + len(merged), text, raw,
                                           audio=audio, discard_reason=discard)
                elapsed = time.time() - t0
                audio_dur = len(merged) / StreamingRecorder.SAMPLE_RATE
                if getattr(session, 'benchmark_capture', None) is not None:
                    import benchmark
                    benchmark.event(session, 'chunk', entry_start, len(merged), self.transcription_worker,
                                    raw, text, elapsed)
                print('[transcribe] %.1fs audio (%d part%s) -> %.1fs processing%s'
                      % (audio_dur, n_parts, '' if n_parts == 1 else 's', elapsed,
                         '' if self._private_transcription(session) else ': "%s"' % text.strip()))
                if text.strip():
                    typing_queue.put((text, entry) if ledger else text)
            except Exception as e:
                print('[transcribe] Error: %s' % (type(e).__name__ if self._private_transcription(session) else e))
                if ledger and entry is None:
                    ledger.outcome(entry_start, entry_start + len(merged), error=str(e))

        while True:
            item = transcription_queue.get()
            if item is None:
                # Sentinel: end of stream — paste whatever is still buffered.
                flush()
                if getattr(session, 'benchmark_capture', None) is not None:
                    import benchmark
                    chat_pending = getattr(session, 'chat_pending', None)
                    if chat_pending is not None:
                        lookup = chat_pending.take()
                        session.chat_pending = None
                        benchmark.event(session, 'chat_lookup', lookup, 'no_normal_decode', session.chat_budget, False)
                    if benchmark_pending is not None:
                        benchmark.event(session, 'chat_completion', benchmark_pending.completed())
                    benchmark.event(session, 'snapshot', session, self.transcription_worker)
                typing_queue.put(None)
                break

            chunk, is_boundary = item[:2]
            if pending and len(item) > 2 and item[2] != range_start + pending_samples:
                flush()  # Never hide an internal queue gap inside one merged range.
            if not pending:
                range_start = item[2] if len(item) > 2 else 0
            pending.append(chunk)
            pending_samples += len(chunk)

            if paste_min_samples == 0 or is_boundary or pending_samples >= paste_min_samples:
                flush()

    def _typing_loop(self, session=None):
        """Consumer: takes text from typing_queue and types it."""
        if session is None:
            session = self._session_from_attributes()
        try:
            if getattr(session, 'rewrite', False):
                self._rewrite_session(session)
            else:
                self._typing_session(session)
        except Exception:
            capture = getattr(session, 'benchmark_capture', None)
            if capture is not None:
                capture.excluded = True
            raise
        finally:
            # Never leave a stale "afronden" behind after an unexpected error.
            if not getattr(session, 'status_final', True) and getattr(self, 'status', None) is not None \
                    and session is getattr(self, 'session', None):
                self.status.clear()
                self._dictation_box_until = 0.0
                self._box_writes = getattr(self, '_box_writes', 0) + 1
            capture = getattr(session, 'benchmark_capture', None)
            if capture is not None and not capture.deferred:
                import benchmark
                benchmark.event(session, 'finish', session, session.context)
            # Context is reply material for this one session only.
            session.context = None
            # Release the next session even if this one failed.
            session.done.set()

    def _rewrite_session(self, session):
        """Rewrite mode: hold every range, run the ordinary stop check with
        recovered text in place, keep the raw text in CopyQ, rewrite once,
        paste once. Any rewrite failure pastes the raw text."""
        ledger = session.ledger
        status = []
        while True:
            item = session.typing_queue.get()
            if item is None:
                break
            entry = None
            if isinstance(item, tuple):
                item, entry = item
            session.held.append(item)
            if entry is not None:
                ledger.delivered(entry, dict(ok=True, path=HELD_FOR_REWRITE))
        try:
            if ledger:
                def deliver(line):
                    status.append(line)  # only the check line arrives here (inline)
                    return dict(ok=True, path=HELD_FOR_REWRITE)
                try:
                    self._stop_check(ledger, deliver, inline=True)
                except Exception as exc:
                    ledger.incident('stop_check_failed', error=str(exc))
                finally:
                    ledger.frames.clear()
                    if session.recorder is not None:
                        session.recorder._raw_frames.clear()
                raw = ledger.ordered_text()
            else:
                raw = re.sub(r'\s+', ' ', ' '.join(t.strip() for t in session.held)).strip()
            self._deliver_rewrite(session, raw, status)
        finally:
            session.held = []
            if getattr(self, 'session', None) in (None, session):
                self.active = False
            print('Session ended.')

    def _deliver_rewrite(self, session, raw, status):
        capture = getattr(session, 'benchmark_capture', None)
        if capture is not None:
            capture.meta['llm_input'] = raw
        if not raw:
            diagnostic('rewrite_skipped', reason='no_text')
            self._status(session, 'mic_silent' if getattr(session, 'mic_silent', False) else 'nothing',
                         final=True)
            return
        if getattr(session, 'research', False):
            self._start_research(session, raw)
            return
        self._status(session, 'rewriting')
        # Raw text first into CopyQ history, so it survives any later failure.
        history = self.replayer.add_to_history(raw)
        diagnostic('rewrite_raw_saved', copyq_add=history)
        output = getattr(session, 'output_language', session.language)
        spoken = getattr(self.transcription_worker, 'language', None)
        result = rewrite.rewrite(raw, None if output is _UNSET else output,
                                 session.context, getattr(self, 'rewrite_config', None),
                                 getattr(self, 'rewrite_reason', None),
                                 spoken=spoken if isinstance(spoken, str) else None,
                                 rich=not getattr(session, 'terminal_mode', False))
        if capture is not None:
            capture.meta['rewrite'] = dict(ok=result.ok, model=(getattr(result, 'meta', None) or {}).get('model'),
                                           answer=getattr(result, 'answer', None), text=result.text)
        text = result.text
        if status:
            text = text + '\n\n' + '\n'.join(status)
        wid = session.paste_wid or session.target_wid
        if wid is not None:
            self.replayer.target_wid = wid
        try:
            html = result.html if result.ok else None
            if html and status:
                import rich_text
                html += rich_text.literal_paragraphs('\n'.join(status))
            delivery = self._paste(
                session, text, echo=False, rewrite_mode=True, html=html,
                terminal_mode=getattr(session, 'terminal_mode', False))
        except Exception as exc:
            delivery = dict(ok=False, path='exception', error=type(exc).__name__)
        diagnostic('rewrite_delivery', rewritten=result.ok,
                   paste_window='stop' if session.paste_wid else 'start',
                   **{k: v for k, v in (delivery or {}).items() if k != 'text'})
        # Held text (input after stop) is safe in CopyQ, but not pasted.
        landed = bool((delivery or {}).get('ok')) and not (delivery or {}).get('held')
        self.beep('rewrite_done' if result.ok and landed else 'rewrite_failed', wait=False)
        self._status(session, 'pasted' if result.ok and landed else
                     'raw_pasted' if landed else 'paste_refused', final=True)
        self._log_rewrite(session, raw, result, delivery, None if output is _UNSET else output)

    def _log_rewrite(self, session, raw, result, delivery, language):
        """Queue one LLM-log row after the paste; never blocks, never raises."""
        log = getattr(self, 'llm_log', None)
        meta = getattr(result, 'meta', None)
        if log is None or not meta:
            return  # log off, or no call was attempted (not configured)
        try:
            window_class = getattr(self.replayer, 'last_window_class', '')
            status = 'ok' if result.ok else 'timeout' if result.reason == 'timeout' else 'failed'
            log.record(kind='rewrite', mode='regel' if getattr(session, 'terminal_mode', False) else 'opmaak',
                       language=language or meta.get('language'), model=meta.get('model'),
                       provider=meta.get('provider'), system_prompt=getattr(result, 'system_prompt', None),
                       seconds=meta.get('seconds'), call=getattr(result, 'call', None),
                       status=status, reason=None if result.ok else result.reason,
                       delivered='pasted' if (delivery or {}).get('ok') and not (delivery or {}).get('held')
                       else 'clipboard' if (delivery or {}).get('held') else 'none',
                       context=session.context, input=raw, output=getattr(result, 'answer', None),
                       window_class=window_class if isinstance(window_class, str) else '',
                       password_field=bool(getattr(session, 'context_secret', False)))
        except Exception as exc:
            diagnostic('llm_log_dropped', reason='hook_error', error=type(exc).__name__)

    # --- research mode (AltGr + double tap; research.py) -------------------
    # Longest wait, after a session ends, for a running dictation to finish
    # before the result is delivered; then it goes to the clipboard instead.
    RESEARCH_SETTLE_S = 120.0
    RESEARCH_TICK_S = 1.0

    def _start_research(self, session, raw):
        """Hand the dictation to a background Pi session and return at once.

        The session's done flag is set by the caller right after this returns,
        so ordinary dictation never waits for research."""
        import types
        import research  # local: tests load App without module imports
        history = self.replayer.add_to_history(raw)
        diagnostic('research_raw_saved', copyq_add=history)
        session.status_final = True
        if session is getattr(self, 'session', None):
            self._dictation_box_until = 0.0
        output = getattr(session, 'output_language', session.language)
        language = None if output is _UNSET else output
        job = types.SimpleNamespace(
            started=time.monotonic(), phase='researching', step='starting', steps=0,
            paste_wid=session.paste_wid or session.target_wid,
            context=session.context,   # session.context is wiped when the session ends
            context_secret=bool(getattr(session, 'context_secret', False)),
            language=language, raw=raw, run=None, shown=None, writes=None,
            form=research.result_form(raw, session.context))
        capture = getattr(session, 'benchmark_capture', None)
        if capture is not None:
            capture.deferred = True
            job.benchmark_capture = capture
            job.benchmark_session = session
        self._research_job = job
        runner = getattr(self, 'research_runner', None)

        def on_progress(step, steps):
            job.step, job.steps = step, steps

        def on_finish(outcome):
            try:
                self._research_finished(job, outcome)
            finally:
                if capture is not None:
                    capture.frames = ()
                    job.benchmark_session = job.benchmark_capture = None

        try:
            prompt = research.build_prompt(raw, job.context, language, getattr(self, 'rewrite_config', None))
            run = runner.start(prompt, on_progress, on_finish) \
                if runner is not None else None
        except Exception as exc:
            diagnostic('research_start_failed', error=type(exc).__name__)
            run = None
            busy = False
        else:
            busy = runner is not None and run is None
        if run is None:
            if capture is not None:
                capture.deferred = False
                job.benchmark_session = job.benchmark_capture = None
            job.phase, job.step = 'failed', 'busy' if busy else 'start_failed'
            job.context = None
            self.beep('rewrite_failed', wait=False)
            diagnostic('research_finished', status='failed', reason=job.step, delivered='none')
        else:
            job.run = run
        self._research_ticker(job)

    def _research_ticker(self, job):
        """Keep the research box on screen whenever the dictation does not need it."""
        if getattr(self, 'status', None) is None:
            return   # X11 or box off: tones and the journal only
        def loop():
            while getattr(self, '_research_job', None) is job:
                final = job.phase != 'researching'
                if self._research_show(job) and final:
                    return
                time.sleep(self.RESEARCH_TICK_S)
        threading.Thread(target=loop, daemon=True, name='research-status').start()

    def _research_show(self, job):
        """Send the research state when the box is free and it changed. True once shown."""
        box = getattr(self, 'status', None)
        if box is None or getattr(self, 'active', False) \
                or time.monotonic() < getattr(self, '_dictation_box_until', 0.0):
            return False
        state = (job.phase, job.step, job.steps)
        writes = getattr(self, '_box_writes', 0)
        if state == job.shown and writes == job.writes:
            return True
        try:
            box.research(job.phase, job.step, int(time.monotonic() - job.started), job.steps)
        except Exception as exc:
            diagnostic('status_box', sent=False, error=type(exc).__name__)
            return False
        job.shown, job.writes = state, writes
        return True

    def _research_settle(self):
        """Wait (bounded) until no dictation records or is being delivered."""
        deadline = time.monotonic() + self.RESEARCH_SETTLE_S
        while time.monotonic() < deadline:
            current = getattr(self, 'session', None)
            if not getattr(self, 'active', False) and (current is None or current.done.is_set()):
                return True
            time.sleep(0.2)
        return False

    def _research_finished(self, job, outcome):
        """Runs on the session's reader thread. Paste only into the unchanged window."""
        import research
        import rich_text
        delivered, step, phase = 'none', outcome.reason or outcome.status, 'failed'
        delivery = {}
        text = outcome.text if isinstance(outcome.text, str) and outcome.text.strip() else None
        if outcome.status in ('done', 'question') and text:
            # A reply is composed like a rich rewrite (greeting, body, closing,
            # signature); other results are the text as limited Markdown.
            signature = getattr(getattr(self, 'rewrite_config', None), 'signature', '') or ''
            try:
                plain, html = research.render_result(outcome, getattr(job, 'form', research.FORM_SHORT),
                                                     job.language, signature, job.raw or '')
            except Exception:
                plain, html = text, None
            settled = self._research_settle()
            with self._paste_lock:
                focus = self.replayer.window_id()
                if outcome.status == 'done' and settled and job.paste_wid and focus == job.paste_wid:
                    self._research_paste_guard(job)
                    previous = self.replayer.target_wid
                    self.replayer.target_wid = job.paste_wid
                    try:
                        delivery = self.replayer.type_text(plain, echo=False, rewrite_mode=True, html=html) or {}
                    except Exception as exc:
                        delivery = dict(ok=False, path='exception', error=type(exc).__name__)
                    finally:
                        self.replayer.target_wid = previous
                    if delivery.get('ok'):
                        delivered, phase, step = 'pasted', 'done', ''
                    else:
                        # type_text put the text on the clipboard before it refused the paste.
                        delivered, phase, step = 'clipboard', 'clipboard', 'paste_refused'
                        clip_ok = delivery.get('copyq_copy') == 0 or delivery.get('xclip') == 0
                        if not clip_ok:
                            clip = self.replayer._set_clipboard(rich_text.single_line(plain), html) or {}
                            clip_ok = bool(clip.get('ok'))
                else:
                    delivery = self.replayer._set_clipboard(rich_text.single_line(plain), html) or {}
                    clip_ok = bool(delivery.get('ok'))
                    delivered, phase = 'clipboard', 'clipboard'
                    step = 'question' if outcome.status == 'question' else \
                        'focus_changed' if settled else 'dictation_busy'
                if phase == 'clipboard' and not clip_ok:
                    delivered, phase, step = 'none', 'failed', 'clipboard_failed'
        elif text:
            # no_result with an explanation: keep it findable in CopyQ only.
            self.replayer.add_to_history(text)
        job.phase, job.step = phase, (step or '')[:40] if phase != 'done' else ''
        if outcome.status == 'no_result' and not outcome.reason:
            job.step = 'no_result'
        self.beep('rewrite_done' if phase in ('done', 'clipboard') else 'rewrite_failed', wait=False)
        diagnostic('research_finished', status=outcome.status, reason=outcome.reason, delivered=delivered,
                   form=getattr(job, 'form', None), email=outcome.email is True, box=job.phase, box_step=job.step, steps=outcome.steps, seconds=outcome.seconds,
                   blocked=len(outcome.blocked), blocked_tools=sorted(set(outcome.blocked)),
                   session_id=outcome.session_id, cost=outcome.cost, returncode=outcome.returncode,
                   **{k: v for k, v in delivery.items()
                      if k in ('path', 'paste', 'focus_ok', 'ownership', 'app', 'refocused')})
        self._log_research(job, outcome, delivered)
        capture = getattr(job, 'benchmark_capture', None)
        if capture is not None:
            import benchmark
            capture.meta['research'] = dict(status=outcome.status, delivered=delivered, text=outcome.text,
                                            model=getattr(getattr(self, 'research_config', None), 'model', None))
            if delivered == 'pasted':
                benchmark.event(job, 'paste', plain, delivery, html)
            benchmark.event(job, 'finish', job.benchmark_session, job.context)
        job.context = job.raw = None

    def _research_paste_guard(self, job):
        """Journal-only paste guard for a research result. Never holds: the
        unchanged-focus check decides, and input during a minutes-long run is
        normal. Metadata only, never text or keys. Never raises."""
        meta = dict(mode='research', guard='journal')
        try:
            meta['since_start_s'] = round(time.monotonic() - job.started, 1)
            trace = getattr(self, 'input_trace', None)
            snap = trace.snapshot() if trace is not None else None
            if snap is None or not snap.keys_known:
                meta['guard'] = 'unknown'
            else:
                meta['input_since_start'] = selection_release.input_since(snap, job.started)
        except Exception as exc:
            meta.update(guard='error', error=type(exc).__name__)
        try:
            diagnostic('paste_guard', **meta)
        except Exception:
            pass

    def _log_research(self, job, outcome, delivered):
        """One llm_content row (no llm_call row: Pi keeps the session itself)."""
        log = getattr(self, 'llm_log', None)
        if log is None:
            return
        status = {'done': 'ok', 'question': 'ok'}.get(outcome.status, outcome.status)
        try:
            log.record(kind='research', mode='research', language=job.language,
                       model=getattr(getattr(self, 'research_config', None), 'model', None),
                       seconds=outcome.seconds, status=status,
                       reason=outcome.reason or ('question' if outcome.status == 'question' else None),
                       delivered=delivered, context=job.context, input=job.raw, output=outcome.text,
                       pi_session_id=outcome.session_id, pi_session_file=outcome.session_file,
                       password_field=job.context_secret)
        except Exception as exc:
            diagnostic('llm_log_dropped', reason='hook_error', error=type(exc).__name__)

    def _research_cancel(self, reason):
        """Cancel the running research session (never a kill by pattern)."""
        runner = getattr(self, 'research_runner', None)
        cancelled = bool(runner is not None and runner.cancel(reason))
        diagnostic('research_cancel', reason=reason, signalled=cancelled)
        if cancelled:
            job = getattr(self, '_research_job', None)
            if job is not None and job.phase == 'researching':
                job.step = 'cancelling'
        return cancelled

    def _research_escape(self):
        """Escape (key listener thread): cancel only while a session runs; cheap otherwise."""
        runner = getattr(self, 'research_runner', None)
        if runner is not None and runner.busy:
            self._research_cancel('escape')

    def _typing_session(self, session):
        first_chunk = True
        ledger = session.ledger
        while True:
            text = session.typing_queue.get()
            if text is None:
                # Sentinel: end of stream (beep already played in stop())
                if ledger:
                    try:
                        # Corrections take the ordinary chunk path: clipboard plus
                        # paste into the start window, after the text pasted so far.
                        def deliver(correction):
                            nonlocal first_chunk
                            prefix = '' if first_chunk else ' '
                            first_chunk = False
                            if getattr(session, 'terminal_mode', False):
                                result = self._paste(session, prefix + correction, terminal_mode=True)
                            else:
                                result = self._paste(session, prefix + correction)
                            self._count_paste(session, result)
                            return result
                        self._stop_check(ledger, deliver)
                    except Exception as exc:
                        ledger.incident('stop_check_failed', error=str(exc))
                    finally:
                        ledger.frames.clear()
                        if session.recorder is not None:
                            session.recorder._raw_frames.clear()
                # Only a session that ended without stop() (e.g. capture error)
                # still holds `active`; never clear a newer session's flag.
                if getattr(self, 'session', None) in (None, session):
                    self.active = False
                self._status_end(session)
                print('Session ended.')
                break

            entry = None
            if isinstance(text, tuple):
                text, entry = text
            # Strip leading space from first chunk only
            if first_chunk:
                if text.startswith(' '):
                    text = text[1:]
                first_chunk = False
            else:
                # Add space between chunks if the text doesn't start with punctuation
                if text and text[0] not in ' .,;:!?\'")-]}>':
                    text = ' ' + text

            try:
                result = (self._paste(session, text, terminal_mode=True)
                          if getattr(session, 'terminal_mode', False) else self._paste(session, text))
            except Exception as exc:
                result = dict(ok=False, path='exception', error=str(exc))
            self._count_paste(session, result)
            if entry is not None:
                ledger.delivered(entry, result)

    @staticmethod
    def _count_paste(session, result):
        """Counts for the status box only: pasted or refused, never the text."""
        if result is None:
            return
        if result.get('ok') and not result.get('held'):
            session.pasted = getattr(session, 'pasted', 0) + 1
        else:
            session.paste_failed = getattr(session, 'paste_failed', 0) + 1

    def run(self):
        def normalize_key_names(keyseqs, parse=False):
            k = keyseqs.replace('<win>', '<cmd>').replace('<win_r>', '<cmd_r>').replace('<win_l>', '<cmd_l>').replace('<super>', '<cmd>').replace('<super_r>', '<cmd_r>').replace('<super_l>', '<cmd_l>')
            if parse:
                k = keyboard.HotKey.parse(k)[0]
            print('Using key:', k)
            return k

        auto_stop_info = ', auto-stop after %ds silence' % self.args.auto_stop_silence if self.args.auto_stop_silence else ', no auto-stop'
        lang_info = self.args.language or 'auto-detect'
        eager_info = (', eager flush %g-%gs at quietest point (p<=%.2f)' % (self.args.min_chunk_s, self.args.max_chunk_s, self.args.eager_prob)
                      if self.args.min_chunk_s else ', no eager flush')
        context_info = (', rolling context %d chars' % self.args.context_chars
                        if self.args.context_chars else ', no rolling context')
        paste_info = (', merge-paste >=%gs' % self.args.paste_min_s
                      if self.args.paste_min_s else ', paste per chunk')
        print('Streaming dictation mode (chunk silence: %dms%s%s%s%s, language: %s)' % (self.args.silence_ms, eager_info, paste_info, context_info, auto_stop_info, lang_info))

        if (platform.system() != 'Windows' and not self.args.key_combo) or self.args.double_key:
            key = self.args.double_key or (platform.system() == 'Linux' and '<ctrl_r>') or '<cmd_r>'
            keylistener = MultiTapKeyListener(
                self.start, self.stop,
                key=normalize_key_names(key, parse=True),
                default_language=self.args.language,
                shift_language=self.args.shift_language,
            )
            self.input_trace = selection_release.InputTrace(focus=self._focus_reader())
            keylistener.trace = self.input_trace
            # X11: the listener hears our own XTest Ctrl+V; never count it as typing.
            self.replayer.inject_hook = self.input_trace.injecting
            self.key_listener = keylistener
            config = getattr(self, 'research_config', None)
            if config is not None and config.escape_cancels:
                keylistener.escape_callback = self._research_escape
            self.input_trace.set_known(keys=True)
            self._start_input_mouse_listener()
            print("Double tap %s to start/stop (language: %s). Hold Left-Shift + double tap to dictate in %s."
                  " Add Left-Alt for rewrite mode." % (key, self.args.language or 'auto-detect', self.args.shift_language))
        else:
            key = self.args.key_combo or '<win>+z'
            keylistener = KeyListener(self.toggle, normalize_key_names(key))
            print("Press ", key, " to start/stop recording.")

        toggler = MouseToggleListener(
            lambda: self._toggle(getattr(toggler, 'last_button', None) or 'unknown'),
            (self.args.mouse_buttons or '').split(','))
        self.mouse_listener = toggler.start()

        keylistener.run()

    def _start_input_mouse_listener(self):
        """Always-on record of mouse presses for selection_release (no positions kept).

        Separate from the thumb-button toggle, which only runs when buttons are
        configured. Without it a click is unknown and no selection is released.
        """
        trace = self.input_trace

        def on_click(x, y, button, pressed):
            if pressed:
                trace.mouse_press()
        try:
            if WAYLAND:
                # The evdev hub reads every button device, touchpads included.
                MouseToggleListener.add_press_callback(on_click)
            else:
                listener = mouse.Listener(on_click=on_click)
                listener.daemon = True
                listener.start()
            trace.set_known(mouse=True)
        except Exception as exc:
            diagnostic('selection_release_mouse_unavailable', error=type(exc).__name__)


if WAYLAND:
    from wayland_io import bind
    KeyboardReplayer, MultiTapKeyListener, MouseToggleListener = bind(
        KeyboardReplayer, MultiTapKeyListener, MouseToggleListener)


def warn_if_wayland():
    """Report the experimental Wayland backend."""
    if WAYLAND:
        print('Wayland: GNOME Dictation Helper + evdev; selection age, release, badge and status box via the helper.')


if __name__ == "__main__":
    warn_if_wayland()
    args = parse_args()
    apply_settings(args.settings)
    settings.report(args.settings, diagnostic)
    if args.batch_mode:
        print('Using batch mode (original behaviour)')
        BatchApp(args).run()
    else:
        App(args).run()
