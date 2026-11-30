"""Ephemeral ASR bias from the WFL focused-chat snapshot (no session lookup)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import re
import subprocess
from threading import Lock, Thread
from time import monotonic, time_ns
from typing import Callable

from llm_log import filter_secrets

APP_ID = 'chrome-cgblkoehdlkipfpmndielbgnchanlhop-default'
SOURCE = 'wfl_focused_chat'
ENDPOINT = 'http://127.0.0.1:18100/api/dictation/chat-context'
LOOKUP_S = 0.05
FRESH_MS = 1000
MAX_BODY_BYTES = 192_000
MAX_ANSWER_CHARS = 32_000
MAX_TERMS = 32
MAX_TOKENS = 200
VERSION = 1
STOP = frozenset('''aan af al alles als altijd andere antwoord are been before beide bij but can could
    daar dan dat de deze die dit doen door een eens eigen elk en er even for from gaarne gaan had has
    gebruikt have hebben hebt heel het hier hoe hun i ik in into is it its ja je jij jouw kan kun kunnen laat
    later laatste meer met might mijn moet moeten naar naast niet niets no nog now of om omdat on
    ons onze ook op or ought out over per reeds said shall should since some staan such than that
    the their them then there these they this those through tijdens to toen tot tussen u uit up uw
    van veel verder via voor volgens waar waarom was wat we wanneer were welke wel which while who
    will with without worden would you your zelf zeer zij zijn zodat zou zullen'''.split())
FENCE = re.compile(r'(?ms)^ {0,3}(?P<f>`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=f)[`~]*[ \t]*$|\Z)')
CHUNKS = re.compile(r"[^\W_][\w’'-]*(?:[.,:/@\\#?%+][\w’'-]+)*", re.UNICODE)
NETWORK_OR_PATH = re.compile(r'(?i)\b[a-z][a-z0-9+.-]*://\S+|(?:^|(?<=\s)|(?<=[`(\["\']))(?:[~.]?/|\\)\S+|(?:[\w.-]+/)+[^\s`]+')
HEX = re.compile(r'[0-9a-f]{7,}', re.I)
UUID = re.compile(r'[0-9a-f-]{20,}', re.I)
DECIMAL = re.compile(r'\d{1,8}(?:[.,]\d{1,8}){0,3}')
SENTENCE_BREAK = re.compile(r'(?<=[.!?…])\s+|\n+')


def extract_keywords(answer: str, *, supplied: bool = False) -> tuple[tuple[str, ...], str]:
    if not answer or len(answer) > MAX_ANSWER_CHARS:
        return (), 'empty_or_oversize'
    if filter_secrets(answer)[1]:
        return (), 'secret'
    prose = NETWORK_OR_PATH.sub(' ', FENCE.sub(' ', answer))
    seen: dict[str, tuple[int, int, str]] = {}
    counts: Counter[str] = Counter()
    for match in CHUNKS.finditer(prose):
        word = match[0]
        key = word.casefold()
        if len(word) > 30 or key in STOP or HEX.fullmatch(word) or UUID.fullmatch(word):
            continue
        if DECIMAL.fullmatch(word):
            rank = 2
        elif any(ch in word for ch in './:@\\#?%+'):
            continue  # links, filenames, email etc., not fragments of them
        elif len(word) >= 2 and (word.isupper() or any(ch.isupper() or ch.isdigit() for ch in word[1:])):
            rank = 4
        elif len(word) >= 3 and word[0].isupper():
            rank = 3
        elif len(word) >= (2 if supplied else 6):
            rank = 1
        else:
            continue
        counts[key] += 1
        candidate = (rank, match.start(), word)
        seen[key] = max(seen.get(key, candidate), candidate)
    terms = sorted(seen, key=lambda key: (-seen[key][0], -min(counts[key], 3), -seen[key][1]))
    keywords = tuple(seen[key][2] for key in terms[:MAX_TERMS])
    return keywords, 'ready' if keywords else 'no_keywords'


@dataclass(frozen=True, repr=False)
class Lookup:
    reason: str
    keywords: tuple[str, ...] = ()
    ms: float = 0.0


class SourceFailure(Exception):
    pass


def get_snapshot(deadline: float) -> bytes:
    """One fixed loopback GET. Ignore proxies and curlrc; never follow redirects."""
    remaining = deadline - monotonic()
    if remaining < 0.001:
        raise subprocess.TimeoutExpired('wfl_get', LOOKUP_S)
    response = subprocess.run(
        ['curl', '-q', '--silent', '--noproxy', '*', '--proto', '=http',
         '--max-time', f'{remaining:.6f}', '--max-filesize', str(MAX_BODY_BYTES),
         '--write-out', '%{http_code}', ENDPOINT],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=remaining, check=False)
    if response.returncode == 28:
        raise subprocess.TimeoutExpired('wfl_get', LOOKUP_S)
    if response.returncode or response.stdout[-3:] != b'200':
        raise SourceFailure()
    return response.stdout[:-3]


Reader = Callable[[float], bytes]


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def parse_snapshot(body: bytes, now_ms: int) -> Lookup:
    if not body or len(body) > MAX_BODY_BYTES:
        return Lookup('bad_payload')
    try:
        data = json.loads(body.decode('utf-8'), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return Lookup('bad_payload')
    if (not isinstance(data, dict) or set(data) != {'version', 'context'}
            or type(data['version']) is not int or data['version'] != VERSION):
        return Lookup('bad_payload')
    ctx = data['context']
    if ctx is None:
        return Lookup('no_focused_chat')
    if not isinstance(ctx, dict) or set(ctx) not in (
            {'focused_at', 'updated_at', 'text'}, {'focused_at', 'updated_at', 'keywords'}):
        return Lookup('bad_payload')
    focus, update = ctx['focused_at'], ctx['updated_at']
    if type(focus) is not int or type(update) is not int:
        return Lookup('bad_payload')
    if not 0 <= now_ms - focus <= FRESH_MS or not 0 <= now_ms - update <= FRESH_MS:
        return Lookup('stale_snapshot')
    if 'text' in ctx:
        if not isinstance(ctx['text'], str):
            return Lookup('bad_payload')
        words, reason = extract_keywords(ctx['text'])
    else:
        terms = ctx['keywords']
        if (not isinstance(terms, list) or len(terms) > MAX_TERMS
                or any(not isinstance(term, str) or not 1 <= len(term) <= 120 for term in terms)):
            return Lookup('bad_payload')
        words, reason = extract_keywords(' '.join(terms), supplied=True)
    return Lookup(reason, words)


def capture(reader: Reader, deadline: float) -> Lookup:
    try:
        body = reader(deadline)
    except subprocess.TimeoutExpired:
        return Lookup('timeout')
    except (SourceFailure, OSError):
        return Lookup('source_unavailable')
    if monotonic() >= deadline:
        return Lookup('timeout')
    return parse_snapshot(body, time_ns() // 1_000_000)


# Shared across sessions: a broken future provider cannot accumulate readers.
_IN_FLIGHT = Lock()


class Pending:
    def __init__(self, reader: Reader = get_snapshot):
        started = monotonic()
        self.deadline = started + LOOKUP_S
        self._result = None
        if not _IN_FLIGHT.acquire(blocking=False):
            self._result = Lookup('lookup_busy')
            return

        def run():
            try:
                result = capture(reader, self.deadline)
            except Exception:
                result = Lookup('lookup_error')  # no exception text from I/O or replies
            try:
                finished = monotonic()
                self._result = (Lookup(result.reason, result.keywords, round((finished - started) * 1000, 3))
                                if finished <= self.deadline else Lookup('timeout', ms=LOOKUP_S * 1000))
            finally:
                _IN_FLIGHT.release()

        try:
            Thread(target=run, daemon=True).start()
        except Exception:
            _IN_FLIGHT.release()
            self._result = Lookup('lookup_error')

    def take(self) -> Lookup:
        """One read at the first normal decode; never wait or apply a late result."""
        return self._result or Lookup('timeout' if monotonic() >= self.deadline else 'first_chunk_before_lookup')


class PromptWindow:
    def __init__(self, keywords: tuple[str, ...], tokenizer, budget: int):
        self.keywords = keywords
        self.tokenizer = tokenizer
        self.budget = max(1, min(MAX_TOKENS, budget))
        self.own = ''
        self.own_pressure = 0

    def count(self, text: str) -> int:
        # Same leading blank and encode options as WhisperModel.generate_segments.
        return len(self.tokenizer.encode(' ' + text.strip(), add_special_tokens=False).ids) if text else 0

    def append(self, text: str) -> None:
        if not text:
            return
        self.own_pressure = min(self.budget, self.own_pressure + self.count(text))
        # Keep the trailing sentence (or unfinished sentence) only. Keep an
        # overlong sentence bounded before the token-based trim as well.
        self.own = SENTENCE_BREAK.split((self.own + ' ' + text)[-1600:].strip())[-1]
        while self.own and self.count(self.own) > self.budget:
            self.own = self.own.partition(' ')[2].lstrip()

    def build(self) -> tuple[str | None, int, int]:
        seed_cap = max(0, self.budget - 2 * self.own_pressure)
        seed = ''
        used = 0
        for term in self.keywords if seed_cap else ():
            candidate = ', '.join(filter(None, (seed, term)))
            prompt = (candidate + '. ' + self.own).strip()
            if self.count(candidate + '.') <= seed_cap and self.count(prompt) <= self.budget:
                seed = candidate
                used += 1
        prompt = ((seed + '. ' if seed else '') + self.own).strip()
        return prompt or None, used, self.count(prompt)
