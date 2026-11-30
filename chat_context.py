"""Source-independent ephemeral context extraction and Whisper prompt window."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
import re
from threading import Lock, Thread
from time import monotonic
from typing import Callable

from llm_log import filter_secrets

# WFL can take hundreds of milliseconds before sending headers. The first
# decode still samples once without waiting, regardless of this deadline.
LOOKUP_S = 0.8
MAX_ANSWER_CHARS = 32_000
MAX_TERMS = 32
MAX_TERM_CHARS = 120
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
# Skip Markdown prefixes only at a structural start, not in inline prose.
KEYWORD_PROSE_START = re.compile(
    r'''(?:\A|[\r\n|]|[.!?…:][*_`"”’)\]]*\s)'''
    r'''(?:[^\S\r\n]|[#>*_`"“‘(\[]|(?:[-+]|\d+[.)])(?=[^\S\r\n]))*'''
)


def extract_keywords(answer: str, *, supplied: bool = False) -> tuple[tuple[str, ...], str]:
    if not answer or len(answer) > MAX_ANSWER_CHARS:
        return (), 'empty_or_oversize'
    if filter_secrets(answer)[1]:
        return (), 'secret'
    prose = NETWORK_OR_PATH.sub(' ', FENCE.sub(' ', answer))
    prose_starts = set() if supplied else {m.end() for m in KEYWORD_PROSE_START.finditer(prose)}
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
        elif len(word) >= 3 and word[0].isupper() and match.start() not in prose_starts:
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
class ContextInput:
    """Validated source observation. The common pipeline still filters its content."""
    text: str | None = None
    keywords: tuple[str, ...] | None = None
    selection: str | tuple[str, ...] | None = None  # source already checked freshness
    observation: dict | None = None  # opt-in validated wire snapshot for the benchmark


class SourceIssue(Enum):
    TIMEOUT = 'timeout'
    UNAVAILABLE = 'source_unavailable'
    STALE = 'stale_snapshot'
    NO_FOCUSED_CHAT = 'no_focused_chat'
    NOT_DASHBOARD = 'not_dashboard_surface'
    INVALID = 'bad_payload'


class SourceFailure(Exception):
    def __init__(self, issue: SourceIssue):
        super().__init__(issue.value)
        self.issue = issue


@dataclass(frozen=True)
class ContextSource:
    """Static source name for telemetry and one bounded local read.

    Source owns focus, permissions, freshness and its I/O deadline. Return one
    representation, or None if no context is proven. Never return stale input.
    """
    name: str
    read: Callable[[float], ContextInput | None]


@dataclass(frozen=True, repr=False)
class Lookup:
    reason: str
    keywords: tuple[str, ...] = ()
    ms: float = 0.0
    source: str = 'unknown'
    observation: dict | None = None


def _extract_input(text, terms) -> tuple[tuple[str, ...], str]:
    if isinstance(text, str) and len(text) <= MAX_ANSWER_CHARS and terms is None:
        return extract_keywords(text)
    if (text is None and isinstance(terms, tuple) and len(terms) <= MAX_TERMS
            and all(isinstance(term, str) and 1 <= len(term) <= MAX_TERM_CHARS for term in terms)):
        return extract_keywords(' '.join(terms), supplied=True)
    return (), 'bad_payload'


def capture(source: ContextSource, deadline: float) -> Lookup:
    if monotonic() >= deadline:
        return Lookup('timeout', source=source.name)
    try:
        sample = source.read(deadline)
    except SourceFailure as exc:
        return Lookup(exc.issue.value, source=source.name)
    if monotonic() >= deadline:
        return Lookup('timeout', source=source.name)
    if sample is None:
        return Lookup('no_context', source=source.name)
    if not isinstance(sample, ContextInput):
        return Lookup('bad_payload', source=source.name)
    words, reason = _extract_input(sample.text, sample.keywords)
    if reason in ('bad_payload', 'secret'):
        return Lookup(reason, source=source.name)
    if sample.selection is not None:
        selected, selection_reason = (_extract_input(sample.selection, None)
                                      if isinstance(sample.selection, str) else _extract_input(None, sample.selection))
        if selection_reason in ('bad_payload', 'secret'):
            return Lookup(selection_reason, source=source.name)
        # The window tries these first, even when the reply contains the same term.
        selected_keys = {word.casefold() for word in selected}
        words = selected + tuple(word for word in words if word.casefold() not in selected_keys)
    return Lookup('ready' if words else reason, words, source=source.name,
                  observation=sample.observation)


# Shared across sessions: a broken future provider cannot accumulate readers.
_IN_FLIGHT = Lock()


class Pending:
    def __init__(self, source: ContextSource, *, on_timeout: Callable[[float], None] | None = None):
        self._started = monotonic()
        self.deadline = self._started + LOOKUP_S
        self.source = source.name
        self._result = None
        if not _IN_FLIGHT.acquire(blocking=False):
            self._result = self.skip('lookup_busy')
            return

        def run():
            try:
                result = capture(source, self.deadline)
            except Exception:
                result = self.skip('lookup_error')  # no exception text from I/O or replies
            try:
                finished = monotonic()
                ms = self._elapsed_ms(finished)
                self._result = (replace(result, ms=ms) if finished < self.deadline
                                else self.skip('timeout', ms=ms))
                if self._result.reason == 'timeout' and on_timeout is not None:
                    on_timeout(ms)
            finally:
                _IN_FLIGHT.release()

        try:
            Thread(target=run, daemon=True).start()
        except Exception:
            _IN_FLIGHT.release()
            self._result = self.skip('lookup_error')

    def skip(self, reason: str, *, ms: float = 0.0) -> Lookup:
        return Lookup(reason, ms=ms, source=self.source)

    def _elapsed_ms(self, now: float) -> float:
        return round((now - self._started) * 1000, 3)

    def completed(self) -> Lookup | None:
        """Read the final outcome, if published, for benchmark capture only."""
        return self._result

    def take(self) -> Lookup:
        """One read at the first normal decode; never wait or apply a late result."""
        result = self._result
        if result is not None:
            return result
        now = monotonic()
        reason = 'timeout' if now >= self.deadline else 'first_chunk_before_lookup'
        return self.skip(reason, ms=self._elapsed_ms(now))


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
