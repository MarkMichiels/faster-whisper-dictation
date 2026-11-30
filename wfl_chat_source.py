"""WFL's loopback transport and focus/freshness contract for context seeding."""
from __future__ import annotations

import json
import subprocess
from time import monotonic, time_ns

from chat_context import (ContextInput, ContextSource, MAX_TERMS, MAX_TERM_CHARS,
                          SourceFailure, SourceIssue)

DASHBOARD_ORIGIN = 'http://127.0.0.1:18100'
ENDPOINT = DASHBOARD_ORIGIN + '/api/dictation/chat-context'
FOCUSED_CHAT_FIELDS = {'surface', 'active_origin', 'focused_at', 'updated_at'}
FOCUSED_CHAT_SURFACES = ('pi_dash_app', 'chrome_tab')
FRESH_MS = 1000
MAX_BODY_BYTES = 192_000
WIRE_VERSION = 1


def get_snapshot(deadline: float) -> bytes:
    """One fixed loopback GET. Ignore proxies and curlrc; never follow redirects."""
    remaining = deadline - monotonic()
    if remaining < 0.001:
        raise SourceFailure(SourceIssue.TIMEOUT)
    try:
        response = subprocess.run(
            ['curl', '-q', '--silent', '--noproxy', '*', '--proto', '=http',
             '--max-time', f'{remaining:.6f}', '--max-filesize', str(MAX_BODY_BYTES),
             '--write-out', '%{http_code}', ENDPOINT],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=remaining, check=False)
    except subprocess.TimeoutExpired:
        raise SourceFailure(SourceIssue.TIMEOUT) from None
    except OSError:
        raise SourceFailure(SourceIssue.UNAVAILABLE) from None
    if response.returncode == 28:
        raise SourceFailure(SourceIssue.TIMEOUT)
    if response.returncode or response.stdout[-3:] != b'200':
        raise SourceFailure(SourceIssue.UNAVAILABLE)
    return response.stdout[:-3]


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def parse_snapshot(body: bytes, now_ms: int) -> ContextInput:
    if not body or len(body) > MAX_BODY_BYTES:
        raise SourceFailure(SourceIssue.INVALID)
    try:
        data = json.loads(body.decode('utf-8'), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise SourceFailure(SourceIssue.INVALID) from None
    if (not isinstance(data, dict) or set(data) != {'version', 'context'}
            or type(data['version']) is not int or data['version'] != WIRE_VERSION):
        raise SourceFailure(SourceIssue.INVALID)
    ctx = data['context']
    if ctx is None:
        raise SourceFailure(SourceIssue.NO_FOCUSED_CHAT)
    if not isinstance(ctx, dict) or set(ctx) not in (
            FOCUSED_CHAT_FIELDS | {'text'}, FOCUSED_CHAT_FIELDS | {'keywords'}):
        raise SourceFailure(SourceIssue.INVALID)
    # These are attestations from the same observation as focused_at: Chrome
    # running at all, or merely having a dashboard tab open, does not qualify.
    if ctx['surface'] not in FOCUSED_CHAT_SURFACES or ctx['active_origin'] != DASHBOARD_ORIGIN:
        raise SourceFailure(SourceIssue.NOT_DASHBOARD)
    focus, update = ctx['focused_at'], ctx['updated_at']
    if type(focus) is not int or type(update) is not int:
        raise SourceFailure(SourceIssue.INVALID)
    if not 0 <= now_ms - focus <= FRESH_MS or not 0 <= now_ms - update <= FRESH_MS:
        raise SourceFailure(SourceIssue.STALE)
    if 'text' in ctx:
        if not isinstance(ctx['text'], str):
            raise SourceFailure(SourceIssue.INVALID)
        return ContextInput(text=ctx['text'])
    terms = ctx['keywords']
    if (not isinstance(terms, list) or len(terms) > MAX_TERMS
            or any(not isinstance(term, str) or not 1 <= len(term) <= MAX_TERM_CHARS for term in terms)):
        raise SourceFailure(SourceIssue.INVALID)
    return ContextInput(keywords=tuple(terms))


def read(deadline: float) -> ContextInput:
    body = get_snapshot(deadline)
    if monotonic() >= deadline:
        raise SourceFailure(SourceIssue.TIMEOUT)
    return parse_snapshot(body, time_ns() // 1_000_000)


WFL_SOURCE = ContextSource('wfl_focused_chat', read)
