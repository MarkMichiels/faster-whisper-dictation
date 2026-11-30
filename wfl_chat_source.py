"""WFL's loopback transport and focus/freshness contract for context seeding."""
from __future__ import annotations

from functools import partial
import json
import subprocess
from time import monotonic, time_ns

from chat_context import (ContextInput, ContextSource, MAX_ANSWER_CHARS, MAX_TERMS,
                          MAX_TERM_CHARS, SourceFailure, SourceIssue)

DASHBOARD_ORIGIN = 'http://127.0.0.1:18100'
ENDPOINT = DASHBOARD_ORIGIN + '/api/dictation/chat-context'
FOCUSED_CHAT_FIELDS = {'surface', 'active_origin', 'focused_at', 'updated_at'}
FOCUSED_CHAT_SURFACES = ('pi_dash_app', 'chrome_tab')
RECENT_FOCUS_MS = 1000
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


def _wire_terms(terms) -> tuple[str, ...]:
    if (not isinstance(terms, list) or len(terms) > MAX_TERMS
            or any(not isinstance(term, str) or not 1 <= len(term) <= MAX_TERM_CHARS for term in terms)):
        raise SourceFailure(SourceIssue.INVALID)
    return tuple(terms)


def _fresh_selection(selection, now_ms: int, max_age_s: int) -> str | tuple[str, ...] | None:
    if selection is None:
        return None
    if (not isinstance(selection, dict) or set(selection) not in (
            {'text', 'added_at', 'state'}, {'keywords', 'added_at', 'state'})
            or selection['state'] not in ('composer', 'sent')):
        raise SourceFailure(SourceIssue.INVALID)
    added_at = selection['added_at']
    if type(added_at) is not int or not 0 < added_at <= now_ms:
        raise SourceFailure(SourceIssue.INVALID)
    if 'text' in selection:
        material = selection['text']
        if not isinstance(material, str) or len(material) > MAX_ANSWER_CHARS:
            raise SourceFailure(SourceIssue.INVALID)
    else:
        material = _wire_terms(selection['keywords'])
    return material if max_age_s > 0 and now_ms - added_at <= max_age_s * 1000 else None


def parse_snapshot(body: bytes, now_ms: int, selection_max_age_s: int, *,
                   keep_observation: bool = False) -> ContextInput:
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
    if not isinstance(ctx, dict) or set(ctx) - {'focus_proof', 'selection'} not in (
            FOCUSED_CHAT_FIELDS | {'text'}, FOCUSED_CHAT_FIELDS | {'keywords'}):
        raise SourceFailure(SourceIssue.INVALID)
    # These are attestations from the same observation as focused_at: Chrome
    # running at all, or merely having a dashboard tab open, does not qualify.
    if ctx['surface'] not in FOCUSED_CHAT_SURFACES or ctx['active_origin'] != DASHBOARD_ORIGIN:
        raise SourceFailure(SourceIssue.NOT_DASHBOARD)
    focus, update = ctx['focused_at'], ctx['updated_at']
    proof = ctx.get('focus_proof', 'recent_observation')
    if (type(focus) is not int or type(update) is not int or not 0 < focus <= now_ms
            or not 0 < update <= now_ms or proof not in ('recent_observation', 'live_state')):
        raise SourceFailure(SourceIssue.INVALID)
    # The answer can be old. WFL must bind it to the currently focused chat.
    # Live state attests focus at request time, even if the last focus event is old.
    if proof == 'recent_observation' and now_ms - focus > RECENT_FOCUS_MS:
        raise SourceFailure(SourceIssue.STALE)
    selection = _fresh_selection(ctx.get('selection'), now_ms, selection_max_age_s)
    observation = (dict(response=data, observed_at=now_ms, selection_max_age_s=selection_max_age_s,
                        selection_eligible=selection is not None) if keep_observation else None)
    if 'text' in ctx:
        if not isinstance(ctx['text'], str):
            raise SourceFailure(SourceIssue.INVALID)
        return ContextInput(text=ctx['text'], selection=selection, observation=observation)
    return ContextInput(keywords=_wire_terms(ctx['keywords']), selection=selection, observation=observation)


def read(deadline: float, *, selection_max_age_s: int, keep_observation: bool = False) -> ContextInput:
    body = get_snapshot(deadline)
    if monotonic() >= deadline:
        raise SourceFailure(SourceIssue.TIMEOUT)
    return parse_snapshot(body, time_ns() // 1_000_000, selection_max_age_s,
                          keep_observation=keep_observation)


def wfl_source(selection_max_age_s: int, *, keep_observation: bool = False) -> ContextSource:
    return ContextSource('wfl_focused_chat', partial(read, selection_max_age_s=selection_max_age_s,
                                                    keep_observation=keep_observation))
