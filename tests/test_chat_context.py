"""Offline WP72 tests; no desktop, chat service or inference model required."""
import json
from pathlib import Path
import subprocess
from threading import Event
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from chat_context import (LOOKUP_S, ContextInput, ContextSource, Lookup, Pending, PromptWindow,
                          capture, extract_keywords)
from wfl_chat_source import DASHBOARD_ORIGIN, ENDPOINT, get_snapshot, parse_snapshot, wfl_source
import coverage_ledger
import settings
from test_recovery import logic, worker

NOW = 1_800_000_000_000
FIXTURE = Path(__file__).with_name('fixtures') / 'wfl_chat_context.json'
SELECTION_AGE = settings.BY_PATH['recognition.chat_context_selection_max_age_s'].default
WFL_SOURCE = wfl_source(SELECTION_AGE)


def payload(context):
    return json.dumps(dict(version=1, context=context)).encode()


def wfl_result(body, max_age_s=SELECTION_AGE):
    fixture = ContextSource('wfl_fixture', lambda _: parse_snapshot(body, NOW, max_age_s))
    return capture(fixture, monotonic() + 1)


def simple_tokenizer():
    tok = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


class ChatContextTests(TestCase):
    def test_focus_snapshot_contract_and_fail_closed(self):
        fixture_words = wfl_result(FIXTURE.read_bytes()).keywords
        self.assertEqual(fixture_words[0], 'STM32')
        self.assertEqual(set(fixture_words), {'STM32', 'GPIO', 'Elodie', 'kalibratie'})
        self.assertEqual(wfl_result(payload(None)).reason, 'no_focused_chat')
        ctx = dict(surface='pi_dash_app', active_origin=DASHBOARD_ORIGIN,
                   focused_at=NOW, updated_at=NOW, keywords=['GPIO', 'cuda', 'the', 'gpio'])
        self.assertEqual(set(wfl_result(payload(ctx)).keywords), {'GPIO', 'cuda'})
        self.assertEqual(wfl_result(payload(dict(ctx, keywords=['password:', 'fake-value']))).reason, 'secret')
        for key in ('focused_at', 'updated_at'):
            for stamp in (0, NOW + 1, True):
                self.assertEqual(wfl_result(payload({**ctx, key: stamp})).reason, 'bad_payload')
        self.assertEqual(wfl_result(payload(dict(ctx, updated_at=NOW - 120_000))).reason, 'ready')
        self.assertEqual(wfl_result(payload(dict(ctx, focused_at=NOW - 1001))).reason, 'stale_snapshot')
        self.assertEqual(wfl_result(payload(dict(ctx, focused_at=NOW - 120_000,
                                                 focus_proof='live_state'))).reason, 'ready')
        self.assertEqual(wfl_result(payload(dict(ctx, focused_at=NOW - 120_000,
                                                 focus_proof='unknown'))).reason, 'bad_payload')
        for malformed in (b'{', b'{"version":1,"version":1,"context":null}', b'[]',
                          b'{"version":true,"context":null}', payload(dict(ctx, text='GPIO')),
                          payload(dict(ctx, keywords=['GPIO'] * 33))):
            self.assertEqual(wfl_result(malformed).reason, 'bad_payload')

    def test_chrome_requires_attested_active_dashboard_tab_not_chrome_app_alone(self):
        ctx = dict(surface='chrome_tab', active_origin=DASHBOARD_ORIGIN,
                   focused_at=NOW, updated_at=NOW, text='GPIO')
        for surface in ('chrome_tab', 'pi_dash_app'):
            self.assertEqual(wfl_result(payload(dict(ctx, surface=surface))).keywords, ('GPIO',))
        for origin in ('https://unrelated.example', DASHBOARD_ORIGIN + '.unrelated.example',
                       DASHBOARD_ORIGIN + '/session/old', None):
            decision = wfl_result(payload(dict(ctx, active_origin=origin)))
            self.assertEqual((decision.reason, decision.keywords), ('not_dashboard_surface', ()))
        for surface in ('google-chrome', 'chrome_window', 'unknown', None):
            self.assertEqual(wfl_result(payload(dict(ctx, surface=surface))).reason, 'not_dashboard_surface')
        for field in ('surface', 'active_origin'):
            self.assertEqual(wfl_result(payload({k: v for k, v in ctx.items() if k != field})).reason,
                             'bad_payload')
        # If another tab is now active, the producer clears the observation.
        self.assertEqual(wfl_result(payload(None)).reason, 'no_focused_chat')
        self.assertEqual(wfl_result(payload(dict(ctx, focused_at=NOW - 1001))).reason, 'stale_snapshot')

    def test_add_to_chat_selection_priority_expiry_and_fail_closed(self):
        self.assertEqual(SELECTION_AGE, 600)
        ctx = dict(surface='chrome_tab', active_origin=DASHBOARD_ORIGIN, focused_at=NOW,
                   updated_at=NOW - 500_000, text='ANSWER GPIO')
        selection = dict(text='GPIO STM32', added_at=NOW - 600_000, state='composer')
        decision = wfl_result(payload(dict(ctx, selection=selection)))
        self.assertEqual(decision.keywords, ('STM32', 'GPIO', 'ANSWER'))
        window = PromptWindow(decision.keywords, simple_tokenizer(), 2)
        self.assertEqual(window.build(), ('STM32.', 1, 2))
        window = PromptWindow(decision.keywords, simple_tokenizer(), 16)
        self.assertEqual(window.build()[0], 'STM32, GPIO, ANSWER.')
        window.append('Mijn eigen zin.')
        self.assertTrue(window.build()[0].endswith('Mijn eigen zin.'))
        # Same priority before and after sending; selection alone can seed a fresh chat.
        sent = dict(selection, state='sent')
        self.assertEqual(wfl_result(payload(dict(ctx, text='', selection=sent))).keywords, ('STM32', 'GPIO'))
        self.assertEqual(wfl_result(payload(dict(ctx, selection=selection)), 599).keywords, ('GPIO', 'ANSWER'))
        self.assertEqual(wfl_result(payload(dict(ctx, selection=selection)), 0).keywords, ('GPIO', 'ANSWER'))
        expired = dict(selection, text='password: fake-value', added_at=NOW - 600_001)
        for absent in (None, expired):
            self.assertEqual(wfl_result(payload(dict(ctx, selection=absent))).keywords, ('GPIO', 'ANSWER'))
        for invalid in (dict(selection, added_at=NOW + 1), dict(selection, added_at=True),
                        {'text': 'GPIO'}, dict(selection, text=42), dict(selection, state='unknown')):
            self.assertEqual(wfl_result(payload(dict(ctx, selection=invalid))).reason, 'bad_payload')
        for secret in (dict(ctx, selection=dict(selection, text='password: fake-value')),
                       dict(ctx, text='password: fake-value', selection=selection)):
            decision = wfl_result(payload(secret))
            self.assertEqual((decision.reason, decision.keywords), ('secret', ()))
        self.assertEqual(wfl_result(payload(dict(ctx, selection=selection, focused_at=NOW - 1001))).reason,
                         'stale_snapshot')

    def test_selection_accepts_terms_and_requires_composer_state(self):
        ctx = dict(surface='pi_dash_app', active_origin=DASHBOARD_ORIGIN, focused_at=NOW,
                   updated_at=NOW - 500_000, keywords=['GPIO', 'ANSWER'])
        selected = dict(keywords=['cuda', 'GPIO'], added_at=NOW - 600_000, state='composer')
        for state in ('composer', 'sent'):
            decision = wfl_result(payload(dict(ctx, selection=dict(selected, state=state))))
            self.assertEqual(decision.keywords, ('GPIO', 'cuda', 'ANSWER'))
            self.assertEqual(PromptWindow(decision.keywords, simple_tokenizer(), 2).build(), ('GPIO.', 1, 2))
        expired = dict(selected, added_at=NOW - 600_001)
        self.assertEqual(set(wfl_result(payload(dict(ctx, selection=expired))).keywords), {'GPIO', 'ANSWER'})
        secret = dict(selected, keywords=['password:', 'fake-value'])
        refusal = wfl_result(payload(dict(ctx, selection=secret)))
        self.assertEqual((refusal.reason, refusal.keywords), ('secret', ()))
        for invalid in (dict(selected, text='GPIO'), dict(selected, keywords=['GPIO'] * 33),
                        {k: v for k, v in selected.items() if k != 'state'}, dict(selected, state=None)):
            self.assertEqual(wfl_result(payload(dict(ctx, selection=invalid))).reason, 'bad_payload')

    def test_single_fixed_get_http_errors_and_timeout(self):
        with patch('wfl_chat_source.subprocess.run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, FIXTURE.read_bytes() + b'200')
            self.assertEqual(get_snapshot(monotonic() + LOOKUP_S), FIXTURE.read_bytes())
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-1], ENDPOINT)
            self.assertGreater(run.call_args.kwargs['timeout'], 0)
            self.assertLessEqual(run.call_args.kwargs['timeout'], LOOKUP_S)
            for status in (b'302', b'404', b'500'):
                run.return_value = subprocess.CompletedProcess([], 0, FIXTURE.read_bytes() + status)
                self.assertEqual(capture(WFL_SOURCE, monotonic() + LOOKUP_S).reason, 'source_unavailable')
            run.side_effect = subprocess.TimeoutExpired('curl', LOOKUP_S)
            self.assertEqual(capture(WFL_SOURCE, monotonic() + LOOKUP_S).reason, 'timeout')
            run.side_effect = FileNotFoundError()
            self.assertEqual(capture(WFL_SOURCE, monotonic() + LOOKUP_S).reason, 'source_unavailable')

    def test_pending_never_waits_for_reader_and_discards_deadline_breach(self):
        entered, release = Event(), Event()

        def reader(*_):
            entered.set()
            release.wait(2)
            return ContextInput(text='GPIO')

        source = ContextSource('screen_fixture', reader)
        completions = []
        with patch('chat_context.extract_keywords', wraps=extract_keywords) as extract:
            with patch('chat_context.LOOKUP_S', 10):
                pending = Pending(source, on_timeout=completions.append)
                self.assertTrue(entered.wait(1))
                try:
                    self.assertEqual(pending.take().reason, 'first_chunk_before_lookup')
                    self.assertEqual(Pending(source).take().reason, 'lookup_busy')
                    with patch('chat_context.monotonic', return_value=pending.deadline + 1):
                        self.assertEqual(pending.take().reason, 'timeout')
                        # Complete the worker while its read is past the deadline.
                        from chat_context import _IN_FLIGHT
                        release.set()
                        self.assertTrue(_IN_FLIGHT.acquire(timeout=1))
                        _IN_FLIGHT.release()
                finally:
                    release.set()
            extract.assert_not_called()
            late = pending.take()
            self.assertEqual((late.reason, late.keywords), ('timeout', ()))
            self.assertEqual(late.ms, 11_000)
            self.assertEqual(completions, [11_000])

    def test_pending_accepts_a_200_ms_reply_and_reports_its_duration(self):
        from chat_context import _IN_FLIGHT
        now = 100.0

        def reader(deadline):
            nonlocal now
            self.assertGreater(deadline, now + 0.2)
            now += 0.2
            return ContextInput(text='GPIO')

        completions = []
        with patch('chat_context.monotonic', side_effect=lambda: now):
            pending = Pending(ContextSource('screen_fixture', reader), on_timeout=completions.append)
            self.assertTrue(_IN_FLIGHT.acquire(timeout=1))
            _IN_FLIGHT.release()
        ready = pending.take()
        self.assertEqual((ready.reason, ready.keywords, ready.ms), ('ready', ('GPIO',), 200))
        self.assertEqual(completions, [])

    def test_alternate_source_feeds_same_filter_and_whisper_window(self):
        def from_screen(sample):
            source = ContextSource('screen_fixture', lambda _: sample)
            return capture(source, monotonic() + 1)

        self.assertEqual(from_screen(None).reason, 'no_context')
        self.assertEqual(from_screen(ContextInput(text='API key: fake\nGPIO', keywords=('GPIO',))).reason,
                         'bad_payload')
        self.assertEqual(from_screen(ContextInput(text='password: fictitious-value\nGPIO')).reason, 'secret')
        seed = from_screen(ContextInput(text='De GPIO kalibratie. Opnieuw GPIO.'))
        self.assertEqual(seed.source, 'screen_fixture')
        self.assertEqual(seed.keywords.count('GPIO'), 1)
        obj = worker(['Een normale zin.', 'Een andere zin.'])
        obj.model.hf_tokenizer = simple_tokenizer()
        self.assertTrue(obj.seed_chat_context(seed, 200))
        with patch.dict(logic, diagnostic=coverage_ledger.diagnostic):
            obj.transcribe_chunk(np.zeros(16000))
            obj.transcribe_chunk(np.zeros(16000))
        self.assertIn('GPIO', obj.calls[0]['initial_prompt'])
        self.assertTrue(obj.calls[1]['initial_prompt'].endswith('Een normale zin.'))
        self.assertEqual(obj.last_chat_prompt['source'], 'screen_fixture')

    def test_keywords_nl_en_and_whole_answer_secret_refusal(self):
        terms, reason = extract_keywords('''De scheidingswand van Élodie gebruikt GPIO en I2C.
The GPIO calibration in WP72 was 12,5.
```sh
HideMe --flag
```
~~~
HiddenAgain
~~~
https://example.test/HiddenOnline /tmp/HiddenPath src/HiddenRelative
www.Hidden.test `HiddenFile.py` a1b2c3d4 ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890
''')
        self.assertEqual(reason, 'ready')
        self.assertEqual(set(terms), {'scheidingswand', 'Élodie', 'GPIO', 'I2C', 'calibration', 'WP72', '12,5'})
        self.assertEqual(extract_keywords('GPIO\n```\npassword: fictitious-value\n```'), ((), 'secret'))
        self.assertEqual(extract_keywords('the and een ook'), ((), 'no_keywords'))
        self.assertEqual(extract_keywords('x' * 33_000), ((), 'empty_or_oversize'))

    def test_budget_and_roll_forward(self):
        keywords = tuple(f'CODE{i}' for i in range(32))
        window = PromptWindow(keywords, simple_tokenizer(), 16)
        _, initial, tokens = window.build()
        self.assertGreater(initial, 0)
        self.assertLessEqual(tokens, 16)
        window.append('First sentence. Mijn eigen zin.')
        prompt, remaining, tokens = window.build()
        self.assertLess(remaining, initial)
        self.assertLessEqual(tokens, 16)
        self.assertTrue(prompt.endswith('Mijn eigen zin.'))
        self.assertNotIn('First sentence', prompt)
        window.append('eigen tekst ' * 60)
        prompt, remaining, tokens = window.build()
        self.assertEqual(remaining, 0)
        self.assertNotIn('CODE', prompt)
        self.assertLessEqual(tokens, 16)

    def test_cached_whisper_tokenizer_budget(self):
        paths = list((Path.home() / '.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots')
                     .glob('*/tokenizer.json'))
        if not paths:
            self.skipTest('large-v3 tokenizer not cached; no downloads')
        tokenizer = Tokenizer.from_file(str(paths[0]))
        window = PromptWindow(tuple(f'Électrochimie{i:02d}-β' for i in range(32)), tokenizer, 200)
        for own in ('', 'Een korte eigen zin.', ' Een langere zin zonder einde' * 70):
            window.append(own)
            prompt, _, tokens = window.build()
            self.assertEqual(tokens, len(tokenizer.encode(' ' + prompt, add_special_tokens=False).ids))
            self.assertLessEqual(tokens, 200)

    def test_retry_recovery_reset_and_off_are_legacy_compatible(self):
        old_text = 'Een eigen eerdere zin.'
        audio = np.zeros(16000)
        self.assertFalse(settings.BY_PATH['recognition.chat_context'].default)
        obj = worker(['Een normale zin.', 'Een andere zin.'])
        obj._context = old_text
        self.assertEqual(obj.transcribe_chunk(audio).encode(), b'Een normale zin.')
        self.assertEqual(obj.calls[0], dict(beam_size=5, initial_prompt=old_text,
                                           vad_filter=False, language='nl'))
        self.assertIsNone(obj.last_chat_prompt)
        obj.model.hf_tokenizer = simple_tokenizer()
        obj.seed_chat_context(Lookup('ready', ('GPIO',)), 200)
        self.assertEqual(obj.transcribe_chunk(audio, recovery=True), 'Een andere zin.')
        self.assertIsNone(obj.calls[1]['initial_prompt'])

        obj = worker(['Dank u wel.', 'Een normale nieuwe zin.', 'Opnieuw een gewone zin.'])
        obj.model.hf_tokenizer = simple_tokenizer()
        self.assertTrue(obj.seed_chat_context(Lookup('ready', ('GPIO',)), 200))
        with patch.dict(logic, diagnostic=coverage_ledger.diagnostic):
            obj.transcribe_chunk(audio)
            obj.transcribe_chunk(audio)
        self.assertEqual(obj.calls[0]['initial_prompt'], 'GPIO.')
        self.assertIsNone(obj.calls[1]['initial_prompt'])
        self.assertEqual(obj.calls[2]['initial_prompt'], 'Een normale nieuwe zin.')
        obj.reset_context()
        self.assertEqual(obj._context, '')
        self.assertIsNone(obj._chat_window)
