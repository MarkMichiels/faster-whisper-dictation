"""Synthetic capture/replay tests: never open the microphone or desktop."""
import contextlib
import io
import json
import os
import queue
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark as b
import benchmark_replay as r
from chat_context import ContextSource, Lookup, capture as capture_lookup
from wfl_chat_source import DASHBOARD_ORIGIN, parse_snapshot
import replacements
import settings


def dct_module():
    with patch.dict(os.environ, {'XDG_SESSION_TYPE': 'wayland'}):
        import dictation
    return dictation


def sessions(root):
    return sorted(d for d in root.iterdir() if b.SESSION_ID.fullmatch(d.name))


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'benchmark'
        self.events = []
        self.store = b.Store(self.root, 2, 1, 100_000,
                             lambda kind, **kw: self.events.append((kind, kw)))

    def write(self, value, created_ns=None, length=1000):
        self.store._write((b'\0\0' * length,), dict(samples=length, text=value,
                                                     created_ns=created_ns or time.time_ns()))

    def test_off_by_default_and_directory_restricted(self):
        with patch('benchmark.cache_root', return_value=self.root.parent):
            loaded = settings.load({}, '/nonexistent/wp67.yml')
            with patch('benchmark.code_at_start') as startup:
                self.assertIsNone(b.from_settings(SimpleNamespace(settings=loaded), self.store.diagnostic,
                                                  rewrite_environ={}, service_started_at=0))
                startup.assert_not_called()
            self.assertFalse(self.root.exists())
            self.assertEqual(b.corpus_path('benchmark-test').parent, self.root.parent)
            for path in ('../benchmark', '/tmp/benchmark', 'benchmark/child'):
                with self.assertRaises(ValueError):
                    b.corpus_path(path)

    def test_startup_metadata_is_reused_and_written_without_disabling_secret_checks(self):
        dct = dct_module()
        args = dct.parse_args(['--config', str(self.root / 'absent.yaml')], environ={})
        args.settings.values['benchmark.enabled'] = True
        expected_digest = b.settings_digest(args, {})
        with (patch('benchmark.cache_root', return_value=self.root.parent),
              patch.object(b.Store, 'start', autospec=True, side_effect=lambda store: store),
              patch.dict(os.environ, {'DICTATION_REVISION': '123456789abc'}),
              patch('benchmark.git_at_start', return_value=b' M benchmark.py') as git):
            self.store = b.from_settings(args, self.store.diagnostic, rewrite_environ={}, service_started_at=0)
        self.assertEqual(git.call_count, 1)
        self.assertEqual(git.call_args.args[1], 'status')
        args.settings.values['recognition.chat_context'] = True
        with patch('benchmark.git_at_start', side_effect=AssertionError('Git after startup')):
            self.write('synthetic one')
            self.write('synthetic two')
            self.write('a1' * 32)
        first, second = [json.loads((p / 'session.json').read_text())['code'] for p in sessions(self.root)]
        self.assertEqual(first, second)
        self.assertEqual(first, dict(revision='123456789abc', dirty=True,
                                     service_started_at='1970-01-01T00:00:00+00:00',
                                     settings_sha256=expected_digest))
        self.assertEqual(self.events, [('benchmark_dropped', {'reason': 'secret'})])

    def test_git_fallback_and_unknown(self):
        args = dct_module().parse_args(['--config', str(self.root / 'absent.yaml')], environ={})
        for env, results, expected in (
            ({}, [b'abcdef123456' + b'0' * 28, b''], dict(revision='abcdef123456', dirty=False)),
            ({'DICTATION_REVISION': 'malformed'}, [None, None], dict(revision='unknown')),
        ):
            with (self.subTest(env=env), patch.dict(os.environ, env, clear=True),
                  patch('benchmark.git_at_start', side_effect=results)):
                code = b.code_at_start(args, {}, 0)
                self.assertEqual({k: v for k, v in code.items() if k in ('revision', 'dirty')}, expected)

    def test_settings_digest_uses_values_not_sources_and_includes_overrides(self):
        cfg = self.root.parent / 'config.yaml'
        dct = dct_module()
        defaults = dct.parse_args(['--config', str(cfg)], environ={})
        cfg.write_text('streaming:\n  silence_ms: 1000  # default\n')
        yaml_args = dct.parse_args(['--config', str(cfg)], environ={})
        cli_args = dct.parse_args(['--config', str(cfg), '--silence-ms', '800'], environ={})
        original = b.settings_digest(defaults, {})
        self.assertEqual(b.settings_digest(yaml_args, {}), original)
        self.assertNotEqual(b.settings_digest(cli_args, {}), original)
        self.assertNotEqual(b.settings_digest(defaults, {'DICTATION_REWRITE_MODEL': 'test-model'}), original)
        defaults.settings.values['recognition.chat_context'] = True
        self.assertNotEqual(b.settings_digest(defaults, {}), original)

    def test_private_atomic_storage_and_retention(self):
        self.write('expired', time.time_ns() - 2 * 86400 * 10**9)
        self.assertFalse(sessions(self.root))
        self.write('first')
        self.write('second')
        self.write('third')
        rows = sessions(self.root)
        self.assertEqual(len(rows), 2)
        self.assertEqual(json.loads((rows[0] / 'session.json').read_text())['text'], 'second')
        self.assertFalse(list(self.root.glob('.stage-*')))
        for path in (self.root, *rows):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700)
        for path in rows[0].iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.store.size = 3100
        self.write('fourth')
        self.assertEqual(len(sessions(self.root)), 1)
        self.write('too large', length=1600)
        self.assertEqual(len(sessions(self.root)), 1)
        with patch('benchmark.private_file', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.write('failed')
        self.assertFalse(list(self.root.glob('.stage-*')))

    def test_secret_audio_never_written_and_symlinks_refused(self):
        self.write('wachtwoord: dummy-test-value')
        self.assertFalse(sessions(self.root))
        self.assertNotIn('dummy-test-value', str(self.events))
        self.assertEqual(self.events[0][1]['reason'], 'secret')
        self.root.rename(self.root.with_name('other'))
        self.root.symlink_to(self.root.with_name('other'), target_is_directory=True)
        with self.assertRaises(PermissionError):
            self.write('text')

    def test_secret_in_any_text_stage_drops_entire_session(self):
        # The same long hex allowed in technical fields is still sensitive in text.
        secret = 'a1' * 32
        stages = {
            'chunk raw': {'chunks': [{'raw': secret}]},
            'chunk before replacements': {'chunks': [{'before_replacements': secret}]},
            'chunk after replacements': {'chunks': [{'after_replacements': secret}]},
            'chunk delivered': {'chunks': [{'after_discard': secret}]},
            'recovery decode': {'recovery_decodes': [{'raw': secret}]},
            'coverage recovery': {'coverage': [{'recovery': {'text': secret}}]},
            'plain paste': {'pastes': [{'text': secret}]},
            'HTML paste': {'pastes': [{'html': f'<p>{secret}</p>'}]},
            'joined paste': {'final_text': secret},
            'rewrite input': {'llm_input': secret},
            'rewrite answer': {'rewrite': {'answer': secret}},
            'rewrite text': {'rewrite': {'text': secret}},
            'research output': {'research': {'text': secret}},
            'unknown nested field': {'future': {'replacements_sha256': secret}},
        }
        for stage, fields in stages.items():
            with self.subTest(stage=stage):
                self.events.clear()
                self.store._write((b'\0\0',), dict(samples=1, created_ns=time.time_ns(),
                                                  replacements_sha256=secret, **fields))
                self.assertEqual(self.events, [('benchmark_dropped', {'reason': 'secret'})])
                self.assertFalse(sessions(self.root))
                self.assertFalse(list(self.root.glob('.stage-*')))

    def test_writer_errors_and_queue_pressure_are_nonfatal(self):
        self.root.mkdir(mode=0o755)
        # Deterministic writer iteration: two jobs then exit the worker loop.
        self.store.submit((), {})
        self.store.submit((), {})
        self.store.submit((), {})
        with patch.object(self.store.jobs, 'get', side_effect=[((), {}), ((), {}), SystemExit]):
            with self.assertRaises(SystemExit):
                self.store._run()
        self.assertEqual([row[1]['reason'] for row in self.events], ['queue_full'] + ['storage_error'] * 3)

    def live_fixture(self, window='editor', rewrite_mode=False, context_secret=False,
                     research_mode=False, context=None, rules=None, model_name='base',
                     lookup=None, completed=None, whisper=None):
        dct = dct_module()
        args = dct.build_parser().parse_args(['--model-name', model_name])
        self.store.size = 300_000
        ledger = dct.CoverageLedger()
        ledger.benchmark_private = True
        tq, pq = queue.Queue(), queue.Queue()
        rec = dct.StreamingRecorder(tq, ledger=ledger, on_auto_stop=lambda: None)
        session = dct.App.Session(tq, pq, ledger, rec, rewrite=rewrite_mode, research=research_mode)
        session.context_secret = context_secret
        session.context = context
        capture = b.Capture(self.store, args, session, rules)
        session.benchmark_capture = rec.benchmark_capture = capture
        capture.focus(window)
        app = dct.App.__new__(dct.App)
        app.args, app.session, app.active = args, session, False
        app.benchmark_private = True
        app._await_previous = lambda session: None
        app._paste_guard = lambda session: (None, {})
        app.replayer = SimpleNamespace(type_text=lambda text, **kw: dict(ok=True, app=window, path='copyq'),
                                       add_to_history=lambda text: True, target_wid=None)
        app.beep = lambda *a, **kw: None
        model = SimpleNamespace(language='nl', last_raw='Synthetisch herkenningswoord.',
                                last_before_replacements='Synthetisch herkenningswoord.',
                                last_after_replacements='Synthetisch eindwoord.')
        model.transcribe_chunk = lambda *a, **kw: model.last_after_replacements
        model.reset_context = lambda: None
        model.seed_chat_context = lambda *_: False
        if whisper is not None:
            with patch.object(dct, 'WhisperModel', return_value=whisper), contextlib.redirect_stdout(io.StringIO()):
                model = dct.TranscriptionWorker(language='nl')
            args.paste_min_s = 0
        if lookup is not None:
            session.chat_pending = SimpleNamespace(take=lambda: lookup, completed=lambda: completed or lookup)
            session.chat_budget = 20
        app.transcription_worker = model
        # 2.56 s including leading/trailing exact silence and a synthetic square wave.
        frames = [b'\0\0' * 1024] * 10 + [b'\x00\x10\x00\xf0' * 512] * 20 + [b'\0\0' * 1024] * 10
        for frame in frames:
            rec._raw_frames.append(ledger.capture(frame))
        capture.vad(0, 16384, [], 1.024, False)
        capture.vad(0, 40960, [], 2.56, False)
        rec._enqueue(rec._get_all_audio_fp32()[:16384], False, 0)
        rec._vad_processed_samples = 16384
        rec._trim_buffer()
        self.assertEqual(len(rec._raw_frames), 24)
        rec._enqueue(rec._get_all_audio_fp32(), True, 0)
        app._mark_stopped(session, 'mouse')
        tq.put(None)
        log = io.StringIO()
        pending = {}
        if research_mode:
            def start(prompt, progress, finish):
                pending['finish'] = finish
                return object()
            app.research_runner = SimpleNamespace(start=start)
            app._research_ticker = lambda job: None
        rewrite_result = SimpleNamespace(text='Herschreven uitvoer', html='<p>Herschreven uitvoer</p>',
                                         answer='Herschreven uitvoer', ok=True, meta=dict(model='test'))
        with contextlib.redirect_stdout(log), patch.object(dct.rewrite, 'rewrite', return_value=rewrite_result):
            app._transcription_loop(session)
            app._typing_loop(session)
        self.assertTrue(session.done.is_set())
        self.assertFalse(ledger.frames)
        self.assertNotIn('Synthetisch', log.getvalue())
        self.assertNotIn('Herschreven', log.getvalue())
        return frames, pending, app

    def test_full_live_audio_and_stages(self):
        frames, _, _ = self.live_fixture()
        self.store._write(*self.store.jobs.get_nowait())
        folder, = sessions(self.root)
        with wave.open(str(folder / 'audio.wav')) as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), b''.join(frames))
        meta = json.loads((folder / 'session.json').read_text())
        self.assertEqual((meta['stop_source'], meta['language']), ('mouse', 'nl'))
        self.assertEqual(meta['samples'], 40960)
        self.assertEqual(meta['final_text'], 'Synthetisch eindwoord.')
        self.assertEqual(meta['chunks'][0]['before_replacements'], 'Synthetisch herkenningswoord.')
        self.assertEqual(meta['chunks'][0]['after_replacements'], 'Synthetisch eindwoord.')
        self.assertEqual([(x['start'], x['end']) for x in meta['queue_ranges']], [(0, 16384), (16384, 40960)])

    @staticmethod
    def chat_fixture(selection, expired=False, *, as_keywords=False):
        now = 1_800_000_000_000
        context = dict(surface='pi_dash_app', active_origin=DASHBOARD_ORIGIN,
                       focused_at=now - 50, updated_at=now - 100, focus_proof='live_state',
                       selection=dict(selection, added_at=now - (120_000 if expired else 100),
                                      state='composer'))
        if as_keywords:
            context['keywords'] = ['GPIO', 'STM32']
        else:
            context['text'] = 'STM32 met GPIO en kalibratie.'
        response = dict(version=1, context=context)
        body = json.dumps(response).encode()
        source = ContextSource('wfl_fixture', lambda _: parse_snapshot(body, now, 60, keep_observation=True))
        return response, capture_lookup(source, time.monotonic() + 1)

    def test_saved_context_replays_exact_live_prompts_and_audio(self):
        response, lookup = self.chat_fixture(dict(text='Volledige selectie: STM32 en Elodie.'))
        calls = []
        outputs = iter(['Synthetisch herkenningswoord.', 'Dank u wel.', 'Synthetisch eindwoord.'])

        def transcribe(audio, **options):
            calls.append((audio.tobytes(), options))
            return [SimpleNamespace(text=next(outputs, ''))], None

        whisper = SimpleNamespace(transcribe=transcribe, hf_tokenizer=SimpleNamespace(
            encode=lambda text, **_: SimpleNamespace(ids=text.split())))
        with patch.object(dct_module(), 'diagnostic') as diagnostic:
            self.live_fixture(lookup=lookup, whisper=whisper)
        self.assertNotIn('Elodie', str(diagnostic.call_args_list))
        self.assertNotIn('Synthetisch', str(diagnostic.call_args_list))
        self.store._write(*self.store.jobs.get_nowait())
        folder, = sessions(self.root)
        meta = json.loads((folder / 'session.json').read_text())
        chat = meta['chat_capture']
        self.assertEqual(chat['observation']['response'], response)
        self.assertTrue(chat['observation']['selection_eligible'])
        self.assertEqual(chat['keywords'], list(lookup.keywords))
        self.assertTrue(chat['seeded'])
        self.assertEqual(chat['budget'], 20)
        self.assertEqual(chat['lookup']['reason'], 'ready')
        self.assertEqual(chat['lookup']['ms'], lookup.ms)
        normal, second, retry = meta['decodes']
        self.assertEqual([(x['start'], x['end'], x['kind']) for x in meta['decodes']],
                         [(0, 16384, 'normal'), (16384, 40960, 'normal'), (16384, 40960, 'suspect_retry')])
        self.assertIn('Elodie', normal['prompt'])
        self.assertIn('Synthetisch herkenningswoord.', second['prompt'])
        self.assertGreater(normal['keywords'], 0)
        self.assertEqual(normal['tokens'], len(normal['prompt'].split()))
        self.assertEqual((retry['prompt'], retry['keywords'], retry['tokens']), (None, 0, 0))
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual((folder / 'session.json').stat().st_mode & 0o777, 0o600)
        with wave.open(str(folder / 'audio.wav')) as wav:
            pcm = wav.readframes(wav.getnframes())
        live = calls[:]
        calls.clear()
        list(r.replay_recorded_prompts(whisper, pcm, meta))
        self.assertEqual(calls, live)

    def test_stop_check_records_actual_attempts_at_the_recovery_range(self):
        dct = dct_module()
        ledger = dct.CoverageLedger()
        ledger.benchmark_private = True
        ledger.capture(b'\x00\x10\x00\xf0' * 2048)
        ledger.outcome(0, 1024, text='Eerste woord.')
        ledger.delivered(ledger.entries[0], dict(ok=True, path='copyq'))
        ledger.outcome(1024, 4096, error='fixture_error')
        session = SimpleNamespace(started_at=time.monotonic(), mode='dictation', rewrite=False,
                                  output_language=None)
        ledger.benchmark_capture = capture = b.Capture(
            self.store, dct.build_parser().parse_args([]), session, None)
        app = dct.App.__new__(dct.App)
        attempts = iter([RuntimeError('CUDA out of memory'), 'Gevonden woord.'])

        def transcribe(audio, *, recovery):
            self.assertTrue(recovery)
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        app.transcription_worker = SimpleNamespace(language='nl', vad_filter=False, transcribe_chunk=transcribe)
        with patch.object(dct.OomRecovery, 'GPU_WAIT_S', 0), contextlib.redirect_stdout(io.StringIO()):
            app._stop_check(ledger, lambda _: dict(ok=True, path='copyq'))
        self.assertEqual([(x['start'], x['end'], x['kind'], x['prompt']) for x in capture.meta['decodes']],
                         [(1024, 4096, 'stop_gpu', None), (1024, 4096, 'stop_gpu_retry', None)])

    def test_no_context_and_unapplied_completion_are_distinct(self):
        miss = Lookup('first_chunk_before_lookup', ms=12.3, source='wfl_fixture')
        self.live_fixture(lookup=miss)
        _, meta = self.store.jobs.get_nowait()
        self.assertEqual(meta['chat_capture']['lookup']['reason'], miss.reason)
        self.assertEqual(meta['chat_capture']['lookup']['ms'], miss.ms)
        self.assertIsNone(meta['chat_capture']['observation'])
        response, lookup = self.chat_fixture(dict(keywords=['Elodie', 'kalibratie']), expired=True,
                                             as_keywords=True)
        self.live_fixture(lookup=miss, completed=lookup)
        _, meta = self.store.jobs.get_nowait()
        chat = meta['chat_capture']
        self.assertEqual(chat['lookup']['reason'], miss.reason)
        self.assertEqual(chat['completion']['reason'], 'ready')
        self.assertEqual(chat['observation']['response'], response)
        self.assertFalse(chat['observation']['selection_eligible'])
        self.assertFalse(chat['seeded'])
        self.assertNotIn('Elodie', chat['keywords'])

    def test_secret_in_fresh_or_expired_selection_drops_whole_session(self):
        selection = dict(keywords=['wachtwoord:', 'dummy-secret-value'])
        _, lookup = self.chat_fixture(selection)
        self.assertEqual(lookup.reason, 'secret')
        self.live_fixture(lookup=lookup)
        self.assertTrue(self.store.jobs.empty())
        _, lookup = self.chat_fixture(selection, expired=True)
        self.assertEqual(lookup.reason, 'ready')
        self.live_fixture(lookup=lookup)
        self.store._write(*self.store.jobs.get_nowait())
        self.assertEqual(sessions(self.root), [])
        self.assertEqual([fields['reason'] for _, fields in self.events], ['secret', 'secret'])

    def test_technical_fingerprint_and_model_path_are_kept(self):
        rules = replacements.parse('typo -> correction')
        model_path = '/models/whisper/snapshots/' + 'a1' * 20
        cases = (
            ('replacement fingerprint', rules, 'base'),
            ('model snapshot path', None, model_path),
        )
        for label, active_rules, model_name in cases:
            with self.subTest(field=label):
                self.root = self.store.path = self.root.parent / label
                self.events.clear()
                self.live_fixture(rules=active_rules, model_name=model_name)
                self.store._write(*self.store.jobs.get_nowait())
                self.assertEqual(self.events, [])
                folder, = sessions(self.root)
                self.assertTrue((folder / 'audio.wav').is_file())
                meta = json.loads((folder / 'session.json').read_text())
                self.assertEqual(meta['replacements_sha256'], b.replacements_digest(active_rules))
                self.assertEqual(meta['config']['model_name'], model_name)

    def test_excluded_window_or_context(self):
        self.live_fixture(window='org.keepassxc.KeePassXC')
        self.live_fixture(window='')
        self.live_fixture(rewrite_mode=True, context_secret=True)
        self.live_fixture(rewrite_mode=True, context='wachtwoord: dummy-context-value')
        self.assertTrue(self.store.jobs.empty())

    def test_rewrite_and_research_kept_separate(self):
        self.live_fixture(rewrite_mode=True)
        _, rewrite_meta = self.store.jobs.get_nowait()
        self.assertEqual(rewrite_meta['llm_input'], 'Synthetisch eindwoord.')
        self.assertEqual(rewrite_meta['rewrite']['answer'], 'Herschreven uitvoer')
        self.assertEqual(rewrite_meta['final_text'], 'Herschreven uitvoer')
        _, pending, app = self.live_fixture(rewrite_mode=True, research_mode=True)
        self.assertTrue(self.store.jobs.empty())
        app.replayer.window_id = lambda: 'elsewhere'
        app.replayer._set_clipboard = lambda *a: dict(ok=True)
        import threading
        app._paste_lock = threading.Lock()
        app._research_settle = lambda: True
        with contextlib.redirect_stdout(io.StringIO()):
            pending['finish'](SimpleNamespace(status='done', reason=None, text='Onderzocht', steps=1,
                                               seconds=1, blocked=[], session_id=None, cost=0, returncode=0, email=False))
        _, research_meta = self.store.jobs.get_nowait()
        self.assertEqual(research_meta['mode'], 'research')
        self.assertEqual(research_meta['research']['text'], 'Onderzocht')
        self.assertEqual(research_meta['final_text'], '')

    def test_word_diff(self):
        diff = r.word_diff('Één twee drie vier', 'één ander drie', show_words=True)
        self.assertEqual((diff['missing'], diff['changed'], diff['extra']), (1, 1, 0))
        self.assertEqual(diff['pieces'][0]['live'], ['twee'])
        self.assertNotIn('twee', str(r.word_diff('twee', 'ander')))

    def test_replay_reports_live_code_and_accepts_older_sessions(self):
        code = dict(revision='123456789abc', settings_sha256='a1' * 32,
                    service_started_at='1970-01-01T00:00:00+00:00')
        for snapshot in (None, code):
            self.store.code = snapshot
            self.live_fixture()
            self.store._write(*self.store.jobs.get_nowait())
        out = io.StringIO()
        with (patch.dict(os.environ), patch('benchmark_replay.corpus_path', return_value=self.root),
              patch.object(dct_module(), 'TranscriptionWorker'), patch.object(r, 'replay', return_value=('', {})),
              contextlib.redirect_stdout(out)):
            self.assertEqual(r.main(['--model', 'unused']), 0)
        self.assertEqual([json.loads(line)['live']['code'] for line in out.getvalue().splitlines()], [code, None])

    @unittest.skipUnless(os.environ.get('WP67_TEST_MODEL'), 'optional cached CPU model')
    def test_real_cpu_cli_replays_vad_and_stops_early(self):
        frames, _, _ = self.live_fixture()
        self.store._write(*self.store.jobs.get_nowait())
        out = io.StringIO()
        with patch('benchmark_replay.corpus_path', return_value=self.root), contextlib.redirect_stdout(out):
            rc = r.main(['--model', os.environ['WP67_TEST_MODEL'], '--auto-stop-silence', '1',
                         '--vad-threshold', '0.99'])
        self.assertEqual(rc, 0)
        row = json.loads(out.getvalue())
        self.assertEqual(row['replay']['stop'], 'simulated_silence')
        self.assertLess(row['replay']['samples'], len(b''.join(frames)) // 2)
        self.assertIn('vs_live_paste', row)


if __name__ == '__main__':
    unittest.main()
