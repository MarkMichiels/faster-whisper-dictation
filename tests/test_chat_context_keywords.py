"""Synthetic prose for the chat-context name ranking heuristic."""
from time import monotonic
from unittest import TestCase

from chat_context import ContextInput, ContextSource, capture, extract_keywords


REPLY = '''Dicteer met WFL. Geen tekst voor Nora!
Daarachter staat WP75. Anders: Klik op Pi-Dash-app.
## Voorwaarden
'''
SELECTION = '''Zat er een fout in de kalibratie? Twee metingen… Wil Iris de reeks zien?
- Daarom testen we GPIO.
| Maar | Tijd |
'''
REPLY_TERMS = ('Pi-Dash-app', 'WP75', 'WFL', 'Nora', 'Voorwaarden', 'Anders', 'Daarachter', 'Dicteer')
SELECTION_TERMS = ('GPIO', 'Iris', 'testen', 'Daarom', 'metingen', 'kalibratie')


class ChatKeywordTests(TestCase):
    def test_synthetic_reply_and_selection(self):
        def read(sample):
            return capture(ContextSource('test', lambda _: sample), monotonic() + 1)

        self.assertEqual(read(ContextInput(text=REPLY)).keywords, REPLY_TERMS)
        self.assertEqual(read(ContextInput(text=REPLY, selection=SELECTION)).keywords,
                         SELECTION_TERMS + REPLY_TERMS)

    def test_sentence_and_markdown_prefixes(self):
        for prefix in ('', '  ', '… ', 'x. ', 'x! ', 'x? ', 'x: ', 'x\n', 'x\r\n', 'x:\t',
                       '- ', '* ', '+ ', '1. ', '2) ', '## ', '> ', '**',
                       '> 3. **', 'x: **', 'x.** ', 'x |', '| x | **'):
            with self.subTest(prefix=prefix):
                words, _ = extract_keywords(prefix + 'Nora')
                self.assertNotIn('Nora', words)

    def test_mid_sentence_name_wins_over_later_sentence_start(self):
        self.assertEqual(extract_keywords('Nora spreekt met **Nora**. Nora zwijgt. 12,5')[0],
                         ('Nora', '12,5', 'zwijgt', 'spreekt'))
        self.assertEqual(extract_keywords('Marten was er. Ik zag marten in 12,5 proeven.')[0],
                         ('12,5', 'marten', 'proeven'))

    def test_rank_four_and_numbers_at_structural_starts(self):
        self.assertEqual(extract_keywords('WFL\n1. WP75\n| Pi-Dash-app | 12,5 |')[0],
                         ('Pi-Dash-app', 'WP75', 'WFL', '12,5', '1'))

    def test_supplied_terms_keep_their_name_priority(self):
        sample = ContextInput(keywords=('Nora', '12,5', 'cuda'), selection=('Iris', '15'))
        result = capture(ContextSource('test', lambda _: sample), monotonic() + 1)
        self.assertEqual(result.keywords, ('Iris', '15', 'Nora', '12,5', 'cuda'))
