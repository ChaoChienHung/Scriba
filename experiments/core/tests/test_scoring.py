import unittest

from core.scoring import edits, score


class ScoringTest(unittest.TestCase):
    def test_edits(self):
        for a, b, n in (('', '', 0), ('', 'abc', 3), ('kitten', 'sitting', 3), ('同樣', '同', 1)):
            self.assertEqual(edits(a, b), n)

    def test_cer_and_exact(self):
        cases = [{'id': '1', 'expected': 'abcd'}, {'id': '2', 'expected': 'xy'}]
        self.assertEqual(score(cases, {'1': 'abcd', '2': 'x'}), {'cer': 1 / 6, 'exact': 0.5})


if __name__ == '__main__':
    unittest.main()
