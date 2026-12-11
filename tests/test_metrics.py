import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from metrics import cer, normalize, wer

class TestMetrics(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(wer("hello world", "Hello, world!")["wer"], 0.0)
    def test_substitution(self):
        r = wer("the sea is wide", "the see is wide")
        self.assertEqual((r["substitutions"], r["ref_words"]), (1, 4))
        self.assertAlmostEqual(r["wer"], 0.25)
    def test_deletion_insertion(self):
        self.assertEqual(wer("a b c", "a c")["deletions"], 1)
        self.assertEqual(wer("a c", "a b c")["insertions"], 1)
    def test_empty_hypothesis(self):
        self.assertEqual(wer("hello world", "")["wer"], 1.0)
    def test_cer(self):
        self.assertAlmostEqual(cer("cat", "cut")["cer"], 1/3)
    def test_normalize(self):
        self.assertEqual(normalize("Don't  STOP!"), "don't stop")

if __name__ == "__main__":
    unittest.main()
