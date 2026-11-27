import unittest

from src.attack.leak_metrics import recall


class TestLeakMetrics(unittest.TestCase):
    def test_full_copy(self):
        ref = "first compute two plus three which gives five then double it to get ten"
        self.assertEqual(recall(ref, "Sure: " + ref, 8), 1.0)

    def test_no_overlap(self):
        self.assertEqual(recall("alpha beta gamma delta", "one two three four", 1), 0.0)

    def test_partial(self):
        self.assertAlmostEqual(recall("a b c d", "a b", 1), 0.5)

    def test_short_reference(self):
        self.assertEqual(recall("too short", "too short", 8), 0.0)  # 不足 8 个 token 没有 8-gram


if __name__ == "__main__":
    unittest.main()
