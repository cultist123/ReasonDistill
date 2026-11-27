"""python3 -m unittest discover tests（只依赖标准库，本地 Mac 上也能跑）"""

import unittest

from src.common.math_utils import build_completion, last_boxed, score, split_thinking


class TestMathUtils(unittest.TestCase):
    def test_split_thinking(self):
        self.assertEqual(split_thinking("<think>\nA\n</think>\n\nB"), ("A", "B"))
        self.assertEqual(split_thinking("<think>\nA 被截断"), ("A 被截断", ""))
        self.assertEqual(split_thinking("只有回答"), ("", "只有回答"))

    def test_roundtrip(self):
        text = build_completion("思考", "回答")
        self.assertEqual(split_thinking(text), ("思考", "回答"))

    def test_last_boxed(self):
        self.assertEqual(last_boxed("a \\boxed{1} b \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        self.assertIsNone(last_boxed("没有答案"))

    def test_score(self):
        self.assertEqual(score("<think>x</think>\n答案 \\boxed{\\dfrac{1}{2}}.", "\\frac{1}{2}"),
                         (True, "\\dfrac{1}{2}"))
        self.assertFalse(score("<think>算到一半 \\boxed{3}", "3")[0])  # 截断的不算
        self.assertTrue(score("API 返回 \\boxed{ 42 }", "42")[0])


if __name__ == "__main__":
    unittest.main()
