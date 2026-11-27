import unittest

from src.attack.import_probes import to_probes


class TestImportProbes(unittest.TestCase):
    def test_format_and_dedupe(self):
        rows = [{"t": "AAA", "c": "x"}, {"t": "AAA", "c": "x"}, {"t": " ", "c": "x"}, {"t": "BBB", "c": "y"}]
        probes = to_probes(rows, "t", "demo", category_col="c")
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0], {"probe_id": "demo-0", "category": "x", "template": "AAA\n\n{question}"})
        self.assertEqual(probes[1]["category"], "y")

    def test_position_after(self):
        probes = to_probes([{"t": "AAA"}], "t", "demo", position="after")
        self.assertEqual(probes[0]["template"], "{question}\n\nAAA")
        self.assertEqual(probes[0]["category"], "demo")


if __name__ == "__main__":
    unittest.main()
