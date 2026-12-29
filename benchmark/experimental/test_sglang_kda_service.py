"""Protocol checks only. These tests never contact a server."""

import unittest

from sglang_kda_service import consume, summary


class ServiceMetricsTest(unittest.TestCase):
    def test_chunked_ids(self):
        for tail in ([4, 5], [2, 3, 4, 5]):
            row = consume([
                (1., {"output_ids": [2, 3], "meta_info": {"completion_tokens": 2}}),
                (2., {"output_ids": tail, "meta_info": {"completion_tokens": 4}}),
                (3., {"meta_info": {"completion_tokens": 4, "finish_reason": {"type": "length"}}}),
            ], 0.)
            self.assertEqual(row["output_ids"], [2, 3, 4, 5])
            self.assertEqual(row["tpot_ms"], 500.)
            self.assertIsNone(summary([row], 3.)["acceptance_rate"])

    def test_weighted_acceptance(self):
        rows = [dict(input_ids=[1], output_ids=[2, 3], correct=1, proposed=n, tpot_ms=5.)
                for n in (1, 3)]
        result = summary(rows, 2., rows)
        self.assertEqual(result["acceptance_rate"], 0.5)
        self.assertEqual(result["output_tokens_per_s"], 2.)
        self.assertEqual(result["token_agreement"], 1.)
        self.assertRaises(ValueError, summary, rows, 2., rows[:1])

    def test_incomplete(self):
        self.assertRaises(ValueError, consume, [], 0.)
        self.assertRaises(ValueError, consume, [(1., {"output_ids": [3],
                          "meta_info": {"completion_tokens": 2}})], 0.)


if __name__ == "__main__":
    unittest.main()
