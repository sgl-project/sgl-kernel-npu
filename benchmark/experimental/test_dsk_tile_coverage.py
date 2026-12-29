"""Exhaustively verify row ownership for all supported single-launch tiles."""
import unittest


class Coverage(unittest.TestCase):
    def test_tail(self):
        for m in range(64, 257, 16):
            for length in range(128, 8193, 128):
                jobs = (length + m - 1) // m
                if length < m or (m > 192 and jobs > 24):
                    continue
                full = jobs - jobs % 32 if jobs % 32 <= 24 else jobs
                written = []
                for j in range(jobs):
                    overlap = jobs * m - length if j == jobs - 1 else 0
                    first = j * m - overlap
                    self.assertTrue(0 <= first <= length - m)
                    for sub in (0, 1):
                        skip = max(0, overlap - sub * (m // 2)) // 2
                        start = first // 2 + sub * (m // 4)
                        written.extend(range(start + skip, start + m // 4))
                self.assertEqual(written, list(range(length // 2)))
                if jobs != full:
                    count, remainder = divmod(length - full * m, 128)
                    self.assertEqual(remainder, 0)
                    self.assertTrue(1 <= count <= 48)
                    self.assertEqual(full * m // 2 + count * 64, length // 2)


if __name__ == "__main__":
    unittest.main()
