import unittest

from training.reuse.tile_bench import tiles


class TestCommonPrefix(unittest.TestCase):
    def test_every_partial_written_exactly_once(self):
        for cap in (64, 128, 192, 256, 1536):
            for start in range(cap-15):
                for positions in ([start+i for i in range(16)],
                                  [start+(i+1).bit_length()-1 for i in range(16)]):
                    expected = [(row, tile) for row, pos in enumerate(positions)
                                for tile in range(pos//64+1)]
                    self.assertEqual(sorted(tiles(start, positions, cap)), expected)

    def test_rejects_unsupported_capacity(self):
        with self.assertRaises(ValueError):
            list(tiles(10, [10]*16, 63))
        with self.assertRaises(ValueError):
            list(tiles(55, [55]*16, 64))
        with self.assertRaises(ValueError):
            list(tiles(10, [10]*4, 64))
