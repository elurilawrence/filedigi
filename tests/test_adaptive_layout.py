"""Regression tests for adaptive page tiling without requiring the ONNX model."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "article-extractor"))
import adaptive_layout
import mapping


class AdaptiveLayoutTests(unittest.TestCase):
    def test_grid_covers_page_and_stays_bounded(self):
        for width, height in ((3000, 4800), (1200, 1000), (9000, 12000)):
            tiles, size = adaptive_layout.tile_grid(
                width, height, tile_size=960, overlap=0.2, max_tiles=24)
            self.assertLessEqual(len(tiles), 24)
            self.assertGreaterEqual(size, 960)
            self.assertTrue(all(0 <= x0 < x1 <= width and
                                0 <= y0 < y1 <= height for x0, y0, x1, y1 in tiles))
            self.assertTrue(any(x0 == 0 and y0 == 0 for x0, y0, _, _ in tiles))
            self.assertTrue(any(x1 == width and y1 == height for _, _, x1, y1 in tiles))
            # Sample the full page, including seams, to detect coverage gaps.
            for y in range(0, height, max(1, height // 29)):
                for x in range(0, width, max(1, width // 29)):
                    self.assertTrue(any(a <= x < c and b <= y < d
                                        for a, b, c, d in tiles), (x, y))

    def test_retry_heuristics(self):
        self.assertIn("few_headlines", adaptive_layout.retry_reasons([], 3000, 4800))
        good = [
            {"kind": "title", "bbox": [10 + i * 80, 20, 60 + i * 80, 70],
             "layout_score": 0.9} for i in range(3)]
        good += [
            {"kind": "text", "bbox": [10 + i * 80, 100, 60 + i * 80, 500],
             "layout_score": 0.9} for i in range(6)]
        self.assertEqual(adaptive_layout.retry_reasons(good, 3000, 4800), [])

    def test_duplicate_is_label_compatible(self):
        box = [100, 100, 250, 200]
        self.assertTrue(adaptive_layout.duplicate_candidate(
            box, "title", {"kind": "section_header", "bbox": box}))
        self.assertFalse(adaptive_layout.duplicate_candidate(
            box, "title", {"kind": "text", "bbox": box}))
        self.assertFalse(adaptive_layout.duplicate_candidate(
            [260, 100, 350, 200], "title",
            {"kind": "title", "bbox": box}))

    def test_adaptive_recovery_translates_coordinates_and_suppresses_duplicates(self):
        image = Image.new("RGB", (2000, 2000), "white")
        global_region = {"kind": "title", "bbox": [100, 100, 220, 140],
                         "layout_score": 0.92}
        def fake_detect(tile, threshold, *, retain_suppressed=False):
            # Anchor a detection inside the 2nd tile to exercise global offsets.
            if tile.size[0] < 100 or tile.size[1] < 100:
                return []
            return [{"kind": "title", "bbox": [100, 100, 220, 140],
                     "layout_score": 0.83}]
        with patch.object(mapping, "detect", side_effect=fake_detect):
            result, stats = mapping.recover_adaptive_regions(
                image, [global_region], 0.35,
                tile_size=1000, tile_overlap=0.20, max_tiles=16)
        self.assertGreater(stats["tiles"], 1)
        self.assertEqual(stats["added_regions"], len(result) - 1)
        self.assertEqual(len({tuple(r["bbox"]) for r in result}), len(result))
        self.assertTrue(all(0 <= r["bbox"][0] < r["bbox"][2] <= image.width
                            for r in result))
        self.assertTrue(any(r.get("layout_pass") == "adaptive_tile" for r in result))


if __name__ == "__main__":
    unittest.main()
