"""Focused regression checks for native layout proposals."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import fitz
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from andhra_native_v10 import (NativeLine, Group, PageGeometry, group_body, group_headlines,
                              reading_order, separated, native_groups, crop_box, page_mapping)


def line(box, size=11, block=0, index=0, chars=50, font="Body"):
    return NativeLine(box, font, size, chars, block, index)


class NativeLayoutTest(unittest.TestCase):
    def test_multiline_headline(self):
        heads = group_headlines([
            line((10, 20, 150, 50), size=30, index=1),
            line((20, 50, 145, 80), size=30, index=2),
            line((200, 20, 320, 50), size=30, index=3),
        ])
        self.assertEqual(len(heads), 2)
        self.assertEqual(heads[0].box, (10, 20, 150, 80))

    def test_paragraph_widening_around_photo(self):
        groups = group_body([
            line((70, 100, 150, 111), index=1),
            line((70, 113, 150, 124), index=2),
            line((10, 125, 150, 136), index=3),
            line((10, 138, 150, 149), index=4),
        ], 11)
        self.assertEqual(len(groups), 2)
        self.assertEqual([len(group.lines) for group in groups], [2, 2])

    def test_column_order(self):
        left1 = Group.first(line((12, 20, 100, 40), index=1))
        left2 = Group.first(line((13, 42, 99, 60), index=2))
        right = Group.first(line((115, 12, 200, 66), index=3))
        self.assertEqual(reading_order([right, left2, left1]), [left1, left2, right])

    def test_printed_separator_blocks_incompatible_ownership(self):
        head = (20, 10, 150, 32)
        body = (16, 70, 180, 95)
        self.assertTrue(separated(head, body, [(10, 50, 185, 50)], 11))
        self.assertFalse(separated(head, body, [(200, 50, 300, 50)], 11))

    def test_missing_native_text_is_explicit(self):
        with fitz.open() as document:
            page = document.new_page(width=300, height=500)
            self.assertIsNone(native_groups(page))
            record = page_mapping(page, Image.new("RGB", (300, 500)), 1)
            self.assertEqual(record["native_v10"]["status"], "unsupported_native_text")
            self.assertEqual(record["articles"], [])

    def test_precise_crop_is_clamped(self):
        self.assertEqual(crop_box((0, 0, 100, 100), (100, 100), (200, 300)), [0, 0, 200, 300])

    def test_provenance_and_unresolved_owner(self):
        title = Group.first(line((20, 15, 120, 40), 25, 1, 1))
        paragraph = Group.first(line((20, 45, 120, 95), 11, 2, 1))
        orphan = Group.first(line((150, 45, 220, 95), 11, 3, 1))
        geometry = PageGeometry("Body", 11, [title], [paragraph, orphan], [(title, [paragraph])],
                                [*title.lines, *paragraph.lines, *orphan.lines])
        with fitz.open() as doc:
            page = doc.new_page(width=300, height=500)
            with patch("andhra_native_v10.propose", return_value=geometry), \
                    patch("andhra_native_v10.recognize_crop", side_effect=["శీర్షిక", "పూర్తి కథనం"]):
                result = page_mapping(page, Image.new("RGB", (300, 500)), 1)
        self.assertEqual(len(result["articles"]), 1)
        self.assertEqual(len(result["review_region_ids"]), 1)
        article = result["articles"][0]
        by_id = {region["id"]: region for region in result["regions"]}
        self.assertEqual(by_id[article["block_ids"][0]]["source_native_lines"][0]["block"], 2)
        self.assertEqual(by_id[result["review_region_ids"][0]]["review_reason"], "native_owner_unresolved")


if __name__ == "__main__":
    unittest.main()
