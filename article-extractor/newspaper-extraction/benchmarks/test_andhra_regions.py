"""Focused regressions for source-preserving canonicalization."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from andhra_regions import after_ocr, before_ocr, covered, page_pointer, photo_overlays


def region(region_id, kind, box, text="", confidence=90):
    return {"id": region_id, "kind": kind, "bbox": box, "text": text, "ocr_confidence": confidence}


class CanonicalRegions(unittest.TestCase):
    def title(self):
        banner = region("headline", "section_header", [1668, 1324, 2143, 1907], "కమలం\nమిషన్\n360")
        banner["ocr_lines"] = [
            {"text": "కమలం", "bbox": [1678, 1329, 2139, 1449], "confidence": 93.1},
            {"text": "మిషన్", "bbox": [1672, 1493, 2141, 1683], "confidence": 94.6},
            {"text": "360", "bbox": [1672, 1720, 2128, 1906], "confidence": 92.5},
        ]
        return banner

    def test_zero_area(self):
        self.assertEqual(covered([1, 2, 1, 2], [0, 0, 10, 10]), 0)

    def test_mission_fragments_and_exact_ocr_share(self):
        heading = self.title()
        first = region("first", "text", [1674, 1324, 2142, 1454], "కముఠ€౦ం౦", 25.6)
        third = region("third", "text", [1668, 1715, 2131, 1907], "360", 91.9)
        copy = region("copy", "text", third["bbox"])
        records = [heading, first, third, copy]
        before_ocr(records)
        result = after_ocr(records)
        self.assertEqual(heading["source_region_ids"], ["headline", "first", "third", "copy"])
        self.assertEqual({item["target_region_id"] for item in result["relations"]}, {"headline"})
        self.assertEqual(result["aliases"][0]["text"], first["text"])

    def test_byline_caption_conflicting_number_and_other_column_are_preserved(self):
        first = [1674, 1324, 2142, 1454]
        third = [1668, 1715, 2131, 1907]
        records = [self.title(), region("different_date", "text", third, "361"),
                   region("real_byline", "text", first, "రచన: కమలం"),
                   region("caption", "caption", first, "కమలం"),
                   region("section", "section_header", first, "కమలం"),
                   region("other_column", "text", [100, 1329, 550, 1449], "కమలం")]
        self.assertEqual(after_ocr(records)["aliases"], [])

    def test_cross_headline_ambiguity_keeps_the_fragment(self):
        one = self.title()
        two = self.title()
        two["id"] = "other_headline"
        fragment = region("ambiguous", "text", [1668, 1715, 2131, 1907], "360")
        self.assertEqual(after_ocr([one, two, fragment])["aliases"], [])
        self.assertNotIn("review_reason", fragment)

    def test_only_a_full_page_pointer_moves_to_navigation(self):
        self.assertEqual(page_pointer("9 వివరాలు 4లో"), 4)
        self.assertEqual(page_pointer("వివరాలు ౪లో"), 4)
        self.assertIsNone(page_pointer("వివరాలు 4లో ఉన్నాయి."))
        self.assertIsNone(page_pointer("వివరాలు 0లో"))
        pointer = region("pointer", "section_header", [100, 120, 180, 150], "9 వివరాలు 4లో")
        p = after_ocr([pointer])
        self.assertEqual(p["navigation"], [pointer])
        self.assertEqual(pointer["target_page"], 4)

    def test_overlay_evidence_does_not_remove_photo_or_text(self):
        picture = region("photo", "picture", [100, 100, 300, 300])
        words = region("body", "text", [120, 120, 280, 165], "కమలం మిషన్ మూడు")
        picture["article_id"] = words["article_id"] = "story"
        self.assertEqual(photo_overlays([picture, words])[0]["relation"], "overlay_candidate")
        self.assertNotIn("review_reason", words)
        self.assertEqual(picture["kind"], "picture")


if __name__ == "__main__":
    unittest.main()
