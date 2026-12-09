"""Regression tests for guarded hybrid ownership and source-bound OCR repair."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from andhra_hybrid_v11 import (coverage, fuse_words, repair_numbers, select_articles,
                              merge_page, gate_native_ownership)


def word(text, confidence, box):
    return {"text": text, "confidence": confidence, "box": box, "line": [1, 1, 1]}


def region(rid, kind, box, owner, text="", native_line=None):
    value = {"id": rid, "kind": kind, "page": 1, "bbox": [round(x * 1000) for x in box],
             "bbox_normalized": box, "article_id": owner, "text": text,
             "ocr_confidence": 90, "text_source": "tesseract"}
    if native_line:
        value["source_native_lines"] = [{"block": native_line[0], "line": native_line[1]}]
    return value


def article(aid, head, blocks, title, body, photos=None):
    return {"id": aid, "headline_region_id": head, "block_ids": blocks,
            "headline": title, "text": body, "photo_ids": photos or [], "continuation_pages": []}


TITLE = "పరిశోధనకు జాతీయస్థాయి గుర్తింపు"
BODY = "ఉపాధ్యాయులు ప్రత్యేక కార్యక్రమాన్ని నిర్వహించారు. " * 12


class HybridTests(unittest.TestCase):
    def test_union_does_not_double_count_duplicate_boxes(self):
        self.assertAlmostEqual(coverage([[0, 0, 1, 1]], [[0, 0, .5, 1], [0, 0, .5, 1]]), .5)

    def test_same_pixel_word_with_strong_margin(self):
        first = [word("టెస్టులోనూ", 10, [0, 0, 100, 30])]
        other = [word("టెస్టుల్లోనూ", 95, [1, 0, 100, 30])]
        result, changes = fuse_words(first, other)
        self.assertEqual(result[0]["text"], "టెస్టుల్లోనూ")
        self.assertEqual(len(changes), 1)
        self.assertEqual(first[0]["text"], "టెస్టులోనూ")

    def test_generic_word_repair_cannot_change_numbers(self):
        a = [word("నవంబర్28", 10, [0, 0, 100, 30])]
        b = [word("నవంబర్23", 95, [0, 0, 100, 30])]
        self.assertEqual(fuse_words(a, b)[1], [])

    def test_numbers_require_image_confirmation(self):
        image = Image.new("RGB", (100, 100))
        source = {"text": "23", "box": [10, 10, 20, 20], "source": [0, 0, 0, 0, 2]}
        words = [word("28న", 80, [21, 21, 34, 32])]
        with patch("andhra_hybrid_v11.verify_number", return_value="28"):
            rows = repair_numbers(words, {"bbox": [0, 0, 100, 100]}, [source], image, (100, 100), Path("."))
        self.assertFalse(rows[0]["accepted"])
        self.assertEqual(words[0]["text"], "28న")
        with patch("andhra_hybrid_v11.verify_number", return_value="23"):
            rows = repair_numbers(words, {"bbox": [0, 0, 100, 100]}, [source], image, (100, 100), Path("."))
        self.assertTrue(rows[0]["accepted"])
        self.assertEqual(words[0]["text"], "23న")

    def test_partial_native_body_preserves_larger_visual_article(self):
        old = {"number": 1, "regions": [
            region("h", "title", [.1,.1,.4,.15], "a", TITLE),
            region("b", "text", [.1,.2,.4,.6], "a", BODY)],
            "articles": [article("a", "h", ["b"], TITLE, BODY)]}
        new = {"number": 1, "regions": [
            region("nh", "title", [.1,.1,.4,.15], "na", TITLE),
            region("nb", "text", [.1,.2,.4,.3], "na", BODY[:50])],
            "articles": [article("na", "nh", ["nb"], TITLE, BODY[:50])]}
        selected, retained, details = select_articles(old, new, {"a"})
        self.assertEqual(selected, [])
        self.assertEqual([a["id"] for a in retained], ["a"])
        self.assertEqual(details["native_held"], ["na"])

    def test_replaced_regions_preserve_original_photo_and_history(self):
        old = {"number": 1, "size": [1000,1000], "regions": [
            region("h", "title", [.1,.1,.4,.15], "a", TITLE),
            region("b", "text", [.1,.3,.4,.6], "a", BODY),
            region("photo", "picture", [.15,.17,.3,.27], "a")],
            "articles": [article("a", "h", ["b"], TITLE, BODY, ["photo"])]}
        new = {"number": 1, "size": [1000,1000], "regions": [
            region("nh", "title", [.1,.1,.4,.15], "na", TITLE, (1,1)),
            region("nb", "text", [.1,.3,.4,.6], "na", BODY, (2,1))],
            "articles": [article("na", "nh", ["nb"], TITLE, BODY)]}
        result = merge_page(old, new, {"a"})
        self.assertEqual([r["id"] for r in result["regions"] if r["kind"]=="picture"], ["photo"])
        self.assertEqual(result["articles"][0]["photo_ids"], ["photo"])
        self.assertEqual({r["id"] for r in result["hybrid_v11"]["superseded_visual_regions"]}, {"h","b"})

    def test_unresolved_jump_page_stays_visual(self):
        old = {"number":1,"size":[1000,1000],"story_v9":{"jumps":[{"target_page":2}]},"articles":[]}
        new = {"number":1,"size":[1000,1000],"articles":[{}]}
        self.assertEqual(merge_page(old,new,set()), old)

    def test_native_order_gate_routes_wrong_order_to_review(self):
        mapping = {"pages": [{"hybrid_v11":{"selected_native_articles":["a"]},
                              "articles":[{"id":"a","block_ids":["r1","r2"]}]}]}
        report = {"articles":[{"candidate_id":"a","assets":[],
                    "chunks":[{"source_regions":[{"region_id":"r2"},{"region_id":"r1"}]}]}],
                  "review":[],"summary":{},"diagnostics":{}}
        result = gate_native_ownership(mapping, report)
        self.assertEqual(result["articles"], [])
        self.assertEqual(result["review"][0]["reason"], "hybrid_native_source_order_mismatch")


if __name__ == "__main__":
    unittest.main()
