"""Targeted pixel recovery acceptance, provenance and rollback checks."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR = ROOT / "article-extractor"
sys.path.insert(0, str(EXTRACTOR))
sys.path.insert(0, str(EXTRACTOR / "newspaper-extraction"))
import recover_structure as recovery
from structure_pixel_ocr import compare_readings, reread_region


def region(rid, text, owner="a-main", score=40, box=None, kind="section_header"):
    box = box or [20, 50, 480, 100]
    return {"id": rid, "page": 1, "kind": kind, "bbox": box, "article_id": owner,
            "text_source": "tesseract", "text": text, "layout_score": 0.9, "ocr_confidence": score,
            "bbox_normalized": [x / 1000 for x in box],
            "ocr_lines": [{"text": text, "bbox": box, "confidence": score}]}


def reading(text, box, score=94):
    return {"text": text, "confidence": score,
            "ocr_lines": [{"text": text, "bbox": box, "confidence": score}]}


def minimal_mapping(regions):
    return {"pages": [{"number": 1, "regions": regions, "articles": []}]}


class PixelRecovery(unittest.TestCase):
    def test_corroborated_replacement_preserves_numbers_and_extent(self):
        old = region("h", "School libary opens")
        a = reading("School library opens", old["bbox"])
        self.assertIsNone(compare_readings(old, a, deepcopy(a)))

    def test_disagreeing_fresh_passes_do_not_replace(self):
        old = region("h", "Hospital opens today")
        a = reading("Hospital opens today", old["bbox"])
        b = reading("Hospital closes today", old["bbox"])
        self.assertEqual(compare_readings(old, a, b), "fresh_readings_disagree")

    def test_numeric_change_held_even_if_both_fresh_passes_agree(self):
        old = region("h", "Penalty of 30,000")
        a = reading("Penalty of 80,000", old["bbox"])
        self.assertEqual(compare_readings(old, a, a), "original_numeric_disagreement")

    def test_missing_printed_line_is_held(self):
        old = region("h", "First line\nSecond line")
        old["ocr_lines"] = [{"text": "First line", "bbox": [20,50,250,73], "confidence":40},
                            {"text": "Second line", "bbox": [20,78,250,100], "confidence":40}]
        a = reading("First line", [20,50,250,73])
        self.assertEqual(compare_readings(old, a, a), "possible_line_loss")

    def test_low_confidence_fresh_reading_is_held(self):
        old = region("h", "School library opens")
        a = reading(old["text"], old["bbox"], 64)
        self.assertEqual(compare_readings(old, a, a), "fresh_reading_low_confidence")

    def test_actual_crop_coordinates_and_verbatim_provenance(self):
        old = region("h", "School libary opens")
        image = Image.new("RGB", (1000, 1000), "white")
        def ocr(crop, languages, psm, *, line_boxes):
            line_boxes.append({"text": "School library opens",
                               "bbox": [0,0,crop.width,crop.height],"confidence":94})
            return "School library opens", 94
        audit, result = reread_region(image, old, "eng", ocr)
        self.assertEqual(audit["status"], "corroborated")
        self.assertEqual(result["ocr_lines"][0]["bbox"], old["bbox"])
        self.assertEqual(result["pixel_ocr_original"]["text"], old["text"])
        self.assertEqual(result["text"], "School library opens")
        self.assertEqual(old["text"], "School libary opens")

    def test_competing_owner_pair_and_numeric_conflict_are_protected(self):
        a = region("a", "Amount is 30,000", owner="a-main")
        b = region("b", "Amount is 80,000", owner="a-other")
        report = {"articles": [], "review": [{"reason":"article_requires_review",
                  "article_id":"a-main","issues":["overlapping_text:a:b"]}]}
        mapping = minimal_mapping([a,b])
        self.assertEqual(recovery.held_cases(mapping, report)[0]["skip_reason"], "competing_article_owners")
        b["article_id"] = "a-main"
        self.assertEqual(recovery.held_cases(mapping, report)[0]["skip_reason"], "overlapping_numeric_disagreement")

    def test_recovery_rolls_back_if_accepted_text_would_change(self):
        h = region("h", "School libary opens", owner="a-held")
        original = minimal_mapping([h])
        original["pages"][0]["articles"] = [{"id":"a-held","headline_region_id":"h","headline":h["text"],
            "status":"candidate","block_ids":[],"photo_ids":[]}]
        old_article = {"id":"old","candidate_id":"old","headline":"Original",
                       "headline_source":{"region_id":"other"},"chunks":[],"assets":[]}
        previous = {"articles":[old_article],"review":[{"reason":"article_requires_review",
                     "article_id":"a-held","issues":["low_ocr_confidence:h"]}]}
        proposed = {**h, "text":"School library opens", "ocr_confidence":94}
        reader = SimpleNamespace(read=lambda r: ({"status":"corroborated"}, proposed))
        changed_article = {**old_article,"headline":"Changed"}
        with tempfile.TemporaryDirectory() as folder, patch.object(
                recovery, "assemble", return_value={"articles":[changed_article],"review":[]}):
            result, cases = recovery.recover_cases(original, previous, Path(folder), reader)
        self.assertEqual(cases[0]["reason"], "accepted_content_would_change")
        self.assertEqual(result, original)


if __name__ == "__main__":
    unittest.main()
