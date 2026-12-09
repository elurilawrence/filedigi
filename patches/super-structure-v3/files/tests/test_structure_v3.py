"""OCR overlap recovery must preserve source provenance and numeric conflicts."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR = ROOT / "article-extractor"
sys.path.insert(0, str(EXTRACTOR))
sys.path.insert(0, str(EXTRACTOR / "newspaper-extraction"))
import mapping
from assemble import assemble
from structure_ocr import reconcile_body_crops


def line(text, bbox, confidence=93):
    return {"text": text, "bbox": bbox, "confidence": confidence}


def body(rid, lines, bbox=None, score=0.95, owner="a-main"):
    if bbox is None:
        bbox = [min(x["bbox"][0] for x in lines), min(x["bbox"][1] for x in lines),
                max(x["bbox"][2] for x in lines), max(x["bbox"][3] for x in lines)]
    return {"id": rid, "page": 1, "kind": "text", "bbox": bbox,
            "bbox_normalized": mapping.source_box(1000, 1000, bbox),
            "article_id": owner, "text_source": "tesseract", "ocr_confidence": 91,
            "layout_score": score, "text": "\n".join(x["text"] for x in lines), "ocr_lines": lines}


def paragraph(first=None):
    return body("complete", [
        first or line("The city hospital opens today.", [25, 151, 330, 175]),
        line("Services begin next week.", [25, 178, 300, 201]),
        line("Residents attended the event.", [25, 204, 355, 228]),
    ], [20, 150, 380, 230])


class StructureV3(unittest.TestCase):
    def test_exact_nested_crop_retains_one_body(self):
        full = paragraph()
        small = body("copy", [deepcopy(full["ocr_lines"][0])], score=0.55)
        original = deepcopy(full["text"])
        reconcile_body_crops([full, small])
        self.assertEqual(small["duplicate_of"], "complete")
        self.assertEqual(small["ocr_original_owner"], "a-main")
        self.assertEqual(full["text"], original)
        self.assertEqual(full["ocr_recovery"][0]["line_matches"][0]["method"], "exact")

    def test_partial_prefix_crop_is_redundant(self):
        full = paragraph()
        small = body("copy", [line("The city", [25, 151, 95, 174])], score=0.55)
        reconcile_body_crops([full, small])
        self.assertEqual(small["duplicate_of"], "complete")
        self.assertEqual(full["ocr_recovery"][0]["line_matches"][0]["method"], "clipped_prefix")

    def test_different_owners_never_merge(self):
        full = paragraph()
        small = body("copy", [deepcopy(full["ocr_lines"][0])], score=0.55, owner="a-other")
        reconcile_body_crops([full, small])
        self.assertNotIn("duplicate_of", small)
        self.assertNotIn("ocr_recovery", full)

    def test_numeric_disagreements_even_in_identical_boxes_are_held(self):
        for original, alternative in [
            ("The grant was 30,000.", "The grant was 80,000."),
            ("The change was -5%.", "The change was 5%."),
            ("The price is 1.25.", "The price is 1,25."),
        ]:
            with self.subTest(original=original):
                full = paragraph(line(original, [25, 151, 330, 175], 78))
                small = body("copy", [line(alternative, [25, 151, 330, 175], 98)], score=0.55)
                reconcile_body_crops([full, small])
                self.assertNotIn("duplicate_of", small)
                self.assertNotIn("ocr_recovery", full)

    def test_same_words_in_nonoverlapping_position_are_preserved(self):
        full = paragraph()
        small = body("copy", [line(full["ocr_lines"][0]["text"], [25, 240, 330, 265])], score=0.55)
        reconcile_body_crops([full, small])
        self.assertNotIn("duplicate_of", small)

    def test_single_uncorroborated_reading_does_not_replace(self):
        full = paragraph(line("The city clinic serves three villages.", [25, 151, 330, 175], 79))
        small = body("copy", [line("The city clinic serves five villages.", [25, 151, 330, 175], 84)], score=0.55)
        reconcile_body_crops([full, small])
        self.assertNotIn("duplicate_of", small)

    def test_tall_line_crossing_two_source_lines_is_ambiguous(self):
        full = paragraph()
        small = body("copy", [line("The city hospital opens today.", [25, 151, 330, 202])], score=0.55)
        reconcile_body_crops([full, small])
        self.assertNotIn("duplicate_of", small)

    def test_verbatim_alternate_survives_mapping_and_assembly(self):
        original = line("Mayor opens centrl office today.", [25, 151, 330, 175], 71)
        alternate = line("Mayor opens central office today.", [25, 151, 330, 175], 96)
        full = paragraph(original)
        small = body("copy", [alternate], score=0.55)
        for r in (full, small):
            r.pop("article_id")
        heading = {"id": "main", "page": 1, "kind": "section_header", "bbox": [20, 100, 380, 142],
                   "bbox_normalized": [0.02, 0.1, 0.38, 0.142],
                   "text": "New office opens", "layout_score": 0.95, "ocr_confidence": 96,
                   "text_source": "tesseract"}
        regions = [heading, full, small]
        articles = mapping.article_candidates(regions, 1000, 1000, 1, structure=True)
        self.assertEqual(articles[0]["block_ids"], ["complete"])
        self.assertEqual(full["ocr_lines"][0]["text"], alternate["text"])
        self.assertEqual(full["ocr_original_lines"][0]["text"], original["text"])
        self.assertEqual(full["ocr_confidence"], 91)
        self.assertEqual(small["text"], alternate["text"])
        data = {"settings": {"pdf_sha256": "abc", "structure_layout_version": 3,
                            "parameters": {"layout_mode": "structure"},
                            "issue": {"publisher": "sample", "kind": "main", "edition": "City",
                                      "issue_date": "2026-01-01"}},
                "source_pdf": "sample.pdf", "summary": {"source_pages": 1},
                "pages": [{"number": 1, "regions": regions, "articles": articles}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mapping.json"
            path.write_text(json.dumps(data))
            result = assemble(path)
            self.assertEqual(len(result["articles"]), 1)
            chunk = result["articles"][0]["chunks"][0]
            self.assertIn(alternate["text"], chunk["text"])
            self.assertNotIn(original["text"], chunk["text"])
            self.assertEqual(chunk["source_regions"][0]["ocr_recovery"][0]["alternate_region_id"], "copy")

if __name__ == "__main__":
    unittest.main()
