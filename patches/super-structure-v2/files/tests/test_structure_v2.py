"""Regression checks for the generic structure layout revision."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "article-extractor"))
import mapping
from structure_layout import prepare_regions, intro_subheadings, nested_title_candidates


def region(rid, kind, box, text="", score=0.9, lh=None):
    r = {"id": rid, "page": 1, "kind": kind, "bbox": box,
         "bbox_normalized": mapping.source_box(1000, 1000, box),
         "text": text, "layout_score": score, "ocr_confidence": 90, "text_source": "tesseract"}
    if lh is not None:
        r["ocr_lines"] = [{"text": text, "bbox": [box[0], box[1], box[2], box[1] + lh], "confidence": 90}]
    return r


def story(*regions):
    return mapping.article_candidates(list(regions), 1000, 1000, 1, structure=True)


def body(rid, box):
    return region(rid, "text", box, "First line\nSecond line\nThird line", lh=12)


class StructureV2(unittest.TestCase):
    def test_adjacent_subheading_stays_with_main_story(self):
        h = region("main", "section_header", [40, 100, 450, 138], "Development project begins", lh=32)
        sub = region("sub", "section_header", [39, 142, 260, 164], "- Work starts in June", lh=20)
        duplicate = region("copy", "text", sub["bbox"], sub["text"], score=0.6, lh=20)
        left, right = body("left", [35, 170, 250, 310]), body("right", [260, 170, 450, 310])
        articles = story(h, sub, duplicate, left, right)
        self.assertEqual([a["headline_region_id"] for a in articles], ["main"])
        self.assertEqual(articles[0]["block_ids"], ["sub", "left", "right"])
        self.assertEqual(duplicate["duplicate_of"], "sub")
        self.assertEqual(duplicate["text"], sub["text"])

    def test_same_size_stacked_titles_with_separate_body_keep_owners(self):
        h1 = region("h1", "section_header", [15, 90, 430, 120], "First independent report", lh=28)
        b1 = body("b1", [15, 125, 430, 220])
        h2 = region("h2", "section_header", [15, 225, 430, 255], "Second independent report", lh=28)
        b2 = body("b2", [15, 260, 430, 360])
        articles = story(h1, b1, h2, b2)
        self.assertEqual([a["block_ids"] for a in articles], [["b1"], ["b2"]])

    def test_numeric_disagreement_is_not_collapsed_into_duplicate(self):
        primary = region("h1", "section_header", [20, 100, 380, 170],
                         "New award approved\nGrant of 30,000 announced")
        nested = region("h2", "section_header", [20, 136, 350, 170],
                        "Grant of 80,000 announced")
        nested_title_candidates([primary, nested])
        self.assertNotIn("review_reason", nested)

    def test_compound_banner_with_labels_is_held(self):
        banner = region("banner", "picture", [510, 10, 990, 130])
        title = region("title", "section_header", [620, 16, 950, 77], "Archive header", lh=49)
        label = region("label", "text", [670, 90, 900, 107], "Sunday edition", lh=13)
        article = body("body", [20, 175, 400, 290])
        rs = [banner, title, label, article]
        prepare_regions(rs, 1000, 1000)
        self.assertEqual([r.get("review_reason") for r in rs[:3]], ["suspected_page_banner"] * 3)
        self.assertNotIn("review_reason", article)

    def test_large_picture_without_compound_labels_is_not_banner(self):
        picture = region("photo", "picture", [40, 12, 650, 140])
        paragraph = body("body", [40, 155, 650, 230])
        prepare_regions([picture, paragraph], 1000, 1000)
        self.assertNotIn("review_reason", picture)

    def test_picture_from_adjacent_column_does_not_attach(self):
        h1 = region("h1", "section_header", [40, 140, 420, 170], "First report", lh=28)
        h2 = region("h2", "section_header", [530, 140, 930, 170], "Second report", lh=28)
        b1, b2 = body("b1", [40, 175, 420, 300]), body("b2", [530, 270, 930, 360])
        picture = region("p", "picture", [530, 174, 930, 268])
        before = region("previous", "picture", [530, 30, 930, 135])
        articles = story(h1, h2, b1, b2, picture, before)
        self.assertEqual([a["photo_ids"] for a in articles], [[], ["p"]])
        self.assertNotIn("article_id", before)

    def test_photo_band_above_header_with_shared_horizontal_support(self):
        p1 = region("p1", "picture", [40, 100, 240, 240])
        p2 = region("p2", "picture", [250, 100, 450, 240])
        h = region("head", "section_header", [40, 244, 450, 275], "A joined photo story", lh=28)
        b = body("body", [40, 280, 450, 360])
        self.assertEqual(story(p1,p2,h,b)[0]["photo_ids"], ["p1","p2"])

    def test_picture_nested_boxes_are_preserved_in_review(self):
        outer = region("photo", "picture", [100, 100, 400, 220], score=0.96)
        inner = region("part", "picture", [100, 100, 250, 220], score=0.40)
        prepare_regions([outer,inner], 1000,1000)
        self.assertEqual(inner["review_reason"],"nested_picture_candidate")
        self.assertEqual(inner["structure_evidence"]["container_region_id"],"photo")
        self.assertNotIn("review_reason",outer)

    def test_caption_repeating_opening_body_line_is_held(self):
        b = region("body", "text", [100, 100, 450, 230],
                   "City desk: The opening begins.\nThe rest of the report.\nMore details.", lh=13)
        c = region("cap", "caption", [100, 100, 170, 114], "City desk:", lh=13)
        prepare_regions([b,c],1000,1000)
        self.assertEqual(c["review_reason"], "caption_duplicates_body")
        self.assertNotIn("review_reason", b)

if __name__ == "__main__":
    unittest.main()
