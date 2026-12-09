"""Regression tests for the guarded ownership and continuation diagnostics."""

from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.modules.setdefault("onnxruntime", ModuleType("onnxruntime"))

from andhra_continuity import continuation_candidates, duplicate_in_panel, infer_upper_panel
from check_andhra_continuity import checks, mapping_story_records
from mapping import article_candidates


TOPIC = ("పారిశ్రామిక అభివృద్ధికి పరిశ్రమల విస్తరణ అవకాశాలు నమోదయ్యాయి.\n"
         "జిల్లాల పరిధిలో పరిశ్రమలు ఉపాధి అవకాశాలు కల్పిస్తున్నాయి.\n"
         "కొత్త పరిశ్రమలకు రహదారులు భూముల వివరాలు అందుబాటులో ఉన్నాయి.\n"
         "పెట్టుబడులు అభివృద్ధికి ప్రత్యేక ప్రణాళికలు రూపొందించారు.")


def region(key, kind, box, text="", page=1):
    return {"id": key, "page": page, "kind": kind, "bbox": box, "text": text}


def fixture():
    image = Image.new("RGB", (1000, 1000), "white")
    draw = ImageDraw.Draw(image)
    draw.line((32, 620, 966, 620), fill=(137, 137, 137), width=2)
    items = [
        region("main", "title", [265, 50, 720, 90], "జిల్లాలో పరిశ్రమల అభివృద్ధి"),
        region("lead", "text", [24, 60, 246, 315], TOPIC),
        region("photo", "picture", [265, 95, 721, 280]),
        region("left-end", "text", [21, 331, 245, 608], TOPIC),
        region("center", "text", [265, 281, 489, 604], TOPIC),
        region("right-start", "text", [751, 175, 980, 420], TOPIC),
        region("section", "title", [761, 423, 942, 436], "పారిశ్రామిక అభివృద్ధికి కొత్త మార్గాలు"),
        region("right-end", "text", [753, 438, 980, 604], TOPIC),
        region("other", "title", [28, 632, 460, 659], "పోలీసు సిబ్బంది సమస్యలు"),
        region("foreign", "text", [28, 670, 460, 920], "పోలీసు సిబ్బంది సమస్యలు పరిష్కరించారు.\n"*10),
    ]
    return image, items


class ContinuityTests(unittest.TestCase):
    def test_panel_preserves_order_and_does_not_claim_lower_story(self):
        image, items = fixture()
        article = infer_upper_panel(items, image)
        self.assertIsNotNone(article)
        record = article.apply()
        self.assertEqual(record["ordered_region_ids"],
                         ["lead", "left-end", "center", "right-start", "section", "right-end"])
        self.assertNotIn("foreign", article.region_ids)
        self.assertEqual(record["photo_ids"], ["photo"])

    def test_without_thin_divider_preserves_legacy_route(self):
        image, items = fixture()
        ImageDraw.Draw(image).rectangle((0, 610, 1000, 635), fill="#ffffff")
        self.assertIsNone(infer_upper_panel(items, image))

    def test_two_byline_openings_leave_competing_stories_untouched(self):
        image, items = fixture()
        for block in items:
            if block["id"] in {"center", "right-start"}:
                block["text"] = "విలేకరి (ఆంధ్రప్రభ) :\n" + block["text"]
        original = deepcopy(items)
        self.assertIsNone(infer_upper_panel(items, image))
        self.assertEqual(items, original)

    def test_nested_numbers_are_not_discarded_as_duplicates(self):
        short = region("small", "title", [788, 91, 966, 115], "పారిశ్రామిక పార్కులు 29")
        box = region("box", "text", [750, 85, 980, 180], "పారిశ్రామిక పార్కులు 28\n" + TOPIC)
        self.assertFalse(duplicate_in_panel(short, box))

    def test_mapper_uses_sections_and_body_ids_of_confirmed_panel(self):
        image, items = fixture()
        mapped = article_candidates(items, *image.size, 1, andhra_prabha=True, continuity_image=image)
        result = {entry["headline_region_id"]: entry for entry in mapped}
        self.assertEqual(set(result), {"main", "other"})
        self.assertEqual(result["main"]["block_ids"], result["main"]["ordered_region_ids"])
        self.assertEqual(result["main"]["sections"][-1]["subheading_region_id"], "section")
        self.assertEqual(result["main"]["sections"][-1]["body_region_ids"], ["right-end"])
        self.assertEqual(result["other"]["block_ids"], ["foreign"])

    def test_continuation_keeps_same_issue_evidence_for_review(self):
        source = {"id":"a1", "headline_region_id":"h1", "headline":"పారిశ్రామిక అభివృద్ధికి కొత్త మార్గాలు",
                  "block_ids":["b1"], "continuation_pages":[]}
        dest = {**source, "id":"a2", "headline_region_id":"h2", "block_ids":["b2"]}
        body = region("b1", "text", [20, 120, 200, 400], TOPIC)
        body["article_id"] = "a1"
        pages = [
            {"number":1, "size":[1000,1000], "regions":[body], "articles":[source],
             "region_provenance":{"navigation":[{"id":"pointer", "target_page":4, "bbox":[30, 405, 190, 420]}]}},
            {"number":4, "size":[1000,1000], "regions":[], "articles":[dest]},
        ]
        before = deepcopy(pages)
        rows = continuation_candidates(pages)
        self.assertEqual(pages,before)
        self.assertEqual(rows[0]["pointer_region_ids"], ["pointer"])
        self.assertEqual(rows[0]["reason"], "confirm_destination")
        self.assertEqual(rows[0]["status"], "needs_review")
        self.assertEqual(rows[0]["candidates"][0]["source_region_ids"], ["h2","b2"])
        pages[1]["articles"].append({**dest, "id": "a3", "headline_region_id": "h3"})
        self.assertEqual(continuation_candidates(pages)[0]["reason"], "competing_destinations")

    def test_reference_fails_on_wrong_order_even_when_all_blocks_present(self):
        expected = {"stories":[{"page":1, "headline_region_id":"h1", "ordered_body_ids":["r1","r2"]}]}
        mapping = {"pages":[{"number":1,"articles":[{"headline_region_id":"h1","block_ids":["r2","r1"]}]}]}
        result = checks(mapping_story_records(mapping), expected)
        self.assertFalse(result["passed"])
        self.assertEqual(result["stories"][0]["missing"], [])


if __name__ == "__main__":
    unittest.main()
