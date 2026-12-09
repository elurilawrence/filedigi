"""Regression tests for V9 mapping and extraction assembly."""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "newspaper-extraction")]
from andhra_regions import text_key
from andhra_story_v9 import apply_page, collect_jumps, marker_target, plan_links
from extract_andhra_v9 import assemble


TITLE = "ప్రభుత్వ పాఠశాల విద్యార్థులకు ప్రత్యేక శిక్షణ"
FIRST = "విద్యార్థుల అభ్యాసాన్ని మెరుగుపరిచే కార్యక్రమాన్ని గురువారం ప్రారంభించారు. " * 4
SECOND = "మరిన్ని తరగతులు నిర్వహించేందుకు ఉపాధ్యాయులు ప్రత్యేక ప్రణాళిక సిద్ధం చేశారు. " * 4


def fixture_page(number: int, title: str, body: str) -> tuple[dict, dict]:
    head = f"p{number:03d}-r001"
    block = f"p{number:03d}-r002"
    key = f"a-{head}"
    regions = [
        {"id": head, "kind": "title", "text": title, "article_id": key,
         "bbox": [100, 120, 600, 180], "bbox_normalized": [.1, .12, .6, .18]},
        {"id": block, "kind": "text", "text": body, "article_id": key,
         "bbox": [100, 230, 320, 370], "bbox_normalized": [.1, .23, .32, .37]},
    ]
    article = {"id": key, "page": number, "headline": title, "headline_region_id": head,
               "block_ids": [block], "photo_ids": [], "continuation_pages": [],
               "status": "candidate", "text": body}
    record = {"id": f"stored-{key}", "candidate_id": key, "headline": title,
              "headline_source": {"page": number, "region_id": head}, "pages": [number], "assets": [],
              "chunks": [{"id": f"chunk-{number}", "position": 1, "pages": [number], "text": body,
                          "source_regions": [{"page": number, "region_id": block}]}]}
    return {"number": number, "articles": [article], "regions": regions}, record


def make_pair(duplicate_text: bool = False, ambiguous: bool = False) -> tuple[dict, dict]:
    page1, record1 = fixture_page(1, TITLE, FIRST + " 2వ పేజీలో...")
    page2, record2 = fixture_page(2, TITLE, FIRST if duplicate_text else SECOND)
    if ambiguous:
        other = deepcopy(page2["articles"][0])
        other["id"] += "-other"
        page2["articles"].append(other)
    collect_jumps(page1)
    collect_jumps(page2)
    record1["chunks"][0]["text"] = page1["articles"][0]["text"]
    pages = [page1, page2]
    mapping = {"pages": pages, "v9_story_links": plan_links(pages)}
    validated = {"articles": [record1, record2], "review": [], "summary": {}, "diagnostics": {}}
    return mapping, validated


class AndhraStoryV9Test(unittest.TestCase):
    def test_page_marker_grammar(self) -> None:
        self.assertEqual(marker_target("విషయం ౩వ పేజీలో...", isolated=False), (3, 6))
        self.assertEqual(marker_target("వివరాలు 11లో", isolated=True), (11, 0))
        self.assertIsNone(marker_target("వివరాలు 11లో", isolated=False))
        self.assertIsNone(marker_target("2026 పేజీలో", isolated=True))
        self.assertIsNone(marker_target("గ్రామంలో 201 మంది", isolated=False))

    def test_navigation_title_is_never_standalone(self) -> None:
        page, _ = fixture_page(1, "వివరాలు 11లో", FIRST)
        page["regions"][0]["bbox_normalized"] = [.1, .12, .2, .14]
        collect_jumps(page)
        self.assertEqual(page["articles"], [])
        self.assertEqual(page["regions"][0]["review_reason"], "page_navigation")
        self.assertNotIn("article_id", page["regions"][1])
        self.assertIsNone(page["story_v9"]["jumps"][0]["article_id"])

    def test_inner_rule_prevents_claiming_next_story(self) -> None:
        page, _ = fixture_page(1, TITLE, FIRST)
        image = Image.new("L", (1000, 1000), 255)
        draw = ImageDraw.Draw(image)
        for y in (110, 185, 400):
            draw.line((90, y, 660, y), fill=10, width=2)
        page["regions"].append({
            "id": "p001-r003", "kind": "text", "text": SECOND,
            "bbox": [330, 230, 620, 370], "bbox_normalized": [.33, .23, .62, .37],
        })
        apply_page(page, image)
        self.assertNotIn("article_id", page["regions"][-1])
        self.assertNotIn("bands", page["story_v9"])

    def test_unique_jump_assembles_both_pages_with_provenance(self) -> None:
        mapping, validated = make_pair()
        self.assertEqual(mapping["v9_story_links"][0]["status"], "confirmed")
        original = deepcopy(validated)
        result = assemble(mapping, validated)
        self.assertEqual(validated, original)
        self.assertEqual(len(result["articles"]), 1)
        story = result["articles"][0]
        self.assertEqual(story["pages"], [1, 2])
        self.assertEqual([c["position"] for c in story["chunks"]], [1, 2])
        self.assertEqual([c["source_regions"][0]["page"] for c in story["chunks"]], [1, 2])
        self.assertEqual(story["continuation_sources"][0]["jump_region_id"], "p001-r002")

    def test_ambiguous_target_preserves_opening_in_review(self) -> None:
        mapping, validated = make_pair(ambiguous=True)
        self.assertEqual(mapping["v9_story_links"][0]["reason"], "ambiguous_or_weak_destination")
        result = assemble(mapping, validated)
        self.assertEqual([a["pages"] for a in result["articles"]], [[2]])
        self.assertEqual(result["review"][0]["validated_fragment"], validated["articles"][0])

    def test_same_body_does_not_get_appended(self) -> None:
        mapping, validated = make_pair(duplicate_text=True)
        result = assemble(mapping, validated)
        self.assertEqual(result["diagnostics"]["story_v9"]["merged_links"], 0)
        self.assertEqual(result["review"][0]["reason"], "continuation_unresolved")

    def test_destination_chunk_requires_consistent_provenance(self) -> None:
        mapping, validated = make_pair()
        validated["articles"][1]["chunks"][0]["source_regions"][0]["page"] = 12
        result = assemble(mapping, validated)
        self.assertEqual(result["diagnostics"]["story_v9"]["merged_links"], 0)

    def test_lost_repaired_block_routes_to_review(self) -> None:
        mapping, validated = make_pair()
        page = mapping["pages"][1]
        article = page["articles"][0]
        missing = deepcopy(page["regions"][-1])
        missing["id"] = "p002-r003"
        page["regions"].append(missing)
        article["block_ids"].append(missing["id"])
        page["story_v9"]["ownership"] = [{"region_id": missing["id"], "article_id": article["id"]}]
        result = assemble(mapping, validated)
        self.assertEqual(result["articles"], [])
        self.assertEqual(result["review"][0]["reason"], "v9_ownership_mismatch")
        self.assertEqual(result["review"][0]["missing_region_ids"], [missing["id"]])
        self.assertEqual(result["diagnostics"]["story_v9"]["held_ownership_mismatches"], 1)

    def test_out_of_range_page_reference_is_held(self) -> None:
        mapping, validated = make_pair()
        mapping["pages"][0]["story_v9"]["jumps"][0]["target_page"] = 35
        mapping["v9_story_links"] = plan_links(mapping["pages"])
        self.assertEqual(mapping["v9_story_links"][0]["reason"], "destination_not_mapped")
        self.assertEqual(assemble(mapping, validated)["diagnostics"]["story_v9"]["held_fragments"], 1)

    def test_cli_verifies_mapping_hash_and_writes_a_separate_report(self) -> None:
        mapping, validated = make_pair()
        mapping["settings"] = {"andhra_prabha_layout_version": 9, "pdf_sha256": "fixture",
                               "parameters": {"andhra_story_v9": 1}}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            map_path = folder / "mapping.json"
            raw_path = folder / "extraction.json"
            out = folder / "extraction-v9.json"
            map_path.write_text(json.dumps(mapping), encoding="utf-8")
            validated["issue"] = {"publisher": "andhra-prabha", "complete": True, "pdf_sha256": "fixture",
                                  "mapping_path": str(map_path), "mapping_sha256": sha256(map_path.read_bytes()).hexdigest()}
            raw_path.write_text(json.dumps(validated), encoding="utf-8")
            original = raw_path.read_bytes()
            command = [sys.executable, str(ROOT / "newspaper-extraction/extract_andhra_v9.py"),
                       "--validated", str(raw_path), "--output", str(out)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(out.read_bytes())["articles"][0]["pages"], [1, 2])
            self.assertEqual(raw_path.read_bytes(), original)
            map_path.write_bytes(map_path.read_bytes() + b"\n")
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("fingerprints differ", failed.stderr)


@unittest.skipUnless(os.environ.get("ANDHRA_V9_REPLAY_DIR"), "archived PDF and mapping fixtures unavailable")
class December2DevelopmentReplay(unittest.TestCase):
    """Render actual archived pages and replay saved detector and OCR regions."""

    def replay(self, edition: str, number: int) -> dict:
        fixtures = Path(os.environ["ANDHRA_V9_REPLAY_DIR"])
        mapping = json.loads((fixtures / f"{edition}-mapping.json").read_bytes())
        pdf = fixtures / f"{edition}.pdf"
        self.assertEqual(sha256(pdf.read_bytes()).hexdigest(), mapping["settings"]["pdf_sha256"])
        page = mapping["pages"][number - 1]
        with pdfium.PdfDocument(pdf) as doc, closing(doc[number - 1]) as raw_page:
            scale = min(mapping["settings"]["parameters"]["dpi"] / 72, 4400 / max(raw_page.get_size()))
            with closing(raw_page.render(scale=scale)) as bitmap:
                image = bitmap.to_pil().convert("RGB")
        apply_page(page, image)
        previous = deepcopy(page)
        apply_page(page, image)
        self.assertEqual(page, previous)
        owners = [rid for article in page["articles"] for rid in article["block_ids"]]
        self.assertEqual(len(set(owners)), len(owners))
        return page

    def test_district_page_20_text_order_and_photo_ownership(self) -> None:
        page = self.replay("district", 20)
        articles = {item["id"]: item for item in page["articles"]}
        police = articles["a-p020-r023"]
        festival = articles["a-p020-r032"]
        self.assertEqual(police["block_ids"], ["p020-r027", "p020-r024", "p020-r026"])
        self.assertIn("201", police["text"])
        self.assertEqual(festival["block_ids"][0], "p020-r048")
        self.assertTrue({"p020-r047", "p020-r031"}.issubset(festival["block_ids"]))
        self.assertNotIn("p020-r030", police["photo_ids"])
        self.assertIn("p020-r030", festival["photo_ids"])
        self.assertNotIn("a-p020-r036", articles)
        self.assertNotIn("9989253970", festival["text"])

    def test_main_page_1_recovers_body_and_marks_pointers(self) -> None:
        page = self.replay("main", 1)
        articles = {item["id"]: item for item in page["articles"]}
        self.assertIn("p001-r207", articles["a-p001-r165"]["block_ids"])
        self.assertNotIn("a-p001-r206", articles)
        aliases = {r["id"]: r for r in page["region_provenance"]["aliases"]}
        self.assertEqual(aliases["p001-r206"]["canonical_region_id"], "p001-r207")
        targets = {row["target_page"] for row in page["story_v9"]["jumps"]}
        self.assertTrue({2, 3, 7}.issubset(targets))
        self.assertNotIn(text_key("35 పేజీలో"), text_key(articles["a-p001-r165"]["text"]))


if __name__ == "__main__":
    unittest.main()
