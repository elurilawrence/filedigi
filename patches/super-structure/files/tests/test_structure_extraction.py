"""Publisher-independent routing, ownership and compatibility checks."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR = ROOT / "article-extractor"
sys.path.insert(0, str(EXTRACTOR))
sys.path.insert(0, str(EXTRACTOR / "newspaper-extraction"))
from assemble import assemble
import extract
import mapping


def region(rid, kind, bbox, text=""):
    return {"id": rid, "kind": kind, "page": 1, "bbox": bbox, "text": text,
            "bbox_normalized": mapping.source_box(1000, 1000, bbox), "layout_score": 0.98}


def columns():
    return [region("h1", "title", [20, 100, 480, 145], "Bridge opening"),
            region("h2", "title", [510, 100, 970, 145], "Hospital opening"),
            region("left", "text", [20, 165, 465, 220], "Bridge opens Monday."),
            region("right", "text", [520, 165, 960, 220], "Hospital opens Friday.")]


class StructureExtraction(unittest.TestCase):
    def test_mixed_body_is_retained_for_review(self):
        rs = columns() + [region("wide", "text", [25, 235, 940, 275], "Mixed detector row")]
        trace = {"headline_decisions": [], "unassigned_regions": []}
        articles = mapping.article_candidates(rs, 1000, 1000, 1, structure=True, trace=trace)
        self.assertEqual([a["block_ids"] for a in articles], [["left"], ["right"]])
        self.assertEqual(rs[-1]["review_reason"], "body_spans_competing_headlines")
        self.assertNotIn("article_id", rs[-1])
        self.assertEqual(trace["unassigned_regions"][-1]["region_id"], "wide")

    def test_wide_article_can_own_both_columns(self):
        rs = columns()
        rs[0]["bbox"][2] = 970
        del rs[1]
        articles = mapping.article_candidates(rs, 1000, 1000, 1, structure=True)
        self.assertEqual([a["block_ids"] for a in articles], [["left", "right"]])

    def test_photo_caption_needs_one_owner_in_both_directions(self):
        left = region("left", "picture", [20, 20, 240, 240])
        right = region("right", "picture", [255, 20, 480, 240])
        cap = region("cap", "caption", [20, 245, 480, 275], "At the ceremony")
        for rs in ([left, right, cap], [right, left, cap]):
            rs = deepcopy(rs)
            mapping.link_unique_captions(rs, 1000)
            self.assertEqual(rs[-1]["review_reason"], "ambiguous_photo_caption")
            self.assertFalse(any("caption_id" in r for r in rs))
        rs = deepcopy([left, cap, {**cap, "id": "other"}])
        mapping.link_unique_captions(rs, 1000)
        self.assertNotIn("caption_id", rs[0])
        self.assertTrue(all(r["review_reason"] == "ambiguous_photo_caption" for r in rs[1:]))
        rs = deepcopy([{**left, "article_id": "a"}, cap])
        mapping.link_unique_captions(rs, 1000)
        self.assertEqual((rs[0]["caption_id"], rs[1]["photo_id"], rs[1]["article_id"]), ("cap", "left", "a"))

    def test_caption_does_not_cross_an_explicit_owner(self):
        photo = {**region("p", "picture", [20, 20, 240, 240]), "article_id": "a"}
        caption = {**region("c", "caption", [20, 245, 240, 275], "Old caption"), "article_id": "b"}
        mapping.link_unique_captions([photo, caption], 1000)
        self.assertNotIn("caption_id", photo)
        self.assertEqual(caption["article_id"], "b")

    def test_metadata_uses_detected_role_and_position(self):
        rs = [region("title", "title", [10, 10, 250, 60], "Circulation improves"),
              region("footer", "page_footer", [10, 905, 250, 980], "Daily desk"),
              region("center", "page_header", [10, 500, 250, 580], "Another heading")]
        mapping.flag_non_editorial(rs, 1000, 1000, structure=True)
        self.assertNotIn("review_reason", rs[0])
        self.assertEqual(rs[1]["review_reason"], "publisher_metadata")
        self.assertNotIn("review_reason", rs[2])

    def test_pdf_mapping_to_assembly_is_invariant_to_source_name(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            src = base / "issue.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=1000, height=1000)
            writer.write(src)
            params = dict(layout_mode="structure", start_page=1, max_pages=None, dpi=72,
                          threshold=0.35, languages="eng", overlays=False)
            detections = columns()
            detections.append(region("wide", "text", [25, 235, 940, 275], "Mixed detector row"))
            pages, stories = [], []
            def read_crop(image, r, languages, *, line_boxes):
                line_boxes.append({"text": r["text"], "bbox": r["bbox"], "confidence": 95})
                return r["text"], 95, False
            with ExitStack() as stack:
                stack.enter_context(patch.object(mapping, "detect", side_effect=lambda *a, **kw: deepcopy(detections)))
                stack.enter_context(patch.object(mapping, "recognize", side_effect=read_crop))
                stack.enter_context(patch.object(mapping, "reviewed_andhra_page", side_effect=AssertionError))
                stack.enter_context(patch.dict(os.environ, {"ARTICLE_ANDHRA_STORY_V9": "1", "ARTICLE_CONTINUITY": "1"}))
                for name in ("eenadu", "andhra-prabha", "Test source C"):
                    issue = dict(publisher=name, kind="main", edition="District", issue_date="2026-01-01")
                    plan = mapping.prepare_issue(src, issue, base, params)
                    self.assertEqual(plan.settings["parameters"], params)
                    mapping.run_page(plan, 1)
                    page = mapping.read_json(plan.checkpoint(1))
                    self.assertTrue(mapping.page_is_complete(plan, page, 1))
                    mapping.finish_issue(plan, {1: page})
                    report = assemble(plan.target)
                    self.assertEqual(report["issue"]["publisher"], name)
                    self.assertEqual([r["reason"] for r in report["review"]], ["body_spans_competing_headlines"])
                    self.assertTrue(all(r.get("ocr_lines") for r in page["regions"]))
                    pages.append(page)
                    stories.append([(a["headline"], [c["text"] for c in a["chunks"]]) for a in report["articles"]])
            self.assertEqual(pages[0], pages[1])
            self.assertEqual(pages[1], pages[2])
            self.assertEqual(stories, [[("Bridge opening", ["Bridge opens Monday."]),
                                        ("Hospital opening", ["Hospital opens Friday."])]] * 3)
            legacy_params = {k:v for k,v in params.items() if k != "layout_mode"}
            legacy = mapping.prepare_issue(src, issue, base, legacy_params)
            self.assertNotEqual(legacy.destination, plan.destination)
            self.assertNotIn("structure_layout_version", legacy.settings)

    def test_cli_preserves_default_parameters_and_propagates_structure(self):
        with tempfile.TemporaryDirectory() as temp:
            pdf = Path(temp) / "test.pdf"
            model = Path(temp) / "model.onnx"
            pdf.touch()
            model.touch()
            with ExitStack() as stack:
                stack.enter_context(patch.object(extract, "file_hash", return_value=extract.MODEL_SHA256))
                stack.enter_context(patch.object(extract.shutil, "which", return_value="tesseract"))
                languages = extract.subprocess.CompletedProcess([], 0, stdout="Languages\ntel\neng\n")
                stack.enter_context(patch.object(extract.subprocess, "run", return_value=languages))
                run = stack.enter_context(patch.object(extract, "map_issues", return_value=0))
                for flags in ([], ["--layout-mode", "legacy"], ["--layout-mode", "structure"]):
                    with patch.object(sys, "argv", ["extract.py", str(pdf), "--model", str(model), *flags]):
                        self.assertEqual(extract.main(), 0)
                    params = run.call_args.args[2]
                    if "structure" in flags:
                        self.assertEqual(params["layout_mode"], "structure")
                    else:
                        self.assertNotIn("layout_mode", params)

    def test_legacy_mapping_keeps_original_assembly_behavior(self):
        rs = columns()
        rs[0]["bbox_normalized"] = [0.02, 0.02, 0.48, 0.07]
        rs[0]["text"] = "Circulation improves"
        articles = mapping.article_candidates(rs, 1000, 1000, 1)
        data = {"settings": {"pdf_sha256": "abc", "issue": {"publisher": "test", "kind": "main",
                "edition": "Test", "issue_date": "2026-01-01"}}, "source_pdf": "test.pdf",
                "summary": {"source_pages": 1}, "pages": [{"number": 1, "regions": rs, "articles": articles}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mapping.json"
            path.write_text(json.dumps(data))
            self.assertEqual(len(assemble(path)["articles"]), 1)
            data["settings"]["parameters"] = {"layout_mode": "structure"}
            path.write_text(json.dumps(data))
            self.assertEqual(len(assemble(path)["articles"]), 2)


if __name__ == "__main__":
    unittest.main()
