"""Instrumentation regressions using saved or synthetic OCR data."""

from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# These fixtures exercise grouping only. No detector session is loaded.
sys.modules.setdefault("onnxruntime", ModuleType("onnxruntime"))
from mapping import article_candidates
from audit_regions import UNKNOWN, audit, compare_extraction, compare_mapping


class AuditTests(unittest.TestCase):
    def test_trace_preserves_candidates_and_regions(self):
        regions = [
            {"id": "p001-r001", "kind": "title", "bbox": [20, 40, 300, 75], "text": "First proper heading"},
            {"id": "p001-r002", "kind": "text", "bbox": [20, 87, 300, 180], "text": "First full story."},
            {"id": "p001-r003", "kind": "title", "bbox": [600, 40, 860, 75], "text": "Headline without body"},
            {"id": "p001-r004", "kind": "text", "bbox": [600, 820, 860, 860], "text": "No relevant owner."},
        ]
        untraced, traced = deepcopy(regions), deepcopy(regions)
        first = article_candidates(untraced, 1000, 1000, 1, andhra_prabha=True)
        trace = {"headline_decisions": [], "unassigned_regions": []}
        second = article_candidates(traced, 1000, 1000, 1, andhra_prabha=True, trace=trace)
        self.assertEqual(first, second)
        self.assertEqual(untraced, traced)
        decisions = {r["region_id"]: r for r in trace["headline_decisions"]}
        self.assertEqual(decisions["p001-r003"]["decision"], "no_supported_body")
        self.assertEqual(decisions["p001-r003"]["final_role"], "unassigned")
        self.assertEqual(decisions["p001-r003"]["bbox"], [600, 40, 860, 75])
        causes = {r["region_id"]: r["reason"] for r in trace["unassigned_regions"]}
        self.assertEqual(causes["p001-r003"], "headline_without_supported_body")
        self.assertEqual(causes["p001-r004"], "no_eligible_parent")

    def test_existing_report_leaves_unobserved_cause_unknown(self):
        extraction = {"issue": {}, "articles": [
            {"candidate_id": "a1", "headline_source": {"text_source": "manual"}},
            {"candidate_id": "a2", "headline_source": {"text_source": "tesseract"}},
        ], "review": [{"reason": "unassigned_region", "region": {"page": 1, "region_id": "r9"}}]}
        result = audit(extraction=extraction)["extraction"]
        self.assertEqual(result["accepted_articles_without_recorded_manual_text"], 1)
        self.assertIsNone(result["accepted_manual_panel_articles"])
        self.assertEqual(result["unassigned_table"][0]["cause"], UNKNOWN)

    def test_exact_mapping_trace_supplies_kind_and_cause(self):
        mapping = {"pages": [{"number": 1, "regions": [{"id": "r9", "kind": "caption"}],
                             "decision_trace": {"unassigned_regions": [
                                 {"region_id": "r9", "kind": "caption", "reason": "no_final_caption_owner"}]}}]}
        extraction = {"issue": {}, "articles": [],
                      "review": [{"reason": "unassigned_region", "region": {"page": 1, "region_id": "r9"}}]}
        unassigned = audit(mapping, extraction)["extraction"]["unassigned_table"]
        self.assertEqual(unassigned, [{"page": 1, "kind": "caption", "cause": "no_final_caption_owner", "count": 1}])

    def test_manual_panel_detected_even_when_its_text_comes_from_ocr(self):
        mapping = {"pages": [{"number": 1, "regions": [
            {"id": "r9", "article_id": "manual-a", "text_source": "tesseract"},
        ], "decision_trace": {"manual_panel_article_ids": ["manual-a"]}}]}
        extraction = {"issue": {}, "articles": [
            {"candidate_id": "a1", "chunks": [{"source_regions": [{"region_id": "r9"}]}]},
            {"candidate_id": "a2"},
        ], "review": []}
        result = audit(mapping, extraction)["extraction"]
        self.assertEqual(result["accepted_articles_with_recorded_manual_text"], 0)
        self.assertEqual(result["accepted_manual_panel_articles"], 1)
        self.assertEqual(result["accepted_articles_without_manual_input"], 1)

    def test_mapping_equivalence_ignores_only_trace_on_pages(self):
        off = {"settings": {"pdf_sha256": "same"}, "pages": [{"number": 1, "articles": ["a1"]}]}
        on = deepcopy(off)
        on["pages"][0]["decision_trace"] = {}
        self.assertTrue(compare_mapping(off, on)["same_mapper_output"])
        on["pages"][0]["articles"] = []
        self.assertEqual(compare_mapping(off, on)["changed_pages"], [1])

    def test_extraction_comparison_separates_run_paths_from_content(self):
        first = {"issue": {"pdf_sha256": "same", "mapping_path": "/off/mapping.json"}, "articles": [
            {"id": "old", "candidate_id": "a1",
             "chunks": [{"id": "chunk-old", "text": "article text"}],
             "assets": [{"region_id": "photo1", "file": "/off/images/photo1.jpg"}]}]}
        second = deepcopy(first)
        second["issue"]["mapping_path"] = "/on/mapping.json"
        second["articles"][0]["id"] = "new"
        second["articles"][0]["chunks"][0]["id"] = "chunk-new"
        second["articles"][0]["assets"][0]["file"] = "/on/images/photo1.jpg"
        self.assertTrue(compare_extraction(first, second)["same_accepted_articles"])
        second["articles"][0]["chunks"][0]["text"] = "changed"
        self.assertFalse(compare_extraction(first, second)["same_accepted_articles"])


if __name__ == "__main__":
    unittest.main()
