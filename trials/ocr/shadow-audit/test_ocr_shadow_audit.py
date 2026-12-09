from pathlib import Path
from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch
import ocr_shadow_audit as a
import ocr_challenger as o


def ok(text, score=.95):
    return {"status":"ok","text":text,"engine_confidence":score,"seconds":.1}


def skipped():
    return {"status":"not_needed","text":None,"seconds":0}


class Classification(unittest.TestCase):
    def test_agreement_not_automatically_called_accuracy(self):
        r=a.classify({"mapped_text":"equal"},ok("equal"),skipped())
        self.assertEqual(r["status"],"mapped_paddle_agree")
        self.assertIsNone(r["proposal"])
        self.assertFalse(r["requires_review"])

    def test_two_engine_numeric_change_is_proposal_only(self):
        r=a.classify({"mapped_text":"175 to 2638"},ok("175 to 263"),ok("175 to 263"))
        self.assertTrue(r["numeric_disagreement"])
        self.assertTrue(r["requires_review"])
        self.assertEqual(r["status"],"two_engines_propose_change")
        self.assertEqual(r["proposal"],"175 to 263")

    def test_two_ocr_engines_disagree_no_correction(self):
        r=a.classify({"mapped_text":"amount 30"},ok("amount 80"),ok("amount 50"))
        self.assertEqual(r["status"],"unresolved_disagreement")
        self.assertIsNone(r["proposal"])

    def test_paddle_wrong_even_when_high_confidence(self):
        r=a.classify({"mapped_text":"amount 30"},ok("amount 80"),ok("amount 30"))
        self.assertEqual(r["status"],"best_supports_mapped")
        self.assertTrue(r["numeric_disagreement"])

    def test_agreement_on_very_short_or_low_confidence_not_enough(self):
        for p,b in [(ok("x"),ok("x")),(ok("amount 40",.55),ok("amount 40"))]:
            self.assertIsNone(a.classify({"mapped_text":"amount 30"},p,b)["proposal"])

    def test_independent_engine_only_called_on_disagreement(self):
        sample={"image":"a.png","mapped_text":"same"}
        with patch.object(a,"safe_read",return_value=ok("same")) as read:
            a.examine(sample,Path("."),object(),object())
            self.assertEqual(read.call_count,1)
        with patch.object(a,"safe_read",side_effect=[ok("changed"),ok("same")]) as read:
            a.examine(sample,Path("."),object(),object())
            self.assertEqual(read.call_count,2)

    def test_missing_inference_stays_review(self):
        r=a.classify({"mapped_text":"amount 30"},{"status":"failed","text":None},ok("amount 30"))
        self.assertTrue(r["requires_review"])
        self.assertIsNone(r["proposal"])

    def test_invalid_score_is_failure(self):
        r=a.safe_read(lambda _:{"text":"x","engine_confidence":1.5},Path("."))
        self.assertEqual(r["status"],"failed")


class AuditCoverage(unittest.TestCase):
    def fixture(self,root):
        pdf=root/"x.pdf";pdf.write_bytes(b"%PDF-source")
        box=[10,10,80,30]
        region={"id":"r","page":1,"bbox":box,"kind":"text","text":"amount 30","text_source":"tesseract",
                "ocr_lines":[{"bbox":box,"text":"amount 30","confidence":85}]}
        head={**region,"id":"h","kind":"section_header","bbox":[10,0,80,9],"text":"Headline",
              "ocr_lines":[{"bbox":[10,0,80,9],"text":"Headline","confidence":90}]}
        issue={"publisher":"new","kind":"main","edition":"sample","issue_date":"2026-12-07"}
        mapping={"settings":{"pdf_sha256":o.digest(pdf),"issue":issue},"source_pdf":str(pdf),
                 "pages":[{"number":1,"size":[100,100],"regions":[region,head]}]}
        path=root/"mapping.json";o.write(path,mapping)
        extraction={"issue":{**issue,"pdf_sha256":o.digest(pdf),"mapping_sha256":o.digest(path)},
                    "articles":[{"candidate_id":"a","headline":"Headline",
                        "headline_source":{"region_id":"h","bbox":head["bbox"],"page":1},
                        "chunks":[{"text":"amount 30","source_regions":[{"region_id":"r","page":1,
                                   "bbox":box,"start":0,"end":9}]}],"assets":[]}]}
        o.write(root/"extraction.json",extraction)
        return path

    def test_map_hash_and_source_text_checked(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=self.fixture(root)
            m,e,r,owners=a.accepted_sources(path)
            self.assertEqual(len(a.accepted_pool(m,r,owners)[0]),2)
            e["articles"][0]["chunks"][0]["text"]="wrong"
            o.write(root/"extraction.json",e)
            with self.assertRaisesRegex(ValueError,"chunk differs"):
                a.accepted_sources(path)
            e["issue"]["mapping_sha256"]="stale"
            o.write(root/"extraction.json",e)
            with self.assertRaisesRegex(ValueError,"exact source mapping"):
                a.accepted_sources(path)

    def test_bounded_audit_numeric_first(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.fixture(Path(d))
            m,e,r,owners=a.accepted_sources(path)
            pool,gaps=a.accepted_pool(m,r,owners)
            self.assertEqual(gaps,[])
            self.assertEqual(a.choose_audit_lines(pool,1)[0]["region_id"],"r")
            self.assertEqual(len(a.choose_audit_lines(pool,0)),2)

    def test_review_source_mismatch_does_not_become_publishable(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.fixture(Path(d))
            m,e,r,owners=a.accepted_sources(path)
            r["r"]["text"]="different"
            pool,gaps=a.accepted_pool(m,r,owners)
            self.assertEqual(len(pool),1)
            self.assertEqual(gaps[0]["reason"],"region_line_text_mismatch")

    def test_multiowner_skipped_and_reported(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.fixture(Path(d))
            m,e,r,owners=a.accepted_sources(path)
            owners["r"].add("another")
            pool,gaps=a.accepted_pool(m,r,owners)
            self.assertEqual(len(pool),1)
            self.assertEqual(gaps[0]["reason"],"multiple_accepted_article_owners")


if __name__=="__main__":
    unittest.main()
