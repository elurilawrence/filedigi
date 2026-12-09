"""V14.2 printed-frame, nested-heading and source-bound number regression tests.

All fixtures are generated in memory and independent of the December 3 issue.
No network calls, gold labels, newspaper-specific coordinates or model weights.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pymupdf
from andhra_panel_v14_2 import PrintedPanelEvidence, read_rules
from andhra_reconstruction_v14 import (
    LocalOllama, OwnershipRejected, ownership_evidence, reconstruct, preserve_assets,
)
from test_andhra_reconstruction_v14 import (
    BODY, TITLE, FakeModel, article, chunk, fixture, region, report,
)


class ConfirmedSemantic(FakeModel):
    def coherent(self, *args):
        return "coherent"


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.doc = pymupdf.open()
        for _ in range(4):
            self.doc.new_page(width=1000, height=1000)
        self.doc[3].draw_rect(pymupdf.Rect(90, 90, 650, 730),
                             color=(0, 0, 0), width=.5)
        self.panel = PrintedPanelEvidence(self.doc, "main")
        self.old, self.new, self.maps = fixture()

    def tearDown(self):
        self.doc.close()

    def add_body(self, a, name, rid, box, text):
        r = region(rid, 4, box, text)
        self.maps[name].regions[rid] = r
        a["chunks"].append(chunk(rid, [r], len(a["chunks"])+1))
        return r

    def test_actual_stroked_rule_not_filled_rectangle(self):
        self.doc[3].draw_rect(pymupdf.Rect(700,100,980,700),
                              color=None, fill=(.5,.5,.5))
        rules = read_rules(self.doc[3])
        self.assertEqual(len(rules.frames), 1)
        self.assertEqual(rules.frames[0], (.09,.09,.65,.73))

    def test_foreign_whole_slice_removed_and_audited(self):
        r = self.add_body(self.new, "recovery", "foreign",
                          [.7,.75,.9,.9], "Unrelated printed report")
        clean, proof = self.panel.prepare(self.new, {"old":self.old}, self.maps)
        self.assertEqual([x["source"]["region_id"] for x in proof["excluded"]], ["foreign"])
        self.assertEqual(proof["excluded"][0]["text"],r["text"])
        self.assertNotIn(r["text"]," ".join(c["text"] for c in clean["chunks"]))
        self.maps["recovery"].verify(clean, assets=True)
        self.assertEqual(len(self.new["chunks"]),4)

    def test_crossing_frame_routes_to_review(self):
        self.add_body(self.new, "recovery", "crosses",
                      [.5,.65,.8,.85], "Boundary crosses a source region")
        with self.assertRaisesRegex(ValueError, "crosses certified"):
            self.panel.prepare(self.new, {"old":self.old}, self.maps)
        result = reconstruct(report([self.old]), [self.new], self.maps, ConfirmedSemantic(), self.panel)
        self.assertEqual(result["articles"], [self.old])

    def test_trim_requires_semantic_coherence(self):
        self.add_body(self.new,"recovery","foreign",[.7,.75,.9,.9],"Other story")
        a=reconstruct(report([self.old]),[self.new],self.maps,FakeModel(),self.panel)
        self.assertEqual(a["articles"],[self.old])
        b=reconstruct(report([self.old]),[self.new],self.maps,ConfirmedSemantic(),self.panel)
        self.assertEqual([x["candidate_id"] for x in b["articles"]],["new"])
        self.assertTrue(any(x["reason"]=="v14_2_excluded_foreign_source_regions" for x in b["review"]))

    def test_partition_existing_foreign_slice_retained_in_review(self):
        self.add_body(self.new,"recovery","foreign-new",[.7,.75,.9,.9],"Other story")
        self.add_body(self.old,"baseline","foreign-old",[.7,.75,.9,.9],"Other story")
        result=reconstruct(report([self.old]),[self.new],self.maps,ConfirmedSemantic(),self.panel)
        self.assertEqual([x["candidate_id"] for x in result["articles"]],["new"])
        excluded=next(x["excluded"] for x in result["review"] if x["reason"]=="v14_2_old_foreign_source_regions")
        self.assertEqual(excluded[0]["text"],"Other story")
        self.assertEqual(excluded[0]["source"]["region_id"],"foreign-old")
        self.assertEqual(next(x["validated_fragment"] for x in result["review"]
                              if x["reason"]=="v14_superseded_source_duplicate"),self.old)

    def nested_fixture(self):
        h=region("nested-h",4,[.12,.17,.55,.195],"ఉపాధ్యాయుల సమావేశం","title")
        self.maps["baseline"].regions[h["id"]]=h
        old=article("nested",h,[self.maps["baseline"].regions["old-b"]])
        return old

    def test_nested_heading_requires_printed_parent_and_semantics(self):
        old=self.nested_fixture()
        ev=ownership_evidence(old,self.new,self.maps["baseline"],self.maps["recovery"],self.panel)
        self.assertEqual(ev["heading_relationship"],"nested_subheading")
        result=reconstruct(report([old]),[self.new],self.maps,ConfirmedSemantic(),self.panel)
        self.assertEqual(result["articles"][0]["candidate_id"],"new")
        self.assertEqual(result["articles"][0]["v14_2_nested_sections"][0]["nested_headline"],old["headline"])
        veto=reconstruct(report([old]),[self.new],self.maps,FakeModel("different_story"),self.panel)
        self.assertEqual(veto["articles"],[old])

    def test_nested_without_physical_evidence_is_held(self):
        old=self.nested_fixture()
        doc=pymupdf.open()
        try:
            for _ in range(4):doc.new_page(width=1000,height=1000)
            p=PrintedPanelEvidence(doc,"main")
            with self.assertRaisesRegex(OwnershipRejected,"no coincident"):
                ownership_evidence(old,self.new,self.maps["baseline"],self.maps["recovery"],p)
        finally:doc.close()

    def test_large_standalone_headline_cannot_be_nested(self):
        old=self.nested_fixture()
        old["headline_source"]["bbox_normalized"]=[.12,.15,.55,.195]
        self.maps["baseline"].regions["nested-h"]["bbox_normalized"]=[.12,.15,.55,.195]
        self.assertIsNone(self.panel.nested(old,self.new,self.maps["baseline"],self.maps["recovery"]))

    def test_photo_outside_parent_frame_holds(self):
        self.add_body(self.new,"recovery","foreign",[.7,.75,.9,.9],"Other story")
        r=region("foreign-photo",4,[.72,.76,.88,.88],"","picture")
        self.maps["recovery"].regions[r["id"]]=r
        self.new["assets"]=[{"region_id":r["id"],"page":4,"bbox_normalized":r["bbox_normalized"]}]
        with self.assertRaisesRegex(ValueError,"photo ownership"):
            self.panel.prepare(self.new,{"old":self.old},self.maps)

    def numeric_fixture(self):
        t="వరుసగా జరిగిన ఎన్నికలలో మొత్తం పోలింగ్ కేంద్రాల సంఖ్య 1,081 అని అధికారులు వెల్లడించారు. ఇతర ప్రాంతాలలో కూడా పోలింగ్ ఏర్పాట్లు చేశారు."
        u=t.replace("1,081","1,031")
        for n,a,text,rid,j in [("baseline",self.old,t,"old-b",0),("recovery",self.new,u,"new-b",1)]:
            self.maps[n].regions[rid]["text"]=text
            a["chunks"][j]["text"]=text
            a["chunks"][j]["source_regions"][0]["end"]=len(text)
        return t,u

    def test_numeric_proof_requires_unique_aligned_native_token(self):
        self.numeric_fixture()
        self.panel.tokens[4]=[("1,031",(.2,.30,.25,.32),("font","glyphs",1))]
        ev=ownership_evidence(self.old,self.new,self.maps["baseline"],self.maps["recovery"],self.panel)
        proof=ev["numeric_disagreement_certificates"][0]
        self.assertEqual(proof["old_ocr"],"1,081")
        self.assertEqual(proof["retained_source_number"],"1,031")
        self.assertEqual(proof["page"],4)
        self.assertIn("1,081",self.old["chunks"][0]["text"])
        self.assertEqual(ev["unresolved_printed_numbers"],{})

    def test_numeric_no_native_proof_or_wrong_location_or_ambiguity(self):
        self.numeric_fixture()
        for tokens in ([], [("1,031",(.8,.3,.85,.32),("elsewhere",))],
                       [("1,031",(.2,.30,.25,.32),("a",)),("1,031",(.2,.35,.25,.37),("b",))]):
            self.panel.tokens[4]=tokens
            with self.subTest(tokens=tokens),self.assertRaisesRegex(OwnershipRejected,"numbers"):
                ownership_evidence(self.old,self.new,self.maps["baseline"],self.maps["recovery"],self.panel)

    def test_local_llm_receives_contested_body_not_unrelated_lead(self):
        # Place the disputed chunk between long front and ending chunks.
        self.new["chunks"][0]["text"]="unrelated lead " * 400
        self.new["chunks"][-1]["text"]="unrelated ending " * 400
        m=object.__new__(LocalOllama)
        with patch.object(m,"_chat",return_value={"decision":"same_story","old_id":"old","new_id":"new"}) as call:
            self.assertEqual(m.same_story(self.old,self.new,{}),"same_story")
        data=call.call_args.args[1]
        self.assertEqual(data["new_body"],BODY)
        self.assertNotIn("unrelated lead",data["new_body"])

    def test_photo_caption_dictionary_alias_is_preserved(self):
        old_asset={"page":4,"region_id":"old-photo","bbox_normalized":[.2,.25,.4,.45],
                   "caption":{"text":"ప్రభుత్వ పాఠశాల","region_id":"old-caption"}}
        new_asset={**old_asset,"region_id":"new-photo","caption":{"text":"ప్రభుత్వ పాఠశాల","region_id":"new-caption"}}
        self.old["assets"]=[old_asset];self.new["assets"]=[new_asset]
        result=preserve_assets(self.new,[(self.old,self.maps["baseline"])],self.maps["recovery"])
        self.assertEqual(len(result["assets"]),1)
        self.assertEqual(result["v14_photo_aliases"][0]["alias"],old_asset)
        self.old["assets"][0]["caption"]["text"]="Different printed caption"
        with self.assertRaisesRegex(ValueError,"captions conflict"):
            preserve_assets(self.new,[(self.old,self.maps["baseline"])],self.maps["recovery"])

    def test_contained_photo_crops_not_silently_discarded(self):
        self.old["assets"]=[{"page":4,"region_id":"old-photo","bbox_normalized":[.2,.25,.4,.45]}]
        self.new["assets"]=[{"page":4,"region_id":"new-photo","bbox_normalized":[.1,.25,.4,.45]}]
        with self.assertRaisesRegex(ValueError,"uncertain overlapping photo crop"):
            preserve_assets(self.new,[(self.old,self.maps["baseline"])],self.maps["recovery"])


if __name__=="__main__":
    unittest.main()
