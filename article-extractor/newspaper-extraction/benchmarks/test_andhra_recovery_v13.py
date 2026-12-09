"""V13 safety and assembly regressions; no reference transcripts or network required."""
import sys,unittest
from pathlib import Path
from copy import deepcopy

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from andhra_recovery_v13 import (lead_relationship, clean_continuation_text, column_groups,
                                 body_lines, create_recovery_mapping, proposal_records)
from andhra_validation_v13 import (verify_fragment,assemble_continuation,merge_one,reconcile_retry,
                                   assemble_recovery,trim_marker)
from andhra_outline_v13 import repair_certified_numbers
from andhra_glyph_v12 import SourceToken,Observation,Evidence,DIGIT_GLYPHS


def region(rid,page,kind,text,box,owner):
    return {"id":rid,"page":page,"kind":kind,"text":text,"bbox_normalized":box,"bbox":box,
            "article_id":owner,"ocr_confidence":90.,"text_source":"tesseract"}


def candidate(head,body,cid,page):
    return {"id":cid,"page":page,"headline":head["text"],"headline_region_id":head["id"],
            "block_ids":[body["id"]],"photo_ids":[],"text":body["text"]}


def accepted(head,body,cid,page):
    return {"id":"hash-"+cid,"candidate_id":cid,"headline":head["text"],
            "headline_source":{"region_id":head["id"],"page":page,"bbox_normalized":head["bbox_normalized"]},
            "pages":[page],"assets":[],"chunks":[{"id":"chunk-"+cid,"position":1,"subheading":None,
            "text":body["text"],"pages":[page],"source_regions":[{"region_id":body["id"],"page":page,
            "bbox_normalized":body["bbox_normalized"],"start":0,"end":len(body["text"])}]}]}


def fixture():
    title="క్వాంటం కంప్యూటర్లలో భద్రత ఎంత?"
    first=region("p001-z0001",1,"title",title,[.1,.1,.5,.16],None)
    h=region("p007-z0001",7,"title",title,[.1,.1,.5,.16],"a-p007-z0001")
    b=region("p007-z0002",7,"text","ఇది పూర్తిగా పత్రికలో ఉన్న అసలు వార్త. పరిశోధన వివరాలు చాలా ఉన్నాయి.",
             [.1,.2,.5,.7],"a-p007-z0001")
    c=candidate(h,b,"a-p007-z0001",7)
    a=accepted(h,b,c["id"],7)
    link={"source":{"id":"a-p001-z0001","page":1,"anchor":first["id"],"body":False},
          "target":{"id":c["id"],"page":7,"anchor":h["id"],"body":True},
          "marker":{"value":7,"pixel_votes":[7,7]},"raw_similarity":1.}
    return {r["id"]:r for r in (first,h,b)},{c["id"]:c},{a["candidate_id"]:a},link


def report(records):
    return {"issue":{"id":"issue","complete":True},"articles":list(records),"review":[],
            "summary":{"articles_ready":len(records),"chunks":len(records),"photos":0,"review_items":0},
            "diagnostics":{}}


class RecoveryTests(unittest.TestCase):
    def test_pointer_only(self):
        self.assertEqual(lead_relationship("","పేజీ వార్త"),"pointer_only")
    def test_repeat(self):
        text="అసలు పత్రికలో ప్రచురించబడిన పూర్తి వార్త వివరాలు. " * 3
        self.assertEqual(lead_relationship(text,text+"మరొక పేరా"),"repeated_lead")
    def test_prefix(self):
        text="(మొదటిపేజీ తరువాయి) సమాచారం కొనసాగుతుంది."
        self.assertEqual(clean_continuation_text(text),("సమాచారం కొనసాగుతుంది.",True))
    def test_guntur_byline(self):
        ls=[{"block":3,"font":"AP020-Normal","size":11,"raw":"abc"},
            {"block":3,"font":"Mudrika-5","size":11,"raw":"def"},
            {"block":4,"font":"AP020-Normal","size":11,"raw":"ghi"}]
        self.assertEqual(body_lines(ls),ls[:2])
    def test_column_short_line(self):
        rows=[{"box":(10,10,100,20)},{"box":(55,21,100,31)},
              {"box":(121,10,211,20)},{"box":(121,21,211,31)}]
        self.assertEqual([len(g) for g in column_groups(rows)],[2,2])
    def test_complete_validated_fragment(self):
        regions,candidates,accepted_rows,link=fixture()
        cid=link["target"]["id"]
        self.assertTrue(verify_fragment(accepted_rows[cid],candidates[cid],regions))
    def test_missing_body_rejected(self):
        regions,candidates,accepted_rows,link=fixture()
        cid=link["target"]["id"];r=accepted_rows[cid]
        r["chunks"][0]["source_regions"][0]["end"]-=5
        self.assertFalse(verify_fragment(r,candidates[cid],regions))
    def test_body_text_must_match_source(self):
        regions,candidates,accepted_rows,link=fixture();cid=link["target"]["id"]
        accepted_rows[cid]["chunks"][0]["text"]="Fabricated text"
        self.assertFalse(verify_fragment(accepted_rows[cid],candidates[cid],regions))
    def test_rejected_target_not_promoted(self):
        regions,candidates,_,link=fixture()
        new,reason=assemble_continuation(link,{},candidates,regions,{"id":"i"})
        self.assertIsNone(new);self.assertIn("not_validated",reason)
    def test_pointer_assembly_keeps_both_provenances(self):
        regions,candidates,accepted_rows,link=fixture()
        new,reason=assemble_continuation(link,accepted_rows,candidates,regions,{"id":"i"})
        self.assertEqual(reason,"validated_continuation")
        self.assertEqual(new["pages"],[1,7]);self.assertEqual(new["candidate_id"],"a-p001-z0001")
        self.assertEqual(new["headline_source"]["page"],1)
        self.assertEqual(new["chunks"][0]["source_regions"][0]["page"],7)
    def test_wrong_marker_rejected(self):
        regions,candidates,accepted_rows,link=fixture();link["marker"]["value"]=8
        self.assertIsNone(assemble_continuation(link,accepted_rows,candidates,regions,{"id":"i"})[0])
    def test_ambiguous_duplicate_preserves_baseline(self):
        regions,candidates,accepted_rows,link=fixture()
        old=deepcopy(next(iter(accepted_rows.values())))
        newer=deepcopy(old);newer["candidate_id"]="new"
        newer["headline"]="సంబంధం లేని వార్త"
        rows={old["candidate_id"]:old}
        self.assertFalse(merge_one(rows,newer,[],[]))
        self.assertEqual(list(rows.values()),[old])
    def test_verified_duplicate_retired_only_with_source_coverage(self):
        regions,candidates,accepted_rows,link=fixture()
        old=next(iter(accepted_rows.values()))
        new,_=assemble_continuation(link,accepted_rows,candidates,regions,{"id":"i"})
        rows={old["candidate_id"]:old};review=[]
        self.assertTrue(merge_one(rows,new,[],review))
        self.assertEqual(list(rows),[new["candidate_id"]]);self.assertEqual(review[0]["reason"],"v13_superseded_duplicate")
    def test_numeric_retry_requires_exact_source_and_observed_alternative(self):
        raw="1.71"; ident=("district",10,0,0,0,0,len(raw))
        t=SourceToken(ident,raw,(0,0,20,10),tuple(DIGIT_GLYPHS[c] for c in raw))
        e=Evidence({"text":"రూ.1.1"},[{"text":"రూ.1.1","confidence":78}],{0:t},
                   {ident:[Observation("base_best","రూ.1.71",91)]})
        self.assertEqual(repair_certified_numbers([e]),1)
        self.assertEqual(e.current[0]["text"],"రూ.1.71")
        self.assertEqual(e.changes[0]["source_raw"],raw)
    def test_uncertified_or_unobserved_number_not_changed(self):
        raw="1.71"; ident=("district",10,0,0,0,0,len(raw))
        t=SourceToken(ident,raw,(0,0,20,10),tuple(DIGIT_GLYPHS[c] for c in raw))
        e=Evidence({"text":"రూ.1.1"},[{"text":"రూ.1.1","confidence":78}],{0:t},{ident:[]})
        self.assertEqual(repair_certified_numbers([e]),0)
        self.assertEqual(e.current[0]["text"],"రూ.1.1")
    def test_retry_failed_keeps_v12(self):
        _,_,accepted_rows,_=fixture()
        baseline=report(accepted_rows.values())
        self.assertEqual(reconcile_retry(baseline,report([]),set(accepted_rows))["articles"],baseline["articles"])
    def test_retry_same_id_wrong_owner_keeps_v12(self):
        _,_,accepted_rows,_=fixture()
        baseline=report(accepted_rows.values());bad=deepcopy(baseline)
        bad["articles"][0]["chunks"][0]["source_regions"][0]["region_id"]="wrong"
        self.assertEqual(reconcile_retry(baseline,bad,set(accepted_rows))["articles"],baseline["articles"])


from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from run_andhra_recovery_v13 import (scope_report,verified_extract,resume_prepared,
    save_prepared,prepared_paths)
from benchmark_layout import fingerprint,write_json


class ScopeResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.pdf=self.root/"source.pdf";self.pdf.write_bytes(b"fixture PDF")
        self.issue={"publisher":"andhra-prabha","edition":"Ananthapuram Main",
                    "kind":"main","issue_date":"2026-12-02"}
        self.base={"settings":{"pdf_sha256":fingerprint(self.pdf),"issue":self.issue,
            "glyph_layout_version":12,"glyph_v11_mapping_sha256":"v11","parameters":{}},
            "source_pdf":str(self.pdf),"summary":{"source_pages":2},
            "pages":[{"number":1,"size":[100,200],"regions":[],"articles":[]},
                     {"number":2,"size":[100,200],"regions":[{"id":"p002-r1","text":"first",
                      "article_id":"a-p002-r1"}],"articles":[{"id":"a-p002-r1","text":"first",
                      "block_ids":["p002-r1"]}]}]}
        self.mapping=deepcopy(self.base)
        self.mapping["settings"]["recovery_layout_version"]=13
        self.mapping["settings"]["parameters"]["andhra_recovery_v13"]=1
        self.mapping["v13_links"]=[]
        self.path=self.root/"mapping.json";write_json(self.path,self.mapping)
        self.raw={"issue":{**self.issue,"mapping_sha256":fingerprint(self.path),
            "pdf_sha256":fingerprint(self.pdf),"source_pages":2,"mapped_pages":2,"complete":False},
            "articles":[{"candidate_id":"a-p002-r1","pages":[2]}],"diagnostics":{}}

    def test_all_pages_scoped_incomplete_is_allowed(self):
        scope=scope_report(self.mapping,self.raw,self.path,isolated=True)
        self.assertEqual(scope["intentionally_empty_pages"],[1])
        self.assertFalse(scope["validator_complete"])
        self.assertFalse(self.raw["issue"]["complete"])

    def test_full_issue_incomplete_not_allowed(self):
        with self.assertRaisesRegex(ValueError,"incomplete"):
            scope_report(self.mapping,self.raw,self.path)

    def test_mismatched_mapping_hash_rejected_even_for_scope(self):
        bad=deepcopy(self.raw);bad["issue"]["mapping_sha256"]="wrong"
        with self.assertRaisesRegex(ValueError,"mapping SHA-256 mismatch"):
            scope_report(self.mapping,bad,self.path,isolated=True)

    def test_mismatched_pdf_rejected(self):
        bad=deepcopy(self.raw);bad["issue"]["pdf_sha256"]="wrong"
        with self.assertRaisesRegex(ValueError,"PDF SHA-256 mismatch"):
            scope_report(self.mapping,bad,self.path,isolated=True)

    def test_missing_page_rejected(self):
        bad=deepcopy(self.raw);bad["issue"]["mapped_pages"]=1
        with self.assertRaisesRegex(ValueError,"page inventory"):
            scope_report(self.mapping,bad,self.path,isolated=True)

    def test_unknown_candidate_rejected(self):
        bad=deepcopy(self.raw);bad["articles"][0]["candidate_id"]="unknown"
        with self.assertRaisesRegex(ValueError,"unexpected"):
            scope_report(self.mapping,bad,self.path,isolated=True)

    def test_wrong_page_candidate_rejected(self):
        bad=deepcopy(self.raw);bad["articles"][0]["pages"]=[1]
        with self.assertRaisesRegex(ValueError,"wrong-page"):
            scope_report(self.mapping,bad,self.path,isolated=True)

    def test_non_recovery_mapping_cannot_use_scope_exception(self):
        bad=deepcopy(self.mapping);bad["settings"].pop("recovery_layout_version")
        write_json(self.path,bad);self.raw["issue"]["mapping_sha256"]=fingerprint(self.path)
        with self.assertRaisesRegex(ValueError,"isolated V13"):
            scope_report(bad,self.raw,self.path,isolated=True)

    def test_resume_uses_exact_cached_raw_without_new_validator(self):
        rawpath=self.root/"extraction.json";write_json(rawpath,self.raw)
        original=fingerprint(rawpath)
        with patch("run_andhra_recovery_v13.subprocess.run") as run:
            returned=verified_extract(self.mapping,self.path,self.root,SimpleNamespace(resume=True))
            run.assert_not_called()
        self.assertFalse(returned["issue"]["complete"])
        self.assertEqual(fingerprint(rawpath),original)
        self.assertEqual(returned["diagnostics"]["v13_scope_validation"]["intentionally_empty_pages"],[1])

    def test_legacy_resume_keeps_existing_map_bytes(self):
        mpath=self.root/"v12.json";fpath=self.root/"v12-final.json"
        write_json(mpath,self.base);write_json(fpath,{"fixture":True})
        item={"kind":"main","mapping":self.base,"mapping_path":mpath,"final_path":fpath,
              "digest":fingerprint(self.pdf),"pdf":self.pdf,"sample":{2}}
        args=SimpleNamespace(output=self.root/"validation")
        retry=deepcopy(self.base);retry["settings"]["outline_layout_version"]=13
        retry["pages"][1]["regions"][0]["text"]="corrected"
        retry["pages"][1]["regions"][0]["v13_outline"]={"original_text":"first","changes":[{"before":"first","after":"corrected"}]}
        retry["pages"][1]["articles"][0]["text"]="corrected"
        rpath,cpath,meta=prepared_paths(item,args)
        write_json(rpath,retry);write_json(cpath,self.mapping)
        original=(fingerprint(rpath),fingerprint(cpath))
        prep=resume_prepared(item,args)
        self.assertEqual(prep["changed"],{"a-p002-r1"})
        self.assertTrue(prep["resumed"])
        save_prepared(prep,args)
        self.assertEqual((fingerprint(rpath),fingerprint(cpath)),original)
        self.assertTrue(meta.is_file())
        self.assertTrue(resume_prepared(item,args)["resumed"])
        changed=deepcopy(retry);changed["pages"][1]["regions"][0]["text"]="unaudited"
        write_json(rpath,changed)
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            resume_prepared(item,args)


if __name__=="__main__":unittest.main()
