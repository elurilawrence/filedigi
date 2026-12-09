"""V15 tests: actual PDF geometry, source slices, polygons, graph, frozen runner."""
from __future__ import annotations
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import shutil
import sys
import unittest
import pymupdf

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from andhra_reconstruction_v14 import Provenance,EvidenceOnly
from andhra_panel_v14_2 import PrintedPanelEvidence
from andhra_polygon_v15 import (
    grid_box,polygon_union,exact_line_offsets,LineIndex,geometry_conflict,
    graph_order,graph_reconstruct,mapping_graph,deduplicate,reorder,
    complete,slice_id,normalized_tokens,ocr_lines_for_region,
)
from enable_andhra_v15_line_capture import patched,OLD,ANCHOR,NEW
from run_andhra_polygon_v15 import run
from run_andhra_reconstruction_v14 import atomic,read,fingerprint

HEAD="పాఠశాలలో కొత్త తరగతులు"
BODY="విద్యార్థులకు పుస్తకాలను అందించారు."
OTHER="గ్రామంలో వైద్య శిబిరాన్ని నిర్వహించారు."


def region(rid,text,box,lines,page=1,kind="text"):
    return {"id":rid,"page":page,"kind":kind,"text":text,"bbox_normalized":box,
            "ocr_lines":[{"text":t,"bbox":[round(x*1000) for x in b],"confidence":92} for t,b in lines]}


def src(r):
    return {"region_id":r["id"],"page":r["page"],"bbox_normalized":r["bbox_normalized"]}


def article(cid,h,rs,recovery=False):
    a={"id":"id-"+cid,"candidate_id":cid,"headline":h["text"],"headline_source":src(h),"pages":[1],
       "assets":[],"chunks":[{"id":f"{cid}-{i}","position":i+1,"subheading":None,"text":r["text"],
                 "source_regions":[{**src(r),"start":0,"end":len(r["text"])}],"pages":[1]} for i,r in enumerate(rs)]}
    if recovery:a["v13_recovery_provenance"]={"fixture":True}
    return a


def report(rows):
    return {"issue":{},"articles":rows,"review":[],"summary":{},"diagnostics":{}}


class Yes(EvidenceOnly):
    name="test-confirmation"
    def coherent(self,*args):return "coherent"
    def same_story(self,*args):return "same_story"
    def order(self,*args):return "reorder"


class PolygonTest(unittest.TestCase):
    def test_l_shape_and_disconnected(self):
        p=polygon_union([(0,0,100,100),(100,0,200,30),(300,0,350,50)])
        self.assertEqual(len(p["coordinates"]),2)
        self.assertAlmostEqual(p["area_normalized"],15500/10**12)
        self.assertGreater(len(p["coordinates"][0][0]),5)

    def test_hole_and_no_double_count(self):
        p=polygon_union([(0,0,100,20),(0,80,100,100),(0,20,20,80),(80,20,100,80),(0,0,100,20)])
        self.assertEqual(len(p["coordinates"]),1)
        self.assertEqual(len(p["coordinates"][0]),2)
        self.assertAlmostEqual(p["area_normalized"],6400/10**12)

    def test_touching_corner_separate_polygons(self):
        p=polygon_union([(0,0,10,10),(10,10,20,20)])
        self.assertEqual(len(p["coordinates"]),2)

    def test_area_matches_independent_raster(self):
        rng=random.Random(15)
        for _ in range(150):
            boxes=[tuple(sorted(rng.sample(range(21),2))+sorted(rng.sample(range(21),2))) for _ in range(7)]
            boxes=[(x,y,X,Y) for x,X,y,Y in boxes]
            expected=sum(any(a<=x<c and b<=y<d for a,b,c,d in boxes) for x in range(20) for y in range(20))
            try:p=polygon_union(boxes)
            except ValueError as e:
                self.assertIn(str(e),["self-touching ambiguous polygon boundary","unresolved polygon hole"])
                continue
            self.assertAlmostEqual(p["area_normalized"],expected/10**12)

    def test_exact_offsets_preserve_numbers_and_diacritics(self):
        text="తెలుగు  1,031\nపాఠం"
        self.assertEqual(exact_line_offsets(text,[{"text":"తెలుగు 1,031"},{"text":"పాఠం"}]),[(0,text.index("\n")),(text.index("\n")+1,len(text))])
        self.assertIsNone(exact_line_offsets(text,[{"text":"తెలుగు 1,081"},{"text":"పాఠం"}]))
        self.assertIsNone(exact_line_offsets(text,[{"text":"పాఠం"},{"text":"తెలుగు 1,031"}]))


class LineGraphTest(unittest.TestCase):
    def setUp(self):
        self.doc=pymupdf.open();self.doc.new_page(width=1000,height=1000)
        self.index=LineIndex(self.doc,{1:[1000,1000]})
        self.h1=region("h1",HEAD,[.08,.08,.42,.14],[(HEAD,[.10,.09,.4,.12])],kind="title")
        self.h2=region("h2","వైద్య శిబిరం",[.58,.08,.92,.14],[("వైద్య శిబిరం",[.6,.09,.9,.12])],kind="title")
        self.r1=region("b1",BODY,[.08,.18,.92,.45],[(BODY,[.1,.2,.4,.23])])
        self.r2=region("b2",OTHER,[.08,.18,.92,.45],[(OTHER,[.6,.2,.9,.23])])
        self.a=article("a",self.h1,[self.r1]);self.b=article("b",self.h2,[self.r2],True)
        self.base=Provenance("baseline","base",{r["id"]:r for r in [self.h1,self.r1]})
        self.rec=Provenance("recovery","rec",{r["id"]:r for r in [self.h2,self.r2]})
        self.maps={"baseline":self.base,"retry":self.base,"recovery":self.rec}

    def tearDown(self):self.doc.close()

    def test_disjoint_lines_clear_false_rectangular_conflict(self):
        self.assertEqual(geometry_conflict(self.a,self.b,self.maps,self.index),(False,"disjoint_exact_multipolygons"))

    def test_source_verified_candidate_recovered_only_after_semantic_confirm(self):
        original=report([self.a]);snapshot=deepcopy(original)
        panel=PrintedPanelEvidence(self.doc,"main")
        rejected=graph_reconstruct(original,[self.b],self.maps,self.index,panel,EvidenceOnly())
        self.assertEqual(len(rejected["articles"]),1)
        accepted=graph_reconstruct(original,[self.b],self.maps,self.index,panel,Yes())
        self.assertEqual({a["candidate_id"] for a in accepted["articles"]},{"a","b"})
        self.assertEqual(original,snapshot)
        self.assertEqual(len(accepted["diagnostics"]["v15_reconstruction"]["ownership"][0]["rectangle_false_conflicts"]),1)

    def test_same_printed_line_blocks_independent_articles(self):
        self.r2["ocr_lines"]=[{"text":BODY,"bbox":[100,200,400,230]}];self.r2["text"]=BODY
        self.b=article("b",self.h2,[self.r2],True)
        self.assertTrue(geometry_conflict(self.a,self.b,self.maps,self.index)[0])

    def test_stale_ocr_lines_cannot_clear_rectangles(self):
        self.r2["text"]+=" 123"
        self.b=article("b",self.h2,[self.r2],True)
        self.assertEqual(geometry_conflict(self.a,self.b,self.maps,self.index),(True,"rectangle_fallback_incomplete_line_evidence"))

    def test_partial_source_slice_cannot_create_full_line(self):
        s={**src(self.r1),"start":2,"end":len(BODY)}
        self.assertFalse(self.index.slice(self.base,s).exact)

    def test_duplicate_printed_line_removed_with_provenance(self):
        r=deepcopy(self.r1);r["id"]="duplicate";self.base.regions[r["id"]]=r
        original=article("a",self.h1,[self.r1,r])
        fixed,e=deduplicate(original,self.base,self.index)
        self.assertEqual(e["status"],"deduplicated")
        self.assertEqual(len(fixed["chunks"]),1)
        self.assertEqual(e["removed"][0]["source"]["region_id"],"duplicate")
        self.assertEqual(e["removed"][0]["text"],BODY)
        self.base.verify(fixed)

    def test_same_text_at_different_locations_not_duplicate(self):
        r=deepcopy(self.r1);r["id"]="repeat";r["ocr_lines"][0]["bbox"]=[100,270,400,300]
        self.base.regions[r["id"]]=r
        a=article("a",self.h1,[self.r1,r])
        self.assertIsNone(deduplicate(a,self.base,self.index)[1])

    def test_graph_disambiguates_vertical_arrangement(self):
        r=region("lower",OTHER,[.08,.18,.92,.45],[(OTHER,[.1,.31,.4,.34])])
        self.base.regions[r["id"]]=r
        a=article("a",self.h1,[r,self.r1])
        result,e=reorder(a,self.base,self.index,Yes())
        self.assertEqual(e["status"],"reordered")
        self.assertEqual(result["chunks"][0]["text"],BODY)
        self.base.verify(result)

    def test_exact_reversed_lines_inside_one_region_are_reordered(self):
        t=OTHER+"\n"+BODY
        r=region("reverse",t,[.08,.18,.92,.45],[(OTHER,[.1,.31,.4,.34]),(BODY,[.1,.2,.4,.23])])
        self.base.regions[r["id"]]=r
        a=article("a",self.h1,[r]);result,e=reorder(a,self.base,self.index,Yes())
        self.assertEqual(e["status"],"reordered")
        self.assertEqual(normalized_tokens(result["chunks"][0]["text"]),normalized_tokens(BODY+" "+OTHER))
        self.assertEqual(len(result["chunks"][0]["source_regions"]),2)
        self.base.verify(result)

    def test_wrong_line_order_with_semantic_veto_unchanged(self):
        class Veto(Yes):
            def order(self,*args):return "uncertain"
        r=region("reverse",OTHER+"\n"+BODY,[.08,.18,.92,.45],[(OTHER,[.1,.31,.4,.34]),(BODY,[.1,.2,.4,.23])])
        self.base.regions[r["id"]]=r
        a=article("a",self.h1,[r]);result,e=reorder(a,self.base,self.index,Veto())
        self.assertEqual(result,a);self.assertEqual(e["reason"],"semantic_order_not_confirmed")

    def test_graph_exports_source_offsets_and_polygons(self):
        graph=mapping_graph(report([self.a,self.b]),self.maps,self.index,"hash")
        self.assertEqual(len(graph["articles"]),2)
        for a in graph["articles"]:
            self.assertTrue(a["exact_text_geometry"])
            self.assertTrue(a["pages"][0]["text_multipolygon"]["coordinates"])
        self.assertEqual(len(graph["ownership_edges"]),4)
        self.assertEqual(len({e["line_id"] for e in graph["ownership_edges"]}),4)

    def test_graph_flags_shared_physical_line_ownership(self):
        self.r2["ocr_lines"]=[{"text":BODY,"bbox":[100,200,400,230]}];self.r2["text"]=BODY
        graph=mapping_graph(report([self.a,article("b",self.h2,[self.r2],True)]),self.maps,self.index,"hash")
        self.assertTrue(any(x["reason"]=="multi_article_printed_line_claim" for x in graph["review"]))

    def test_competing_recovery_claims_are_held(self):
        other=deepcopy(self.b);other["candidate_id"]="another";other["id"]="another"
        p=PrintedPanelEvidence(self.doc,"main")
        o=graph_reconstruct(report([self.a]),[self.b,other],self.maps,self.index,p,Yes())
        self.assertEqual(len(o["articles"]),1)
        self.assertTrue(all(x["status"]=="held" for x in o["diagnostics"]["v15_reconstruction"]["ownership"]))


class NativeAndRunner(unittest.TestCase):
    def test_native_unicode_exact_alignment(self):
        with pymupdf.open() as d:
            p=d.new_page(width=1000,height=1000)
            p.insert_text((100,200),"Alpha printed line")
            b=p.get_text("dict")["blocks"][0]["lines"][0]["bbox"]
            r={"id":"native","page":1,"kind":"text","text":"Alpha printed line","text_source":"pdf",
               "bbox_normalized":[.05,.15,.5,.25]}
            s=Provenance("base","d",{"native":r});idx=LineIndex(d,{1:[1000,1000]})
            f=idx.region(s,r);self.assertTrue(f.exact)
            self.assertTrue(f.lines[0]["id"].startswith("p001-native-"))

    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract not installed")
    def test_actual_ocr_tsv_source_coordinates(self):
        with pymupdf.open() as d:
            p=d.new_page(width=600,height=800);p.insert_text((90,180),"Alpha printed line",fontsize=23)
            r={"id":"ocr","page":1,"kind":"text","text":"Alpha printed line","bbox_normalized":[.12,.17,.75,.27],"text_source":"tesseract"}
            rows=ocr_lines_for_region(p,r,[1800,2400],"eng",20)
            self.assertIsNotNone(exact_line_offsets(r["text"],rows))
            s=Provenance("base","d",{"ocr":r});idx=LineIndex(d,{1:[1800,2400]},ocr_budget=1,languages="eng",timeout=20)
            self.assertTrue(idx.region(s,r).exact)
            self.assertEqual(idx.stats["ocr_replays"],1)

    def test_native_declared_without_text_binding_not_exact(self):
        with pymupdf.open() as d:
            p=d.new_page(width=1000,height=1000);p.insert_text((100,200),"Legacy code")
            b=p.get_text("dict")["blocks"][0]["lines"][0]["bbox"]
            r={"id":"native","page":1,"kind":"text","text":BODY,"text_source":"tesseract",
               "bbox_normalized":[.05,.15,.5,.25],"source_native_lines":[{"block":0,"line":0,"bbox_pdf_points":list(b)}]}
            s=Provenance("base","d",{"native":r});idx=LineIndex(d,{1:[1000,1000]})
            f=idx.region(s,r);self.assertEqual(f.quality,"native_declared_geometry");self.assertFalse(f.exact)

    def test_surgical_capture_patch(self):
        text="def page():\n    "+OLD+"\n\ndef prepare_issue():\n"+ANCHOR+"\n"
        result=patched(text);self.assertIn(NEW,result);self.assertEqual(patched(result),result)
        with self.assertRaises(ValueError):patched("def other(): pass")

    def fixture(self,root):
        editions={};outputs={}
        for kind in ("main","district"):
            d=root/kind;d.mkdir()
            pdf=d/"source.pdf"
            with pymupdf.open() as doc:
                for _ in range(3):doc.new_page(width=1000,height=1000)
                doc.save(pdf)
            digest=fingerprint(pdf)
            issue={"publisher":"andhra-prabha","kind":kind,"edition":kind,"issue_date":"2026-12-03",
                   "source_pdf":str(pdf),"pdf_sha256":digest,"source_pages":3,"mapped_pages":3,"complete":True}
            h=region("h",HEAD,[.08,.08,.45,.14],[(HEAD,[.1,.09,.4,.12])],kind="title")
            b=region("b",BODY,[.08,.18,.45,.45],[(BODY,[.1,.2,.4,.23])])
            a=article("a",h,[b])
            m={"settings":{"pdf_sha256":digest,"issue":{k:issue[k] for k in ("publisher","kind","edition","issue_date")}},
               "pages":[{"number":n,"size":[1000,1000],"regions":[h,b] if n==1 else [],"articles":[]} for n in (1,2,3)]}
            manifest={}
            for key in ("baseline_mapping","ocr_retry_mapping","recovery_mapping"):
                path=d/key/"mapping.json";atomic(path,m);manifest[key]=str(path);manifest[key+"_sha256"]=fingerprint(path)
            r=report([a]);r["issue"]={**issue,"mapping_sha256":manifest["baseline_mapping_sha256"],"v13_provenance_manifest":manifest}
            fp=d/"extraction-v13.json";atomic(fp,r)
            editions[kind]={"edition":kind,"pdf":str(pdf),"pdf_sha256":digest,"source_pages":3,"evaluation_pages":[1,2,3]}
            outputs[kind]={"v13":{"path":str(fp),"sha256":fingerprint(fp)}}
        atomic(root/"plan.json",{"version":"fresh-v13.1","issue_date":"2026-12-03","editions":editions})
        atomic(root/"outputs-lock.json",{"plan_sha256":fingerprint(root/"plan.json"),"outputs":outputs})

    def test_frozen_runner_exact_resume_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"v13";root.mkdir();out=Path(tmp)/"v15";self.fixture(root)
            before=fingerprint(root/"outputs-lock.json")
            r=run(root,out,date(2026,12,3),EvidenceOnly(),0,"eng",10)
            self.assertEqual(r["scope"],"development_replay")
            self.assertEqual(r["editions"]["main"]["exact_line_mapped_articles"],1)
            self.assertEqual(r["status"],"pending_reference")
            self.assertEqual(fingerprint(root/"outputs-lock.json"),before)
            self.assertEqual(run(root,out,date(2026,12,3),EvidenceOnly(),0,"eng",10),r)
            (out/"main"/"mapping-v15.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"hash differs"):
                run(root,out,date(2026,12,3),EvidenceOnly(),0,"eng",10)


if __name__=="__main__":unittest.main()
