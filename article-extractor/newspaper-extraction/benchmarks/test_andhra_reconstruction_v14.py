"""V14 deterministic, model-contract and frozen-input tests (no network/weights)."""
from __future__ import annotations
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import json
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from andhra_reconstruction_v14 import (
    Provenance, EvidenceOnly, LocalOllama, area, union_area, page_coverage,
    ownership_evidence, reconstruct, reorder_article, visual_order, rect,
    textual_coverage, numbers
)
from run_andhra_reconstruction_v14 import atomic, fingerprint, frozen_inputs, load_maps, run

TITLE="ప్రభుత్వ పాఠశాలల్లో నూతన తరగతి గదులు"
BODY="అమరావతి: ప్రభుత్వ పాఠశాలల్లో విద్యార్థులకు కొత్త తరగతి గదులను ఏర్పాటు చేశారు. విద్యాశాఖ మంత్రి కార్యక్రమాన్ని ప్రారంభించారు. ప్రతి పాఠశాలకు 25 పుస్తకాలను అందించారు."
LEAD="రాష్ట్రంలో విద్యా సదుపాయాలను మెరుగుపరిచేందుకు అధికారులు చర్యలు చేపట్టారు."
LAST="గ్రామీణ ప్రాంతాల్లో విద్యార్థులకు ఈ కార్యక్రమం ఎంతో ఉపయోగపడుతుందని తెలిపారు."


def region(rid,page,box,text,kind="text"):
    return {"id":rid,"page":page,"bbox_normalized":list(box),"text":text,"kind":kind}


def src(r):
    return {"region_id":r["id"],"page":r["page"],"bbox_normalized":r["bbox_normalized"]}


def chunk(cid,rs,pos=1):
    return {"id":cid,"position":pos,"subheading":None,"text":"\n\n".join(r["text"] for r in rs),
            "pages":sorted({r["page"] for r in rs}),"source_regions":[{**src(r),"start":0,"end":len(r["text"])} for r in rs]}


def article(cid,head,rs,**extra):
    return {"id":"article-"+cid,"candidate_id":cid,"headline":head["text"],"headline_source":src(head),
             "pages":sorted({head["page"],*(r["page"] for r in rs)}),"assets":[],
             "chunks":[chunk("chunk-"+cid,[r],i) for i,r in enumerate(rs,1)],**extra}


def fixture():
    old_h=region("old-h",4,[.1,.1,.6,.15],TITLE,"title")
    old_b=region("old-b",4,[.1,.2,.6,.6],BODY)
    new_h=region("new-h",1,[.1,.1,.6,.15],TITLE,"title")
    dest_h=region("dest-h",4,[.1,.1,.6,.15],TITLE,"title")
    new_l=region("new-l",1,[.1,.2,.6,.3],LEAD)
    new_b=region("new-b",4,[.1,.2,.6,.6],BODY)
    new_e=region("new-e",4,[.1,.61,.6,.7],LAST)
    old=article("old",old_h,[old_b])
    new=article("new",new_h,[new_l,new_b,new_e],v13_recovery_provenance={"test":True},
                continuation_sources=[{"destination_headline_source":src(dest_h)}])
    base=Provenance("baseline","base-sha",{r["id"]:r for r in [old_h,old_b]})
    rec=Provenance("recovery","recovery-sha",{r["id"]:r for r in [new_h,dest_h,new_l,new_b,new_e]})
    maps={"baseline":base,"retry":base,"recovery":rec}
    return old,new,maps


def report(rows):
    return {"issue":{"id":"test"},"articles":rows,
            "review":[{"reason":"v13_conflicting_existing_story","article_id":"new"}],
            "summary":{},"diagnostics":{}}


class FakeModel:
    name="test-model"
    def __init__(self,decision="same_story",order="reorder"):
        self.decision,self.order_decision=decision,order
    def same_story(self,*args):return self.decision
    def order(self,*args):return self.order_decision


class VisualAndOwnershipTests(unittest.TestCase):
    def test_union_never_double_counts(self):
        a=(0.,0.,.5,.5)
        self.assertAlmostEqual(union_area([a,a]),area(a))
        self.assertEqual(page_coverage([(1,a)],[(1,a),(1,a),(2,a)])[1],1.0)

    def test_invalid_bbox(self):
        for x in [[0,0,0,1],[0,0,1,2],[0,0,float("inf"),1]]:
            with self.assertRaises(ValueError):rect(x)

    def test_duplicate_is_promoted_with_target_head(self):
        old,new,maps=fixture();baseline=report([old]);snapshot=deepcopy(baseline)
        result=reconstruct(baseline,[new],maps,EvidenceOnly())
        self.assertEqual(baseline,snapshot)
        self.assertEqual([a["candidate_id"] for a in result["articles"]],["new"])
        self.assertEqual(result["articles"][0]["chunks"],new["chunks"])
        self.assertEqual(result["articles"][0]["pages"],[1,4])
        self.assertEqual(result["review"][0]["v14_resolution"]["status"],"resolved")
        self.assertEqual(result["review"][-1]["validated_fragment"],old)

    def test_distinct_front_and_destination_title(self):
        old,new,maps=fixture()
        maps["recovery"].regions["new-h"]["text"]="విద్యార్థులకు మరిన్ని సదుపాయాలు"
        new["headline"]=maps["recovery"].regions["new-h"]["text"]
        self.assertEqual(reconstruct(report([old]),[new],maps,EvidenceOnly())["articles"][0]["candidate_id"],"new")

    def test_missing_printed_number_holds(self):
        old,new,maps=fixture()
        maps["recovery"].regions["new-b"]["text"]=BODY.replace("25","26")
        new["chunks"][1]["text"]=BODY.replace("25","26")
        result=reconstruct(report([old]),[new],maps,FakeModel())
        self.assertEqual(result["articles"],[old])
        self.assertIn("numbers",result["diagnostics"]["v14_reconstruction"]["ownership"][0]["reason"])

    def test_fabrication_holds_even_when_model_says_yes(self):
        old,new,maps=fixture();new["chunks"][1]["text"]="fabricated"
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_wrong_source_offsets_hold(self):
        old,new,maps=fixture();new["chunks"][1]["source_regions"][0]["end"]-=7
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_extra_page_holds(self):
        old,new,maps=fixture();old["pages"].append(7)
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_model_veto(self):
        old,new,maps=fixture()
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel("different_story"))["articles"],[old])

    def test_different_head_geometry_holds(self):
        old,new,maps=fixture()
        other=[.7,.1,.9,.15]
        old["headline_source"]["bbox_normalized"]=other;maps["baseline"].regions["old-h"]["bbox_normalized"]=other
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_heading_gate_retains_geometry_diagnostics(self):
        old,new,maps=fixture()
        other=[.7,.1,.9,.15]
        old["headline_source"]["bbox_normalized"]=other
        maps["baseline"].regions["old-h"]["bbox_normalized"]=other
        result=reconstruct(report([old]),[new],maps,FakeModel())
        row=result["diagnostics"]["v14_reconstruction"]["ownership"][0]
        self.assertEqual(row["reason"],"no coincident printed headline")
        proof=row["conflicts"][0]["evidence"]
        self.assertEqual(proof["body_page_visual_coverage"][4],1.0)
        self.assertTrue(proof["coincidence_required"])
        self.assertEqual(len(proof["candidate_heading_comparisons"]),2)
        self.assertEqual(result["articles"],[old])

    def test_different_story_with_same_topic_holds(self):
        old,new,maps=fixture();other=BODY[:35]+" మరో ప్రాంతంలో పలు సమస్యలపై చర్చించారు."
        old["chunks"][0]["text"]=other
        old["chunks"][0]["source_regions"][0]["end"]=len(other)
        maps["baseline"].regions["old-b"]["text"]=other
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_competing_proposals_are_atomic(self):
        old,new,maps=fixture();other=deepcopy(new);other["candidate_id"]="other"
        result=reconstruct(report([old]),[new,other],maps,FakeModel())
        self.assertEqual(result["articles"],[old])
        self.assertEqual({a["reason"] for a in result["diagnostics"]["v14_reconstruction"]["ownership"]},{"competing_recovery_claims"})

    def test_second_conflict_blocks_all_retirements(self):
        old,new,maps=fixture();other=deepcopy(old);other["candidate_id"]="other"
        h=region("other-h",4,[.7,.1,.9,.15],"సంబంధం లేని వార్త","title")
        maps["baseline"].regions[h["id"]]=h;other["headline_source"]=src(h);other["headline"]=h["text"]
        self.assertEqual(reconstruct(report([old,other]),[new],maps,FakeModel())["articles"],[old,other])

    def test_photo_provenance_preserved(self):
        old,new,maps=fixture()
        photo=region("photo",4,[.1,.7,.4,.8],"","picture")
        maps["baseline"].regions["photo"]=photo;old["assets"]=[{**src(photo),"file":"old-photo.jpg"}]
        result=reconstruct(report([old]),[new],maps,FakeModel())["articles"][0]
        self.assertEqual(result["assets"],old["assets"])
        self.assertEqual(result["v14_asset_source_mapping_sha256"]["photo"],"base-sha")

    def test_same_photo_different_region_is_canonicalized(self):
        old,new,maps=fixture()
        photo=region("old-photo",4,[.1,.7,.4,.8],"","picture")
        photo2=region("new-photo",4,[.1,.7,.4,.8],"","picture")
        maps["baseline"].regions["old-photo"]=photo
        maps["recovery"].regions["new-photo"]=photo2
        old["assets"]=[{**src(photo),"file":"old.jpg","caption":None}]
        new["assets"]=[{**src(photo2),"file":"new.jpg","caption":None}]
        result=reconstruct(report([old]),[new],maps,FakeModel())["articles"][0]
        self.assertEqual(len(result["assets"]),1)
        self.assertEqual(result["v14_photo_aliases"][0]["alias"]["region_id"],"old-photo")

    def test_missing_subheading_holds(self):
        old,new,maps=fixture();old["chunks"][0]["subheading"]="ప్రత్యేక సమాచారం"
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_native_line_conflict_holds(self):
        old,new,maps=fixture()
        maps["baseline"].regions["old-b"]["source_native_lines"]=[{"block":1,"line":0}]
        maps["recovery"].regions["new-b"]["source_native_lines"]=[{"block":2,"line":0}]
        self.assertEqual(reconstruct(report([old]),[new],maps,FakeModel())["articles"],[old])

    def test_source_number_and_text_evidence(self):
        old,new,maps=fixture();proof=ownership_evidence(old,new,maps["baseline"],maps["recovery"])
        self.assertEqual(proof["min_text_coverage"],1.0)
        self.assertEqual(numbers(BODY),{"25":1})
        self.assertAlmostEqual(textual_coverage(BODY,BODY+" "+LAST),1.0)


def ordering_fixture():
    h=region("h",2,[.1,.05,.5,.1],TITLE,"title")
    a=region("r-top",2,[.1,.2,.5,.3],LEAD)
    b=region("r-bottom",2,[.1,.4,.5,.5],LAST)
    record=article("r",h,[b,a])
    s=Provenance("baseline","m",{r["id"]:r for r in [h,a,b]})
    return record,s,a,b


class ReadingOrderTests(unittest.TestCase):
    def test_same_column_reordered_and_source_verified(self):
        article,source,a,b=ordering_fixture()
        result,event=reorder_article(article,source,EvidenceOnly())
        self.assertEqual(event["status"],"reordered")
        self.assertEqual(result["chunks"][0]["text"],LEAD)
        self.assertEqual(result["chunks"][1]["text"],LAST)
        source.verify(result)
        self.assertEqual([c["position"] for c in result["chunks"]],[1,2])

    def test_within_single_chunk_region_permutation(self):
        a,s,top,bottom=ordering_fixture()
        a["chunks"]=[chunk("combo",[bottom,top])]
        new,event=reorder_article(a,s,FakeModel())
        self.assertEqual(event["after"],["r-top","r-bottom"])
        self.assertEqual(new["chunks"][0]["text"],LEAD+"\n\n"+LAST)
        s.verify(new)

    def test_ambiguous_regions_held(self):
        a,s,top,bottom=ordering_fixture();bottom["bbox_normalized"]=[.15,.22,.55,.4]
        a["chunks"][0]["source_regions"][0]["bbox_normalized"]=bottom["bbox_normalized"]
        new,event=reorder_article(a,s,FakeModel())
        self.assertEqual(a,new)
        self.assertEqual(event["reason"],"ambiguous_visual_order")

    def test_model_veto_preserves_exact_order(self):
        a,s,_,_=ordering_fixture()
        self.assertEqual(reorder_article(a,s,FakeModel(order="uncertain"))[0],a)

    def test_structured_subheading_not_reordered(self):
        a,s,_,_=ordering_fixture();a["chunks"][0]["subheading"]="వివరాలు"
        self.assertEqual(reorder_article(a,s,FakeModel())[0],a)

    def test_ambiguous_semantic_permutation_can_fix_visual_violation(self):
        a,s,top,bottom=ordering_fixture()
        c=region("r-other",2,[.65,.75,.95,.85],BODY)
        s.regions[c["id"]]=c
        a["chunks"].append(chunk("chunk-extra",[c],3))
        class Suggest(FakeModel):
            def suggest_order(self,article,units,edges):
                return ["r-top","r-bottom","r-other"]
        new,event=reorder_article(a,s,Suggest())
        self.assertEqual(event["status"],"reordered")
        self.assertEqual(new["chunks"][0]["text"],LEAD)
        self.assertEqual(new["chunks"][-1]["text"],BODY)
        s.verify(new)

    def test_ambiguous_semantic_only_route_to_review(self):
        a,s,top,bottom=ordering_fixture()
        c=region("r-other",2,[.65,.75,.95,.85],BODY)
        s.regions[c["id"]]=c
        a["chunks"]=[chunk("a",[top]),chunk("b",[bottom],2),chunk("c",[c],3)]
        class Suggest(FakeModel):
            def suggest_order(self,article,units,edges):
                return ["r-other","r-top","r-bottom"]
        new,event=reorder_article(a,s,Suggest())
        self.assertEqual(new,a)
        self.assertEqual(event["reason"],"semantic_order_only_no_visual_violation")

    def test_cross_page_order_unchanged(self):
        a,s,_,_=ordering_fixture();a["pages"]=[1,2]
        self.assertEqual(reorder_article(a,s,FakeModel())[0],a)

    def test_multicolumn_evidence_only_holds(self):
        a,s,top,bottom=ordering_fixture()
        bottom["bbox_normalized"]=[.6,.2,.95,.3]
        a["chunks"][0]["source_regions"][0]["bbox_normalized"]=bottom["bbox_normalized"]
        self.assertEqual(reorder_article(a,s,EvidenceOnly())[0],a)
        new,event=reorder_article(a,s,FakeModel())
        self.assertEqual(event["status"],"reordered")
        self.assertEqual(new["chunks"][0]["text"],LEAD)


class ModelContractTests(unittest.TestCase):
    def model(self):
        with patch.object(LocalOllama,"_request",return_value={"models":[{"name":"tiny:local","size":100000001,"digest":"d"}]}):
            return LocalOllama("tiny:local")
    def test_wrong_ids_rejected(self):
        old,new,maps=fixture();m=self.model()
        with patch.object(m,"_chat",return_value={"decision":"same_story","old_id":"fake","new_id":"new"}):
            self.assertEqual(m.same_story(old,new,{}),"uncertain")
    def test_valid_decision(self):
        old,new,maps=fixture();m=self.model()
        with patch.object(m,"_chat",return_value={"decision":"same_story","old_id":"old","new_id":"new"}):
            self.assertEqual(m.same_story(old,new,{}),"same_story")
    def test_hallucinated_region_and_duplicate_rejected(self):
        m=self.model();a,s,_,_=ordering_fixture()
        units=[{"id":"r-bottom","text":LAST},{"id":"r-top","text":LEAD}]
        for order in [["invented","r-top"],["r-top","r-top"],["r-bottom","r-top"]]:
            with patch.object(m,"_chat",return_value={"decision":"reorder","order":order}):
                self.assertEqual(m.order(a,units,["r-top","r-bottom"]),"uncertain")
    def test_model_not_available_fails_closed(self):
        with patch.object(LocalOllama,"_request",return_value={"models":[]}):
            with self.assertRaises(ValueError):LocalOllama("not-installed")
    def test_cloud_model_rejected(self):
        with self.assertRaises(ValueError):LocalOllama("model:cloud")
    def test_unavailable_model_midrun_holds(self):
        old,new,maps=fixture();m=self.model()
        with patch.object(m,"_request",side_effect=OSError("timeout")):
            self.assertEqual(m.same_story(old,new,{}),"uncertain")
    def test_qwen_thinking_is_disabled_and_response_budget_raised(self):
        old,new,maps=fixture();m=self.model()
        reply={"done":True,"done_reason":"stop","message":{"content":json.dumps(
            {"decision":"same_story","old_id":"old","new_id":"new"})},"eval_count":28}
        with patch.object(m,"_request",return_value=reply) as request:
            self.assertEqual(m.same_story(old,new,{}),"same_story")
            payload=request.call_args.args[1]
            self.assertIs(payload["think"],False)
            self.assertGreaterEqual(payload["options"]["num_predict"],1024)
            self.assertIn("schema",payload["messages"][0]["content"])

    def test_empty_content_with_thinking_retried_not_parsed(self):
        old,new,maps=fixture();m=self.model()
        first={"done":True,"done_reason":"length","message":{"thinking":"reasoning only","content":""},"eval_count":1024}
        second={"done":True,"done_reason":"stop","message":{"content":json.dumps(
            {"decision":"same_story","old_id":"old","new_id":"new"})}}
        with patch.object(m,"_request",side_effect=[first,second]) as request:
            self.assertEqual(m.same_story(old,new,{}),"same_story")
            self.assertEqual(request.call_count,2)
            self.assertEqual(request.call_args.args[1]["options"]["num_predict"],2048)
        self.assertEqual(m.events[0]["content_chars"],0)
        self.assertGreater(m.events[0]["thinking_chars"],0)
        self.assertEqual(m.events[0]["done_reason"],"length")
        self.assertEqual(m.calls,2)

    def test_invalid_ids_in_json_retry_then_hold(self):
        old,new,maps=fixture();m=self.model()
        bad={"done":True,"done_reason":"stop","message":{"content":json.dumps(
            {"decision":"same_story","old_id":"invented","new_id":"new"})}}
        with patch.object(m,"_request",return_value=bad):
            self.assertEqual(m.same_story(old,new,{}),"uncertain")
        self.assertEqual([e["status"] for e in m.events],["failed","failed"])
        self.assertIn("enumeration",m.events[0]["error"])

    def test_reasoning_never_used_as_decision(self):
        old,new,maps=fixture();m=self.model()
        response={"done":True,"done_reason":"stop","message":{"thinking":json.dumps(
            {"decision":"same_story","old_id":"old","new_id":"new"}),"content":""}}
        with patch.object(m,"_request",return_value=response):
            self.assertEqual(m.same_story(old,new,{}),"uncertain")

    def test_transport_failure_does_not_retry(self):
        old,new,maps=fixture();m=self.model()
        with patch.object(m,"_request",side_effect=OSError("timeout")) as request:
            self.assertEqual(m.same_story(old,new,{}),"uncertain")
            self.assertEqual(request.call_count,1)
        self.assertEqual(m.events[0]["phase"],"transport")

    def test_preflight_checks_real_final_json_and_restores_budget(self):
        m=self.model();m.calls=4
        reply={"done":True,"done_reason":"stop","message":{"content":json.dumps(
            {"probe_id":"andhra-v14.1-probe","ok":True})}}
        with patch.object(m,"_request",return_value=reply):
            proof=m.preflight()
        self.assertTrue(proof["passed"])
        self.assertEqual(m.calls,4)
        self.assertEqual(m.max_calls,100)
        with patch.object(m,"_request",return_value={"done":True,"message":{"content":""}}):
            self.assertFalse(m.preflight()["passed"])

    def test_truncated_nonempty_json_retried(self):
        old,new,maps=fixture();m=self.model()
        bad={"done":True,"done_reason":"length","message":{"content":"{\"decision\":\"same_story\""}}
        with patch.object(m,"_request",return_value=bad):
            self.assertEqual(m.same_story(old,new,{}),"uncertain")
        self.assertIn("complete final answer",m.events[0]["error"])

    def test_budget_exhaustion_holds(self):
        m=self.model();m.calls=m.max_calls
        self.assertIsNone(m._chat("task",{},{}))


class FrozenInputTests(unittest.TestCase):
    def make_root(self,root: Path):
        editions={};outputs={}
        for kind in ("main","district"):
            pdf=root/(kind+".pdf");pdf.write_bytes(("pdf-"+kind).encode())
            editions[kind]={"edition":kind,"pdf":str(pdf),"pdf_sha256":fingerprint(pdf),"source_pages":5,"evaluation_pages":[1,3,5]}
            report=root/(kind+".json");atomic(report,{"articles":[]})
            outputs[kind]={"v13":{"path":str(report),"sha256":fingerprint(report)}}
        plan={"version":"fresh-v13.1","issue_date":"2026-12-03","editions":editions}
        atomic(root/"plan.json",plan)
        atomic(root/"outputs-lock.json",{"plan_sha256":fingerprint(root/"plan.json"),"outputs":outputs})

    def test_frozen_files_and_page_scope(self):
        with TemporaryDirectory() as d:
            root=Path(d);self.make_root(root)
            self.assertEqual(frozen_inputs(root,date(2026,12,3))[0]["version"],"fresh-v13.1")
            (root/"main.pdf").write_bytes(b"changed")
            with self.assertRaises(ValueError):frozen_inputs(root,date(2026,12,3))

    def test_changed_output_rejected(self):
        with TemporaryDirectory() as d:
            root=Path(d);self.make_root(root)
            atomic(root/"main.json",{"changed":True})
            with self.assertRaises(ValueError):frozen_inputs(root,date(2026,12,3))

    def test_wrong_date(self):
        with TemporaryDirectory() as d:
            root=Path(d);self.make_root(root)
            with self.assertRaises(ValueError):frozen_inputs(root,date(2026,12,4))


if __name__=="__main__":unittest.main()
