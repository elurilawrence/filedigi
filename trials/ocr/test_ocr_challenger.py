from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import ocr_challenger as o


class Metrics(unittest.TestCase):
    def test_digit_insertion_is_detected_even_with_high_character_accuracy(self):
        self.assertEqual(o.numbers("175 నుండి 263కి"),["175","263"])
        self.assertEqual(o.numbers("175 నుండి 2638"),["175","2638"])
        s=[{"id":"x"}];labels={"x":{"text":"175 నుండి 263కి"}}
        result=o.score_group(s,labels,{"x":{"status":"ok","text":"175 నుండి 2638"}})
        self.assertEqual(result["numeric_exact_pct"],0.0)
        self.assertLess(result["cer_pct"],30)

    def test_fixed_numeric_denominator_and_inserted_numbers(self):
        s=[{"id":"a"},{"id":"b"}]
        labels={"a":{"text":"number 12"},"b":{"text":"no number"}}
        result=o.score_group(s,labels,{"a":{"status":"ok","text":"number 12"},"b":{"status":"ok","text":"no 9 number"}})
        self.assertEqual(result["numeric_lines"],1)
        self.assertEqual(result["numeric_exact_pct"],100.0)
        self.assertEqual(result["spurious_numeric_lines"],1)

    def test_unicode_normalization_preserves_letters_digits_and_marks(self):
        self.assertEqual(o.norm("  e\u0301 \u200c"),"é")
        self.assertNotEqual(o.norm("263కి"),o.norm("2638"))
        self.assertNotEqual(o.norm("అందం"),o.norm("ఆందం"))

    def test_missing_inference_is_penalized_not_excluded(self):
        result=o.score_group([{"id":"a"}],{"a":{"text":"correct words"}},{})
        self.assertEqual(result["cer_pct"],100)
        self.assertEqual(result["failed_lines"],1)

    def test_no_label_does_not_invent_accuracy(self):
        result=o.score_group([],{}, {})
        self.assertIsNone(result["cer_pct"])

    def test_levenshtein_word_and_character(self):
        self.assertEqual(o.edit_distance("kitten","sitting"),3)
        self.assertEqual(o.edit_distance(["one","two"],["one","three"]),1)


class Sampling(unittest.TestCase):
    def test_balanced_categories_stable(self):
        rows=[{"page":1,"bbox":[x,0,x+3,5],"category":cat}
              for x,cat in enumerate(["body","body","headline","numeric","low-confidence"])]
        result=o.choose(rows,4,"fixed")
        self.assertEqual({r["category"] for r in result},{"body","headline","numeric","low-confidence"})
        self.assertEqual(result,o.choose(list(reversed(rows)),4,"fixed"))

    def test_explicit_line_only(self):
        row={"region_id":"other","line_index":1}
        self.assertEqual(o.choose([row],1,"fixed",["other:1"]),[row])
        with self.assertRaises(ValueError):
            o.choose([row],1,"fixed",["other:2"])

    def test_crop_bounds(self):
        self.assertEqual(o.crop_box({"bbox":[1,0,98,20],"page_size":[100,50]}),[0,0,100,21])

    def test_pool_keeps_geometry_and_excludes_duplicate_region(self):
        line={"bbox":[10,10,50,20],"text":"line","confidence":90}
        r={"id":"r","kind":"text","text_source":"tesseract","bbox":[0,0,100,40],"ocr_lines":[line]}
        data={"pages":[{"number":1,"size":[100,100],"regions":[r,{**r,"id":"r2","duplicate_of":"r"},
                    {**r,"id":"r3"}]}]}
        self.assertEqual(len(o.pool(data)),1)


class Integrity(unittest.TestCase):
    def fixture(self,root):
        image=root/"x.png";image.write_bytes(b"image")
        sid="a"*20
        data={"schema":"super-ocr-line-pilot-v1","samples":[{"id":sid,"image":"x.png","image_sha256":o.digest(image),
                    "publisher":"test","region_id":"a","line_index":0,"category":"body","mapped_text":"reference"}]}
        o.write(root/"samples.json",data)
        o.write(root/"references.json",{"schema":"super-ocr-line-references-v1","dataset_sha256":o.digest(root/"samples.json"),
                  "labels":{sid:{"text":"reference","exclude_reason":None}}})
        return sid

    def test_changed_image_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/"x.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"hash/path"):
                o.load_dataset(root)

    def test_reference_manifest_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            ds,sha=o.load_dataset(root)
            with self.assertRaisesRegex(ValueError,"different dataset"):
                o.load_references(root,ds,"wronghash")

    def test_failed_engine_does_not_prevent_other_results(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            with patch.object(o,"paddle_reader",side_effect=RuntimeError("unavailable")):
                report=o.run_dataset(root,["paddle-v5","mapped"],root/"out","tel+eng",None,None,"cpu",2,7)
            score=o.score_dataset(root,report,root/"out")
            self.assertEqual(report["engines"]["paddle-v5"]["status"],"initialization_failed")
            self.assertEqual(score["engines"]["paddle-v5"]["failed_lines"],1)
            self.assertEqual(score["engines"]["mapped"]["cer_pct"],0.0)


class Adapter(unittest.TestCase):
    def test_paddle_documented_dict_result(self):
        fake=SimpleNamespace(__version__="test",TextRecognition=lambda **kwargs:SimpleNamespace(
             predict=lambda **kw:[{"rec_text":"Telugu line","rec_score":.91}]))
        with patch.dict(sys.modules,{"paddle":SimpleNamespace(__version__="test"),"paddleocr":fake}):
            rec,meta=o.paddle_reader("paddle-v5","cpu",4)
            self.assertEqual(rec(Path("/tmp/a.png"))["text"],"Telugu line")
            self.assertEqual(meta["model"],"te_PP-OCRv5_mobile_rec")

    def test_paddle_json_wrapped_result(self):
        class Result(dict):
            json={"res":{"rec_text":"text","rec_score":.8}}
        fake=SimpleNamespace(__version__="test",TextRecognition=lambda **kwargs:SimpleNamespace(predict=lambda **kw:[Result()]))
        with patch.dict(sys.modules,{"paddle":SimpleNamespace(__version__="test"),"paddleocr":fake}):
            rec,_=o.paddle_reader("paddle-v3","cpu",4)
            self.assertEqual(rec(Path("/tmp/a.png"))["text"],"text")


if __name__=="__main__":
    unittest.main()
