"""Conservative duplicate recovery and audit replay regression tests."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "article-extractor"))
sys.path.insert(0, str(ROOT / "article-extractor/newspaper-extraction"))
import recover_structure as recovery
from structure_pixel_ocr import corroborated_complete_crop, evaluate_readings


def line(text, y, confidence=94):
    return {"text": text, "bbox": [15, y, 285, y+20], "confidence": confidence}


def reading(variant, lines, confidence=94):
    return {"variant": variant, "text": "\n".join(x["text"] for x in lines),
            "confidence": confidence, "ocr_lines": deepcopy(lines)}


def region(rid, box, lines, layout_score, confidence):
    return {"id": rid, "bbox": box, "page": 1, "kind": "text",
            "article_id": "story", "layout_score": layout_score,
            "ocr_confidence": confidence, "text_source": "tesseract",
            "ocr_lines": deepcopy(lines), "text": "\n".join(x["text"] for x in lines)}


def evidence():
    target = "Residents gathered at the community library"
    correct = [line(target, 20), line("Volunteers welcomed the visitors", 44),
               line("The event continued in the afternoon", 68)]
    small = region("small", [10, 18, 290, 42],
                   [line("Residents gathered at the commun1ty library", 20, 70)], .44, 70)
    # Noise is non-numeric in the intended recovery fixture.
    small["text"] = small["text"].replace("1", "X")
    small["ocr_lines"][0]["text"] = small["text"]
    full = region("full", [10, 17, 290, 90], correct, .82, 93)
    short_r = [reading("contrast", [line(small["text"], 20, 70)], 70),
               reading("enlarged", [line("Residents gathered at the comunity library", 20, 69)], 69)]
    full_r = [reading("contrast", correct), reading("enlarged", correct, 91)]
    return small, full, {"readings": short_r}, {"readings": full_r}


class CompleteCropRecovery(unittest.TestCase):
    def test_independent_complete_crop_retires_noisy_duplicate(self):
        short, full, a, b = evidence()
        matches = corroborated_complete_crop(short, full, a, b)
        self.assertEqual(matches[0]["method"], "corroborated_complete_crop")
        self.assertEqual(matches[0]["line_index"], 0)
        self.assertIsNone(evaluate_readings(short, a["readings"])[1])
        self.assertIsNotNone(evaluate_readings(full, b["readings"])[1])

    def test_no_matching_small_reading_holds(self):
        short, full, a, b = evidence()
        a["readings"] = [reading(v, [line("A separate unrelated printed story", 20, 70)], 70)
                         for v in ("contrast", "enlarged")]
        self.assertIsNone(corroborated_complete_crop(short, full, a, b))

    def test_numeric_disagreement_in_any_weak_reading_holds(self):
        short, full, a, b = evidence()
        a["readings"][0] = reading("contrast", [line("Residents gathered at the community library 30", 20, 55)], 55)
        self.assertIsNone(corroborated_complete_crop(short, full, a, b))

    def test_different_owners_or_pages_holds(self):
        for key, value in (("article_id", "another"), ("page", 2), ("kind", "caption")):
            short, full, a, b = evidence()
            short[key] = value
            self.assertIsNone(corroborated_complete_crop(short, full, a, b), key)

    def test_unconfirmed_full_crop_holds_even_if_flag_says_corroborated(self):
        short, full, a, b = evidence()
        b["status"] = "corroborated"
        different = deepcopy(b["readings"][1]["ocr_lines"])
        different[0]["text"] = "Residents gathered in a different library"
        b["readings"][1] = reading("enlarged", different)
        self.assertIsNone(corroborated_complete_crop(short, full, a, b))

    def test_line_straddling_two_source_lines_holds(self):
        short, full, a, b = evidence()
        short["bbox"][3] = 66
        short["ocr_lines"][0]["bbox"][3] = 66
        self.assertIsNone(corroborated_complete_crop(short, full, a, b))

    def test_short_reading_missing_line_holds(self):
        short, full, a, b = evidence()
        short["bbox"][3] = 66
        short["ocr_lines"].append(line("Volunteers welcomed the visitors", 44, 70))
        short["text"] = "\n".join(x["text"] for x in short["ocr_lines"])
        self.assertIsNone(corroborated_complete_crop(short, full, a, b))

    def test_replay_rejects_invalid_confidence_and_coordinates(self):
        short, full, a, b = evidence()
        for bad in (-1, 101, "94", float("inf")):
            invalid = deepcopy(b["readings"])
            invalid[0]["confidence"] = bad
            self.assertIsNone(evaluate_readings(full, invalid)[1])
        invalid = deepcopy(b["readings"])
        invalid[0]["ocr_lines"][0]["bbox"] = [0, 0, 0, 0]
        self.assertIsNone(evaluate_readings(full, invalid)[1])

    def test_retirement_preserves_original_verbatim_and_uses_complete_source(self):
        short, full, a, b = evidence()
        original = {r["id"]:r for r in (short, full)}
        data = {"pages": [{"number":1, "regions":[deepcopy(short), evaluate_readings(full,b["readings"])[1]],
                           "articles":[{"id":"story","headline_region_id":"header",
                                        "block_ids":["small","full"]}]}]}
        ok = recovery.resolve_noisy_pair(data, original, "small", "full", {"small":a, "full":b})
        self.assertTrue(ok)
        regions = recovery.regions_of(data)
        self.assertEqual(regions["small"]["text"], short["text"])
        self.assertEqual(regions["small"]["ocr_lines"], short["ocr_lines"])
        self.assertEqual(regions["small"]["duplicate_of"], "full")
        self.assertEqual(regions["full"]["text"], full["text"])
        self.assertEqual(recovery.articles_of(data)["story"]["block_ids"], ["full"])

    def test_missing_full_block_cannot_retire_short(self):
        short, full, a, b = evidence()
        data = {"pages": [{"number":1, "regions":[deepcopy(short), deepcopy(full)],
                           "articles":[{"id":"story","headline_region_id":"head","block_ids":["small"]}]}]}
        self.assertFalse(recovery.resolve_noisy_pair(data, {"small":short,"full":full},
                                                    "small", "full", {"small":a,"full":b}))


class AuditReplay(unittest.TestCase):
    def test_source_identity_and_audit_hash_checks(self):
        short, full, a, b = evidence()
        data = {"settings":{"pdf_sha256":"source-pdf"},"pages":[{"regions":[short,full]}]}
        record, _ = evaluate_readings(full, b["readings"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ocr_audit.json"
            comparison = path.with_name("comparison.json")
            def write(rows, mapping_hash="mapping", audit_hash=None):
                path.write_text(json.dumps({"regions":rows}))
                comparison.write_text(json.dumps({"source_mapping_sha256":mapping_hash,
                    "pdf_sha256":"source-pdf", "audit_sha256":audit_hash}))
            write([record])
            result, digest = recovery.load_audit(path,data,"mapping")
            self.assertEqual(result["full"]["original_text"],full["text"])
            self.assertEqual(digest,sha256(path.read_bytes()).hexdigest())
            write([record], mapping_hash="another-mapping")
            with self.assertRaisesRegex(ValueError,"different source"):
                recovery.load_audit(path,data,"mapping")
            write([record], audit_hash="wrong-digest")
            with self.assertRaisesRegex(ValueError,"content hash"):
                recovery.load_audit(path,data,"mapping")
            write([record,record])
            with self.assertRaisesRegex(ValueError,"duplicate"):
                recovery.load_audit(path,data,"mapping")
            write([{**record, "original_text":"different"}])
            with self.assertRaisesRegex(ValueError,"text/confidence"):
                recovery.load_audit(path,data,"mapping")
            write([{**record, "bbox":[0,0,1,1]}])
            with self.assertRaisesRegex(ValueError,"coordinates"):
                recovery.load_audit(path,data,"mapping")


if __name__ == "__main__":
    unittest.main()
