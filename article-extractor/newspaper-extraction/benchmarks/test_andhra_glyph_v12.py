"""Regression tests: source evidence, safe fallback and display heading provenance."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from andhra_glyph_v12 import (
    DIGIT_GLYPHS, Evidence, Observation, SourceToken, bind, exact_numbers,
    learned_subwords, numeric_affixes, reconstruct_v11, separate_display_headings,
    structured_mapping_records,
)


def token(raw, n=1, glyphs=None, box=(0, 0, 20, 10)):
    return SourceToken(("main", 5, n, 0, 0, 0, len(raw)), raw, box,
                       tuple(glyphs or [DIGIT_GLYPHS.get(c, (c, "shape-" + c)) for c in raw]))


def word(text):
    return {"text": text, "confidence": 90.0, "line": [1, 1, 1], "box": [12, 12, 32, 22],
            "pdfbox": [0, 0, 20, 10]}


class GlyphTests(unittest.TestCase):
    def test_exact_digit_glyph_proof(self):
        t = token("27")
        e = Evidence({"text": "21"}, [word("21")], {0: t}, {})
        exact_numbers([e])
        self.assertEqual(e.current[0]["text"], "27")
        self.assertEqual(e.changes[0]["source_id"], list(t.identity))
        self.assertEqual(e.changes[0]["source_bbox_pdf_points"], list(t.box))
        self.assertEqual(e.changes[0]["before"], "21")

    def test_wrong_font_fingerprint_does_not_change_number(self):
        t = token("27", glyphs=[DIGIT_GLYPHS["2"], ("seven", "wrong-shape")])
        e = Evidence({"text": "21"}, [word("21")], {0: t}, {})
        exact_numbers([e])
        numeric_affixes([e], {t.identity: t}, {t.identity: []})
        self.assertEqual(e.current[0]["text"], "21")
        self.assertEqual(e.changes, [])

    def test_exact_number_recovery_of_missing_digit(self):
        t = token("27")
        e = Evidence({"text": "2"}, [word("2")], {0: t}, {})
        numeric_affixes([e], {t.identity: t}, {t.identity: []})
        self.assertEqual(e.current[0]["text"], "27")

    def test_ambiguous_source_word_not_bound(self):
        t1, t2 = token("a", 1), token("b", 2)
        self.assertEqual(bind([word("అ")], [t1, t2]), {})
        self.assertEqual(bind([word("అ"), word("అ")], [t1]), {})

    def test_reconstruction_must_preserve_punctuation(self):
        self.assertIsNone(reconstruct_v11({"text": "27,000"}, [word("27000")]))
        self.assertIsNotNone(reconstruct_v11({"text": "27,000"}, [word("27,000")]))

    def test_affix_needs_multiple_distinct_word_types(self):
        t1, t2 = token("ABC", 1), token("ABD", 2)
        a = [Observation("line_fast", "అమ్మ", 95), Observation("line_best", "అమ్మ", 95)]
        b = [Observation("line_fast", "అమ్మకు", 95), Observation("line_best", "అమ్మకు", 95)]
        self.assertEqual(learned_subwords({t1.identity: t1}, {t1.identity: a}), {})
        result = learned_subwords({t1.identity: t1, t2.identity: t2}, {t1.identity: a, t2.identity: b})
        self.assertEqual(result["prefix", t1.signature[:2]], ("అమ్మ", 2))


def fixture():
    regions = [{"id": "h", "kind": "title", "text": "వార్త", "bbox_normalized": [0, 0, 1, 0.2]},
               {"id": "s", "kind": "section_header", "text": "ఉపశీర్షిక"},
               {"id": "b", "kind": "text", "text": "వార్త వివరాలు"}]
    mapping = {"pages": [{"number": 5, "regions": regions,
                           "articles": [{"id": "a", "headline_region_id": "h", "headline": "వార్త",
                                         "block_ids": ["s", "b"],
                                         "sections": [{"subheading_region_id": "s", "subheading": "ఉపశీర్షిక"}]}]}]}
    source = [{"region_id": r["id"], "page": 5, "start": 0, "end": len(r["text"])} for r in regions[1:]]
    chunk = {"id": "c", "position": 1, "pages": [5], "subheading": "ఉపశీర్షిక",
             "source_regions": source, "text": "ఉపశీర్షిక\n\nవార్త వివరాలు"}
    extracted = {"articles": [{"candidate_id": "a", "pages": [5], "chunks": [chunk]}],
                 "summary": {"chunks": 1}, "diagnostics": {}}
    return mapping, extracted


class DisplayTests(unittest.TestCase):
    def test_separate_heading_preserves_source_and_input(self):
        mapping, extracted = fixture()
        original = deepcopy(extracted)
        out = separate_display_headings(mapping, extracted, {5})
        c = out["articles"][0]["chunks"][0]
        self.assertEqual(c["text"], "వార్త వివరాలు")
        self.assertEqual(c["subheading"], "ఉపశీర్షిక")
        self.assertEqual(c["subheading_source_regions"][0]["region_id"], "s")
        self.assertEqual(c["source_regions"][0]["region_id"], "b")
        self.assertEqual(extracted, original)
        self.assertEqual(structured_mapping_records(mapping)[0]["body"], c["text"])

    def test_mismatch_no_removal(self):
        mapping, extracted = fixture()
        extracted["articles"][0]["chunks"][0]["text"] += " extra"
        out = separate_display_headings(mapping, extracted, {5})
        self.assertEqual(out["articles"], extracted["articles"])

    def test_outside_sample_no_removal(self):
        mapping, extracted = fixture()
        self.assertEqual(separate_display_headings(mapping, extracted, {10})["articles"], extracted["articles"])

    def test_heading_only_article_remains_unchanged(self):
        mapping, extracted = fixture()
        c = extracted["articles"][0]["chunks"][0]
        c["source_regions"] = c["source_regions"][:1]
        c["text"] = c["subheading"]
        self.assertEqual(separate_display_headings(mapping, extracted, {5})["articles"], extracted["articles"])


if __name__ == "__main__":
    unittest.main()
