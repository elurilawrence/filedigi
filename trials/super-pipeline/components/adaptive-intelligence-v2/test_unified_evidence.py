import unittest,tempfile
from pathlib import Path
from PIL import Image
from unittest.mock import patch
from intelligence import digest
from geometry_diagnostics import review,fingerprint
from numeric_audit import audit
def article(id,text="headline",box=(.1,.1,.5,.2)):
    return {"candidate_id":id,"headline":text,"headline_source":{"bbox_normalized":box,"page":1},"chunks":[{"text":"story number 12"}]}
class Evidence(unittest.TestCase):
    def test_geometry_proposes_not_rekeys(self):
        a=article("old");b=article("new",box=(.11,.1,.51,.2))
        result=review({"articles":[a]},{"articles":[b]},[])
        self.assertEqual(result["matches_proposed_for_review"][0]["baseline_id"],"old")
        self.assertEqual(b["candidate_id"],"new")
    def test_ambiguous_merge_not_assigned(self):
        result=review({"articles":[article("old")]},{"articles":[article("x"),article("y")]},[])
        self.assertEqual(result["matches_proposed_for_review"],[])
    def test_exact_key_independent_of_old_counter(self):
        self.assertEqual(fingerprint({"pdf_sha256":"a"},article("x")),fingerprint({"pdf_sha256":"a"},article("y")))
    def test_numeric_preserves_raw(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"crop.png";Image.new("RGB",(100,40),"white").save(p)
            row={"id":"x","page":1,"region_id":"r","primary":"12","status":"numeric_disagreement","crop":str(p),"crop_sha256":digest(p)}
            with patch("numeric_audit.subprocess.run") as call:
                call.return_value.returncode=0;call.return_value.stdout=b"13"
                r=audit([row],1,Path(d),"eng")
            self.assertEqual(r["automatic_replacements"],0);self.assertEqual(row["primary"],"12")
            self.assertEqual(call.call_count,2)
if __name__=="__main__":unittest.main()
