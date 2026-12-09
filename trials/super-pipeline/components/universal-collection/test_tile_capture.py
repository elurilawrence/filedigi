import sys,os,unittest
from pathlib import Path
sys.path.insert(0,os.environ.get("SUPER_AGENT_ROOT",str(Path(__file__).resolve().parents[4])))
from tile_capture import compose,geometry,QualityError
from PIL import Image
def tile(x,w=50):return {"x":x,"y":0,"w":w,"h":100,"dw":w,"dh":100}
class Tiles(unittest.TestCase):
    def test_exact_grid(self):
        group={"width":100,"height":100,"tiles":[tile(0),tile(50)]}
        im=compose(group,[Image.new("RGB",(50,100),"red"),Image.new("RGB",(50,100),"blue")])
        self.assertEqual(im.size,(100,100));self.assertEqual(im.getpixel((80,50)),(0,0,255))
    def test_overlap_rejected(self):
        with self.assertRaises(QualityError):geometry({"width":100,"height":100,"tiles":[tile(0),tile(49)]})
    def test_gap_rejected(self):
        with self.assertRaises(QualityError):geometry({"width":101,"height":100,"tiles":[tile(0),tile(51)]})
    def test_transparent_tile_rejected(self):
        with self.assertRaises(QualityError):compose({"width":100,"height":100,"tiles":[tile(0),tile(50)]},[Image.new("RGBA",(50,100)),Image.new("RGB",(50,100))])
if __name__=="__main__":unittest.main()
