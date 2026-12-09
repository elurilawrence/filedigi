"""Non-destructive, opt-in secondary OCR line cleanup; source crop is immutable."""
from PIL import Image,ImageOps,ImageFilter
import numpy as np

def variant(image):
    gray=image.convert("L");data=np.asarray(gray)
    lo,hi=np.percentile(data,[5,95]);steps=[]
    if hi-lo<120 and hi>lo:
        gray=ImageOps.autocontrast(gray,cutoff=1);steps.append("contrast")
    # Only on the opt-in challenger image; isolated pixels can also be
    # genuine small marks, so original pixels and alternative output survive.
    median=gray.filter(ImageFilter.MedianFilter(3))
    delta=np.abs(np.asarray(gray,dtype=np.int16)-np.asarray(median,dtype=np.int16))
    isolated=float(np.mean(delta>100))
    if .015<isolated<.06:
        gray=median;steps.append("median_trial")
    def projection(im):
        rows=np.asarray(im,dtype=np.float32)
        ink=np.maximum(0,220-rows)/220
        return float(np.var(ink.mean(axis=1)))
    # Narrow-angle line deskew only when the improvement is clear; no
    # global transform that invalidates original page/region coordinates.
    padded=ImageOps.expand(gray,border=8,fill=255)
    base=projection(padded)
    scores=[]
    for angle in (-2,-1,0,1,2):
        rotated=padded.rotate(angle,resample=Image.Resampling.BICUBIC,expand=False,fillcolor=255)
        scores.append((projection(rotated),angle))
    ranked=sorted(scores,reverse=True)
    best,angle=ranked[0]
    if angle and base>0 and best>=base*1.15 and best>=ranked[1][0]*1.02:
        gray=padded.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=255)
        steps.append("deskew_trial")
    else:angle=0
    return gray,{"steps":steps,"rotation_degrees":angle,"contrast_span":round(float(hi-lo),2),
                 "isolated_pixel_fraction":round(isolated,6),"original_geometry_preserved":True}
