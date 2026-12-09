"""Optional OCR views rendered from verified, original embedded CFF glyph outlines."""
from collections import defaultdict,Counter
from io import BytesIO
from fontTools.cffLib import CFFFontSet
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.agl import toUnicode
from pathlib import Path
import pymupdf as f,re,sys
from PIL import Image
from andhra_hybrid_v11 import recognize_words,words_text,confidence
from andhra_glyph_v12 import SourceToken, Observation, DIGIT_GLYPHS, LATIN, NUM, key, grouped_votes, register_change, similarity
from andhra_glyph_v12 import comparable_text, reconstruct_v11, source_tokens
from hashlib import sha256
from fontTools.pens.recordingPen import RecordingPen
import csv,subprocess,os,json,math
from tempfile import TemporaryDirectory
from io import StringIO

def fonts(page):
 result=defaultdict(list)
 for xref,ext,_,name,*_ in page.get_fonts(full=True):
  if ext!='cff':continue
  try:
   c=CFFFontSet();c.decompile(BytesIO(page.parent.extract_font(xref)[3]),None)
   top=c[c.fontNames[0]]; result[name.split('+')[-1]].append((xref,top))
  except (ValueError, KeyError, TypeError, IndexError):
   continue
 return result

def select_font(span,fc):
 choices=[]
 for xref,top in fc:
  if any(gid>=len(top.charset) or gid<0 for _,gid,*_ in span['chars']):continue
  matches=sum(toUnicode(top.charset[gid])==chr(code) for code,gid,*_ in span['chars'])
  choices.append((matches,xref,top))
 if not choices:return None
 choices.sort(key=lambda x:-x[0])
 if len(choices)>1 and choices[0][0]==choices[1][0]:return None
 return choices[0][1:]
class GlyphRaster:
 def __init__(self,p):
  self.page=p;self.profiles=fonts(p);self.index=defaultdict(list);self.cache={}
  for s in p.get_texttrace():
   if s['opacity']<.5 or s['dir'][0]<.98 or s.get("type")==3:continue
   choice=select_font(s,self.profiles[s['font']])
   if choice is None:continue
   xref,top=choice
   if list(top.FontMatrix)!=[.001,0,0,.001,0,0]:continue
   for code,gid,o,b in s['chars']:
    self.index[(round(o[0],3),round(o[1],3),code)].append((xref,top,gid,s['size'],o))
  self.raw=p.get_text('rawdict',flags=f.TEXTFLAGS_RAWDICT & ~f.TEXT_PRESERVE_IMAGES)['blocks']
 def glyph(self,choice):
  xref,top,gid,size,(x,y)=choice; k=(xref,gid)
  if k not in self.cache:
   char=top.CharStrings[top.charset[gid]]
   pen=SVGPathPen(None);char.draw(pen); b=BoundsPen(None);char.draw(b);self.cache[k]=(pen.getCommands(),b.bounds)
  path,bounds=self.cache[k]
  if bounds is None:return None
  scale=size/1000;x0,y0,x1,y1=bounds
  return f'<path d="{path}" transform="translate({x:.4f} {y:.4f}) scale({scale:.8f} {-scale:.8f})" />',(x+x0*scale,y-y1*scale,x+x1*scale,y-y0*scale)
 def line(self,bi,li):
  row=self.raw[bi]['lines'][li]
  return self.render([c for s in row['spans'] for c in s['chars']])
 def word(self,token):
  _,_,bi,li,si,start,end=token.identity
  chars=self.raw[bi]['lines'][li]['spans'][si]['chars'][start:end]
  if ''.join(c['c'] for c in chars)!=token.raw:return None
  for c,expected in zip(chars,token.glyphs):
   vals=self.index[(round(c['origin'][0],3),round(c['origin'][1],3),ord(c['c']))]
   if not vals:return None
   for xref,top,gid,_,_ in vals:
    if top.charset[gid]!=expected[0]:return None
    pen=RecordingPen();top.CharStrings[top.charset[gid]].draw(pen)
    digest=sha256(json.dumps(pen.value,separators=(",",":")).encode()).hexdigest()
    if digest!=expected[1]:return None
  return self.render(chars)
 def render(self,chars):
  paths=[];boxes=[]
  for c in chars:
   if c['c'].isspace():continue
   vals=self.index[(round(c['origin'][0],3),round(c['origin'][1],3),ord(c['c']))]
   ids={(v[0],v[2],round(v[3],3)) for v in vals}
   if len(ids)!=1:return None
   g=self.glyph(vals[-1])
   if g:paths.append(g[0]);boxes.append(g[1])
  if not boxes:return None
  x0=min(b[0] for b in boxes);y0=min(b[1] for b in boxes);x1=max(b[2] for b in boxes);y1=max(b[3] for b in boxes)
  w=x1-x0;h=y1-y0
  if w<=0 or h<=0:return None
  scale=min(14,70/h,4000/w)
  pad=12/scale
  data=f'<svg xmlns="http://www.w3.org/2000/svg" width="{(w+2*pad)*scale}" height="{(h+2*pad)*scale}" viewBox="{x0-pad} {y0-pad} {w+2*pad} {h+2*pad}"><rect x="{x0-pad}" y="{y0-pad}" width="{w+2*pad}" height="{h+2*pad}" fill="white"/><g fill="black">{"".join(paths)}</g></svg>'
  with f.open('svg',data.encode()) as doc:
   pix=doc[0].get_pixmap(alpha=False)
   return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)

def batch_words(images,model,lang="tel",psm=8,whitelist=None):
    """Return one OCR observation for each isolated crop, using one model process."""
    if not images:return {}
    with TemporaryDirectory(prefix="andhra-outline-") as directory:
        listing=Path(directory)/"list.txt"
        paths=[]
        for i,(_,im) in enumerate(images):
            p=Path(directory)/f"{i:05d}.png";im.save(p);paths.append(p)
        listing.write_text("\n".join(str(p) for p in paths)+"\n",encoding="utf-8")
        args=["tesseract",str(listing),"stdout","--tessdata-dir",str(model),"-l",lang,
              "--psm",str(psm),"-c","tessedit_create_tsv=1"]
        if whitelist:args.extend(["-c","tessedit_char_whitelist="+whitelist])
        proc=subprocess.run(args,
                            capture_output=True,check=True,timeout=max(600,len(images)*3),
                            env={**os.environ,"OMP_THREAD_LIMIT":"1"})
        rows=csv.DictReader(StringIO(proc.stdout.decode("utf-8")),delimiter="\t",quoting=csv.QUOTE_NONE)
        data=defaultdict(list)
        if not {"level","page_num","text","conf"}<=set(rows.fieldnames or []):
            raise RuntimeError("Missing isolated glyph OCR TSV")
        for r in rows:
            if r["level"]=="5" and r["text"].strip():
                idx=int(r["page_num"])-1
                if not 0<=idx<len(images):raise ValueError("OCR result references an invalid input image")
                data[idx].append((r["text"],float(r["conf"])))
        return {identity:(" ".join(t for t,_ in data[i]),sum(c for _,c in data[i])/len(data[i]))
                for i,(identity,_) in enumerate(images) if data[i]}


def select_retry_tokens(evidence):
    """Prioritize conflicting views, numeric tokens, foreign noise and lower confidence."""
    wanted={}
    for item in evidence:
        for i,t in item.links.items():
            w=item.current[i]
            votes=item.observations.get(t.identity,[])
            # High confidence alone is insufficient where other source views disagree.
            variants={key(v.text) for v in votes if v.confidence>=35 and key(v.text)}
            if (len(variants)>1 or w["confidence"]<78 or LATIN.search(w["text"])
                    or NUM.search(t.raw)):
                wanted[t.identity]=t
    return wanted


def collect_outline(page,evidence,primary,best):
    """Produce a new visual observation from original font outlines, not a language model."""
    engine=GlyphRaster(page)
    images=[]
    for identity,t in select_retry_tokens(evidence).items():
        im=engine.word(t)
        if im is not None:images.append((identity,im))
    observations=defaultdict(list)
    for method,model in (("outline_fast",primary),("outline_best",best)):
        for identity,(text,conf) in batch_words(images,model).items():
            observations[identity].append(Observation(method,text,conf))
    return observations


def repair_with_outlines(evidence,outline):
    """A correction requires independent source observations and a conservative margin."""
    n=0
    for item in evidence:
        for i,t in item.links.items():
            current=item.current[i]["text"]
            votes=outline.get(t.identity,[])
            if not votes:continue
            groups=grouped_votes(votes+item.observations.get(t.identity,[]),telugu_only=False)
            old=groups.get(key(current),[])
            old_support=sum(v.confidence>=70 for v in old)
            choices=[]
            for val,group in groups.items():
                if val==key(current):continue
                proven=[v for v in group if v.method.startswith("outline_") and v.confidence>=65]
                other=[v for v in group if not v.method.startswith("outline_") and v.confidence>=60]
                if not proven or not other:continue
                if len(proven)+len(other)<3 or len(proven)+len(other)<=old_support:continue
                if LATIN.search(group[0].text) or not re.search(r"[\u0c05-\u0c39]",group[0].text):continue
                if re.findall(r"\d+",group[0].text)!=re.findall(r"\d+",current):continue
                candidate=max(group,key=lambda v:v.confidence)
                if similarity(candidate.text,current)<.65 and not LATIN.search(current):continue
                if len(key(candidate.text))<.7*len(key(current)):continue
                choices.append((len(proven)+len(other),candidate.confidence,candidate.text,group))
            if choices:
                choices.sort(key=lambda a:(-a[0],-a[1]))
                if len(choices)>1 and choices[0][0]==choices[1][0]:continue
                _,_,value,group=choices[0]
                register_change(item,i,t,value,"isolated_glyph_ocr_agreement",group)
                n+=1
    return n


def replay_verified_v12(source_page, mapped_page, edition, image, primary, best):
    """Rebuild words using the original V11 view, then replay V12's exact provenance.
    A failed replay is held for audit; no unverified word position is edited.
    """
    from andhra_glyph_v12 import collect_page, comparable_text
    from copy import deepcopy
    copy_page=deepcopy(mapped_page)
    originals={r["id"]:r for r in mapped_page["regions"]}
    for region in copy_page["regions"]:
        prior=region.pop("v12_ocr",None)
        if prior:
            region["text"]=prior["original_text"]
            region["ocr_confidence"]=prior.get("original_ocr_confidence")
    evidence=collect_page(source_page,copy_page,edition,image,primary,best)
    verified=[];failed=[]
    for item in evidence:
        actual=originals[item.region["id"]]
        ok=True
        for change in actual.get("v12_ocr",{}).get("changes",[]):
            source_id=tuple(change["source_id"])
            matches=[(i,t) for i,t in item.links.items()
                     if t.identity==source_id and item.current[i]["text"]==change["before"]]
            if len(matches)!=1:
                ok=False;break
            index,token=matches[0]
            if [list(g) for g in token.glyphs]!=change.get("source_glyphs"):
                ok=False;break
            item.current[index]["text"]=change["after"]
        if not ok or comparable_text(words_text(item.current))!=comparable_text(actual["text"]):
            failed.append(actual["id"]);continue
        item.region=actual;item.changes=[]
        verified.append(item)
    return verified,failed


def repair_certified_numbers(evidence):
    """Repair lost/extra decimal digits only when glyphs prove the exact number,
    and another source observation reads the same surrounding word.
    """
    n=0
    for e in evidence:
        for i,t in e.links.items():
            number=t.numeric
            if number is None:continue
            old=e.current[i]["text"]
            matches=list(NUM.finditer(old))
            if len(matches)!=1 or matches[0].group()==number.group():continue
            m=matches[0]
            candidate=old[:m.start()]+number.group()+old[m.end():]
            votes=e.observations.get(t.identity,[])
            matching=[v for v in votes if key(v.text)==key(candidate) and
                      number.group() in v.text and v.confidence>=65]
            if not matching:continue
            register_change(e,i,t,candidate,"certified_number_variable_length",matching,
                            {"value":number.group(),"old_numeric":m.group()})
            n+=1
    return n


def apply_retry_evidence(evidence,outline):
    counts={"outline":repair_with_outlines(evidence,outline),"number":repair_certified_numbers(evidence)}
    for item in evidence:
        if not item.changes:continue
        item.region["v13_outline"]={"original_text":item.region["text"],
                                   "changes":item.changes}
        item.region["text"]=words_text(item.current)
    return counts
