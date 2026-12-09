"""Immutable trial I/O and source-coordinate/evaluation primitives."""
from pathlib import Path
from hashlib import sha256
import json,os,tempfile,math,re,unicodedata
from collections import defaultdict
from datetime import date
SCHEMA="super-mfg-v1"
TEXT_ROLES={"headline","body","subheading","byline","caption","continuation"}
NEWS_ROLES=TEXT_ROLES|{"photo"}
ROLES=NEWS_ROLES|{"advertisement","masthead","other"}
KINDS={"title":"headline","section_header":"headline","text":"body","caption":"caption","picture":"photo","table":"body","list":"body","formula":"body"}
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):
 h=sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def digest(x):return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(dir=p.parent,mode="w",encoding="utf-8",delete=False) as f:
  tmp=Path(f.name)
  try:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
  except BaseException:tmp.unlink(missing_ok=True);raise
 tmp.replace(p)
def within(p,root):
 p=Path(p).resolve();root=Path(root).resolve()
 if not p.is_relative_to(root):raise ValueError("Path outside project: "+str(p))
 return p
def newdir(p,root):
 p=within(p,root);p.mkdir(parents=True,exist_ok=False,mode=0o700);return p
def outpath(root,p):
 return within(p,root/"trials"/"measure-fix-gate")
def verify_hash(p,want):
 if not Path(p).is_file() or not isinstance(want,str) or sha(p)!=want:raise ValueError("Missing or changed source: "+str(p))
def norm(t):
 # Preserve punctuation, joiners, spelling, numeric signs and symbols.
 return " ".join(unicodedata.normalize("NFC",str(t)).split())
def nums(t):
 # Canonicalize decimal scripts only. Keep punctuation/signs, grouping,
 # dates, percentages and hyphens; no language-model reconstruction.
 t="".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in norm(t))
 return re.findall(r"[+−-]?\d+(?:[.,:/−-]\d+)*(?:\s*[%‰])?",t)
def edit_distance(a,b):
 if len(a)<len(b):a,b=b,a
 r=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  q=[i]
  for j,y in enumerate(b,1):q.append(min(q[-1]+1,r[j]+1,r[j-1]+(x!=y)))
  r=q
 return r[-1]
def text_scores(a,b):
 a,b=norm(a),norm(b)
 e=edit_distance(a,b);w=edit_distance(a.split(),b.split())
 try:
  import regex
  g=regex.findall(r"\X",a);h=regex.findall(r"\X",b);ge=edit_distance(g,h)
  grapheme={"edits":ge,"units":len(g),"rate":ge/max(1,len(g))}
 except ImportError:grapheme=None
 return {"cer":e/max(1,len(a)),"char_edits":e,"chars":len(a),"wer":w/max(1,len(a.split())),"word_edits":w,"words":len(a.split()),"grapheme":grapheme,"numbers_exact":nums(a)==nums(b)}
def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def signed(poly):return sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(poly,poly[1:]+poly[:1]))/2
def segment_hit(a,b,c,d):
 # Non-adjacent touching or crossing makes a polygon invalid.
 eps=1e-12
 def on(a,b,c):return abs(cross(a,b,c))<eps and min(a[0],b[0])-eps<=c[0]<=max(a[0],b[0])+eps and min(a[1],b[1])-eps<=c[1]<=max(a[1],b[1])+eps
 return any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b))) or (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0)
def polygon(poly):
 if not isinstance(poly,list) or not 3<=len(poly)<=200:raise ValueError("Invalid polygon")
 if any(not isinstance(p,(list,tuple)) or len(p)!=2 or any(type(v) not in (float,int) or not math.isfinite(v) or not 0<=v<=1 for v in p) for p in poly):raise ValueError("Invalid normalized polygon coordinates")
 pts=[tuple(map(float,p)) for p in poly]
 if len(set(pts))!=len(pts) or abs(signed(pts))<1e-12:raise ValueError("Degenerate polygon")
 edges=list(zip(pts,pts[1:]+pts[:1]))
 for i,(a,b) in enumerate(edges):
  for j,(c,d) in enumerate(edges[i+1:],i+1):
   if j==i+1 or (i==0 and j==len(edges)-1):continue
   if segment_hit(a,b,c,d):raise ValueError("Self-intersecting polygon")
 return [list(p) for p in pts]
def rect(b):
 x,y,X,Y=map(float,b)
 if not x<X or not y<Y:raise ValueError("Invalid rectangle")
 return polygon([[x,y],[X,y],[X,Y],[x,Y]])
def bounds(p):return [min(x for x,y in p),min(y for x,y in p),max(x for x,y in p),max(y for x,y in p)]
def union_area(polys):
 """Exact piecewise-linear scanline integration for simple polygons.
 Intervals change ordering only at vertices or intersections of edges."""
 if not polys:return 0.
 es=[];xs=set()
 for p in polys:
  edges=[]
  for a,b in zip(p,p[1:]+p[:1]):
   xs.update([a[0],b[0]])
   if a[0]==b[0]:continue
   x0,x1=sorted([a[0],b[0]]);m=(b[1]-a[1])/(b[0]-a[0]);v=a[1]-m*a[0]
   edges.append((x0,x1,m,v))
  es.append(edges)
 flat=[e for group in es for e in group]
 for i,(a,b,m,k) in enumerate(flat):
  for c,d,n,l in flat[i+1:]:
   if abs(m-n)<1e-12:continue
   x=(l-k)/(m-n)
   if max(a,c)<x<min(b,d):xs.add(x)
 xs=sorted(xs);total=0.
 for a,b in zip(xs,xs[1:]):
  if b-a<1e-14:continue
  x=(a+b)/2;intervals=[]
  for edges in es:
   yy=sorted(m*x+k for u,v,m,k in edges if u<x<v)
   if len(yy)%2:raise ValueError("Invalid polygon intersection")
   intervals.extend(zip(yy[::2],yy[1::2]))
  end=None;length=0.
  for lo,hi in sorted(intervals):
   if end is None or lo>end:length+=hi-lo;end=hi
   elif hi>end:length+=hi-end;end=hi
  total+=(b-a)*length
 return total
def iou(a,b):
 if not a or not b:return 0.
 ua=union_area(a);ub=union_area(b);u=union_area(a+b)
 return max(0.,min(1.,(ua+ub-u)/u)) if u>0 else 0.
def page_iou(a,b):
 # a,b are lists of nodes with page & polygon; use union across pages.
 ap=defaultdict(list);bp=defaultdict(list)
 for n in a:ap[n["page"]].append(n["polygon"])
 for n in b:bp[n["page"]].append(n["polygon"])
 inter=whole=0.
 for p in set(ap)|set(bp):
  x,y=ap[p],bp[p];u=union_area(x+y)
  inter+=union_area(x)+union_area(y)-u;whole+=u
 return max(0.,min(1.,inter/whole)) if whole>0 else 0.
def matching(left,right,edges):
 """Maximum cardinality one-to-one matching; never count duplicates twice."""
 matched={}
 def augment(i,seen):
  for j in edges.get(i,()):
   if j in seen:continue
   seen.add(j)
   if j not in matched or augment(matched[j],seen):matched[j]=i;return True
  return False
 for i in sorted(left,key=lambda i:(len(edges.get(i,())),str(i))):augment(i,set())
 return {i:j for j,i in matched.items()}
def pct(a,b):return round(100*a/b,6) if b else None
