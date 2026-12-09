"""Conservative trial-only protection. Changed IDs are not automatically loss."""
from collections import Counter,defaultdict
from pathlib import Path
from intelligence import digest,write

def article_content(article, hashes):
    # Exact published headline/body/reading order, page references and asset
    # bytes/caption association, ignoring only generated identifiers and paths.
    photos=[]
    for a in article.get('assets',[]):
        p=Path(a['file'])
        if p not in hashes:hashes[p]=digest(p) if p.is_file() else None
        if hashes[p] is None:return None
        photos.append((a.get('page'),tuple(a.get('bbox',[])),hashes[p],a.get('caption')))
    return (article.get('headline'),tuple(article.get('pages',[])),
            tuple((c.get('position'),c.get('subheading'),c.get('text'),tuple(c.get('pages',[])))
                  for c in article.get('chunks',[])),
            tuple(photos))

def compare_contents(baseline,candidate):
    hashes={}; base=defaultdict(list); new=defaultdict(list)
    unknown=[]
    # JSON canonical keys permit structured caption objects; exact raw text,
    # no fuzzy matching, Unicode rewriting or inferred equivalence.
    import json
    for name,doc,index in [('baseline',baseline,base),('candidate',candidate,new)]:
        for a in doc['articles']:
            content=article_content(a,hashes)
            if content is None:unknown.append({'stage':name,'id':a['candidate_id']});continue
            index[json.dumps(content,ensure_ascii=False,sort_keys=True)].append(a['candidate_id'])
    matched=[];unmatched=[];ambiguous=[]
    for value,bids in base.items():
        cids=new.get(value,[])
        if len(bids)==len(cids)==1:matched.append({'baseline_id':bids[0],'candidate_id':cids[0]})
        elif cids:ambiguous.append({'baseline_ids':bids,'candidate_ids':cids})
        else:unmatched.extend(bids)
    return {'exact_content_1to1':len(matched),'same_id_content_matches':sum(a['baseline_id']==a['candidate_id'] for a in matched),
            'rekeyed_exact_content_matches':sum(a['baseline_id']!=a['candidate_id'] for a in matched),
            'matched':matched,'baseline_without_exact_content_match':unmatched,'ambiguous_duplicate_content':ambiguous,
            'asset_evidence_unavailable':unknown,
            'note':'Exact content/asset equality is diagnostic, not article accuracy. No fuzzy equivalence or automatic promotion.'}

def protection(folder,baseline,candidate,preservation):
    comparison=compare_contents(baseline,candidate)
    # Never authorize a changed/new candidate without independent ground truth.
    # Always emit an exact baseline export, separate from candidate artifacts.
    write(folder/'protected_extraction.json',baseline)
    gate={'protected_output':'protected_extraction.json','selected':'baseline',
          'baseline_articles':len(baseline['articles']),
          'candidate_articles':len(candidate['articles']),
          'exact_record_preserved':preservation['exact_preserved'],
          'content_comparison':comparison,
          'changed_baseline_records':preservation['missing_or_changed'],
          'candidate_review_delta':len(candidate['review'])-len(baseline['review']),
          'production_eligible':False,'reason':'Independent article/region ground truth required before promotion'}
    from geometry_diagnostics import review
    write(folder/'geometry_review.json',review(baseline,candidate,comparison['matched']))
    gate['geometry_review']='geometry_review.json'
    write(folder/'preservation_gate.json',gate)
    return gate
