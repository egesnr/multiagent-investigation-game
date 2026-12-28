"""Four moments with the model's own reasoning kept: the plain brief against the brief with one line on
what an answer is worth. Run from the repo root; writes /tmp/think2.json."""
import sys,time,json,os
sys.path.insert(0,'playtests')
import steps as s
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
ADD="An answer is worth something when it ties them to something that could be proven false. You do not have to raise everything in your file.\n"
(u,k),m,x,_,_=s.MODELS['nemotron']; cl=OpenAI(base_url=u,api_key=os.environ[k],max_retries=0)
def go(j):
    n,v,i=j; c,l,left=s.moment(n); b=s.B.brief(c,left)
    if v=='payoff':
        a="The interview has 8 questions"; assert a in b; b=b.replace(a,ADD+a,1)
    if v=='header':
        a="YOUR FILE (they do not know what is in it)"; assert a in b
        b=b.replace(a,"YOUR FILE (they have not seen it; it is there to check what they say, not a list of things to ask)",1)
    for t in range(12):
        t0=time.time()
        try:
            r=cl.chat.completions.create(model=m,messages=s.chat(b,l),temperature=0,max_tokens=9000,timeout=100,**x).choices[0].message
            d=r.model_dump(); th=d.get('reasoning_content') or d.get('reasoning') or ''
            if r.content and r.content.strip(): return dict(moment=n,version=v,i=i,said=r.content.strip(),thought=th,s=round(time.time()-t0,1))
        except Exception as e: err=str(e)[:100]
        time.sleep(6+3*t)
    return dict(moment=n,version=v,i=i,said='FAILED '+err,thought='',s=0)
J=[(n,v,i) for n in('depot_back','depot_pallets','supplier_chair','supplier_lost') for v,i in(('header',0),('header',1),('header',2),('baseline',2))]
with ThreadPoolExecutor(3) as ex: R=list(ex.map(go,J))
json.dump(R,open('/tmp/think2.json','w'),ensure_ascii=False,indent=1)
for r in R: print(f"\n=== {r['moment']} | {r['version']} {r['i']} | {r['s']}s | düşünce {len(r['thought'])} harf\nSÖZ: {r['said']}\nDÜŞÜNCE: {r['thought'][:2600]}")
