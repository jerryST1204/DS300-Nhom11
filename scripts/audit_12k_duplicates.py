import json
from pathlib import Path
from collections import defaultdict
from scipy.sparse import load_npz

def main():
    root=Path('reports/multimodal')
    ids=json.loads((root/'subset_ids.json').read_text())
    sets={}
    for split in ('train','val','test'):
        x=load_npz(root/(split+'.npz')).tocsr()
        pids=json.loads((root/(split+'_ids.json')).read_text())
        assert x.shape==(len(pids),len(ids))
        sets[split]={p:frozenset(x.indices[x.indptr[i]:x.indptr[i+1]]) for i,p in enumerate(pids)}
    results={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        postings=defaultdict(list)
        for p,s in sets[a].items():
            for t in s: postings[t].append(p)
        hits=[]
        for p,s in sets[b].items():
            from collections import Counter
            counts=Counter(q for t in s for q in postings[t])
            for q,n in counts.items():
                other=sets[a][q]
                j=n/(len(s)+len(other)-n)
                if j>=.9: hits.append(dict(left=q,right=p,jaccard=j))
        results[a+'_'+b]=hits
    out=Path('reports/final_12k/duplicates.json')
    out.write_text(json.dumps(results,indent=2))
    print({k:len(v) for k,v in results.items()})
if __name__=='__main__': main()
