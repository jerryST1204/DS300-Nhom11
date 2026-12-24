"""Score one completed blind CSV against the pooled candidates."""
import csv,json,sys,math
from statistics import mean
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'reports/zing_only/lyrics_pilot'

def dcg(grades):
    return sum((2**g-1)/math.log2(i+2) for i,g in enumerate(grades[:10]))

def evaluate(path):
    results=json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    expected={(q['id'],t) for q in results['results'] for run in q['runs'].values() for t in run['ids']}
    grades={}
    with open(path,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=int(r['query_id']),r['track_id']
            if k not in expected or k in grades or r['score'].strip() not in ('0','1','2'):
                raise ValueError(f'Invalid, blank or duplicate rating: {k}')
            grades[k]=int(r['score'])
    if grades.keys()!=expected:
        raise ValueError('Incomplete ratings')
    scores={}
    for name in results['metrics']:
        ndcg,precision=[],[]
        for q in results['results']:
            ideal=dcg(sorted([v for (i,t),v in grades.items() if i==q['id']],reverse=True))
            values=[grades[q['id'],t] for t in q['runs'][name]['ids']]
            if ideal:
                ndcg.append(dcg(values)/ideal)
            precision.append(sum(v>=1 for v in values)/10)
        scores[name]=dict(pooled_ndcg10=mean(ndcg) if ndcg else None,eligible=len(ndcg),
                          precision10=mean(precision))
    return scores

if __name__=='__main__':
    print(json.dumps(evaluate(sys.argv[1]),indent=2))
