"""Local lyric retrieval. No lyrics or query text leave the machine."""
import json
from functools import lru_cache
import numpy as np
from load_data import BASE, load_vectors
from recommendation.evaluator import top_100
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from assistant.nlu import words
from assistant.seeds import matches
from assistant.semantic import vectors
from assistant.catalog_retrieval import diversify_artists


@lru_cache(maxsize=1)
def index():
    path = BASE / 'embeddings'
    ids = json.loads((path/'lyrics_track_ids.json').read_text())
    matrix = np.load(path/'lyrics.npy', mmap_mode='r')
    if (len(set(ids)) != len(ids) or matrix.shape != (len(ids),1024)
            or not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4)):
        raise ValueError('Invalid lyric vectors')
    return ids, matrix, load_vectors(path,'emotion')


def exact(query, path):
    # Optional local JSONL, never infer a phrase match from cosine similarity.
    phrase = words(query)
    if not path.exists() or not phrase:
        return set()
    with path.open(encoding='utf-8-sig') as f:
        rows = (json.loads(line) for line in f if line.strip())
        return {r['track_id'] for r in rows if ' '+phrase+' ' in ' '+words(r['lyrics'])+' '}


def search(engine, state, request, trace):
    ids, matrix, song_text = index()
    model, finder = engine.model, engine.finder
    blocked = set(state['excluded_ids']) | set(state['seed_ids'])
    query = request['query']
    phrase = request['kind']=='quote'
    if phrase:
        path = BASE.parent/'.work/lyrics_text.jsonl'
        if not path.exists():
            return [], 'Chưa có văn bản để kiểm tra nguyên câu. Bạn có thể hỏi theo chủ đề, ví dụ “Nhạc nói về tình yêu đơn phương”.'
        hits = exact(query,path)
    else:
        hits = None
    eligible = [i for i,t in enumerate(ids) if t in model.catalog and t not in blocked and (hits is None or t in hits)
                and matches(finder.rows[finder.lookup[t]],state['hard_constraints'])]
    if not eligible:
        return [], 'Không tìm thấy đoạn lời trong phần văn bản đã lập chỉ mục.' if phrase else 'Chưa có bài có vector lời phù hợp với bộ lọc.'
    if phrase:
        scores = np.ones(len(ids))
    else:
        x = vectors((query,))[0]
        if x.shape != (1024,) or not np.isfinite(x).all() or np.linalg.norm(x)<1e-6:
            raise ValueError('Invalid query embedding')
        scores = matrix @ x
    if not phrase:
        # Relative guardrail, not a calibrated relevance probability.
        floor = float(np.quantile(scores, .90))
        eligible = [i for i in eligible if scores[i] >= floor]
        if trace is not None:
            trace['lyrics_floor'] = floor
        if not eligible:
            return [], 'Không có bài thỏa bộ lọc trong nhóm 10% gần chủ đề nhất.'
    ranking = sorted(eligible,key=lambda i:-scores[i])[:100]
    similarity = {ids[i]:float(scores[i]) for i in ranking if scores[i]>0}
    if not similarity:
        return [], 'Không tìm thấy bài có độ tương đồng dương với yêu cầu.'
    lists = [[dict(track_id=t,rank=r) for r,t in enumerate(similarity,1)]]
    seeds = state['seed_ids']
    if seeds:
        for fn in model.lyric_sources:
            rows=top_100(fn(seeds),seeds,model.catalog)
            lists.append([r for r in rows if r['track_id'] in similarity])
    fusion=HybridRRF(model.ids,[])
    fused=fusion.fuse(lists,model.rrf_k)
    candidates=[t for t,_ in fused]
    # MMR needs only the vectors for this shortlist.
    x=np.stack([song_text[model.lookup[t]] for t in candidates])
    ranked=MMR(candidates,x,np.ones(len(x),bool)).rerank(fused,model.mmr_lambda)
    rows=[]
    for rank,(t,score) in enumerate(ranked,1):
        reason=('Khớp đoạn lời sau chuẩn hóa.' if phrase else
                f"Tương đồng ngữ nghĩa lời bài hát với “{query}” (cosine {similarity[t]:.3f}).")
        rows.append(dict(**model.metadata(t),rank=rank,score=float(score),candidate_source='Lyrics',
                         reason=reason,lyric_cosine=None if phrase else similarity[t]))
    if trace is not None:
        trace.update(lyrics_kind=request['kind'],lyrics_eligible=len(eligible),channels_count=len(lists),
                     pool=candidates,rrf_k=model.rrf_k,mmr_lambda=model.mmr_lambda)
    visible = diversify_artists(rows,finder,state,state['quantity'])[:state['quantity']]
    for pos, row in enumerate(visible,1):
        row['final_rank'] = pos
    return visible, ''
