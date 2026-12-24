"""Audio and lyrics scoring shared by serving and offline validation."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN
from recommendation.models.two_tower import TwoTower
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.evaluator import top_100

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/multimodal'

class Multimodal:
    def __init__(self, model, subset=False):
        self.model=model
        self.subset=subset
        self.index={t:i for i,t in enumerate(model.ids)}
        meta=json.loads((OUT/'manifest.json').read_text())
        for path,key in [(OUT/'audio.npz','audio_hash'),(ROOT/'data/manifest.json','manifest')]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=meta[key]:
                raise ValueError('Multimodal release mismatch')
        with np.load(OUT/'audio.npz') as f:
            assert f['ids'].tolist()==model.ids
            self.features=dict(model.lyric_sources[2].func.__self__.features)
            self.features['audio']=(f['audio'],f['mask'])
        self.ids=json.loads((OUT/'subset_ids.json').read_text()) if subset else model.ids
        self.allowed=set(self.ids)
        self.ix=np.array([self.index[t] for t in self.ids])
        self.full=[model.lyric_sources[i] for i in (0,1,3)]
        self.local=self.full
        if subset:
            assert self.features['audio'][1][self.ix].all() and self.features['lyrics'][1][self.ix].all()
            kn=ItemKNN(load_npz(OUT/'warm.npz'),self.ids)
            als=ImplicitALS.__new__(ImplicitALS)
            with np.load(OUT/'als.npz') as f:
                assert f['ids'].tolist()==self.ids
                als.songs,als.base,als.active=f['songs'],f['base'],f['active']
            als.track_ids,als.index,als.alpha=self.ids,kn.index,40
            tw=TwoTower.load(OUT/'tower.npz',self.ids,self.features['emotion'][0][self.ix],np.ones(len(self.ids),bool))
            self.local=[lambda s:kn.recommend(s,200),als.recommend,tw.recommend]
        self.fusion=HybridRRF(self.ids,[])
        self.mmr=MMR(self.ids,self.features['emotion'][0][self.ix],np.ones(len(self.ids),bool))

    def prepare(self,seeds):
        sources=self.local if self.allowed.issuperset(seeds) else self.full
        rows=[top_100(((t,s) for t,s in fn(seeds) if t in self.allowed),seeds,self.allowed) for fn in sources]
        return rows,self.similarities(seeds)

    def similarities(self,seeds):
        indices=np.array([self.index[t] for t in seeds],dtype=int)
        scores={}
        for k,(x,mask) in self.features.items():
            active=indices[mask[indices]]
            if len(active):
                scores[k]=((x@x[active].mean(0))[self.ix],mask[self.ix])
        return scores

    def recommend_content(self,seeds,config):
        rows=self.content(seeds,self.similarities(seeds),config['lyrics'],config['audio'])
        return [(r['track_id'],r['score']) for r in rows]

    def content(self,seeds,scores,l,a):
        w=(1-l-a)/2
        total=np.zeros(len(self.ids))
        den=np.zeros_like(total)
        for k,b in [('emotion',w),('summary',w),('lyrics',l),('audio',a)]:
            if b and k in scores:
                s,m=scores[k]
                total[m]+=b*s[m]
                den[m]+=b
        valid=np.flatnonzero(den)
        total[valid]/=den[valid]
        order=valid[np.argsort(-total[valid],kind='stable')]
        return top_100(((self.ids[i],float(total[i])) for i in order),seeds,self.allowed)

    def rank(self,seeds,config,*,evidence=None):
        (kn,als,tw),scores=self.prepare(seeds)
        co=self.content(seeds,scores,config['lyrics'],config['audio'])
        fused=self.fusion.fuse([kn,als,co,tw],config['k'],evidence=evidence)
        return self.mmr.rerank(fused,config['lambda'])

    def set_weighted_tower(self, checkpoint):
        assert self.subset
        with np.load(checkpoint, allow_pickle=False) as saved:
            assert saved['track_ids'].tolist() == self.ids
            assert np.allclose(saved['feature_weights'], [.8,.1,.1])
            weights = saved['weights']
        x = np.concatenate([self.features[k][0][self.ix] * np.sqrt(w)
                            for k,w in [('emotion',.8),('audio',.1),('lyrics',.1)]],axis=1).astype(np.float32)
        tower = TwoTower(self.ids, x, np.ones(len(self.ids),bool), dimensions=weights.shape[-1])
        assert tower.weights.shape == weights.shape
        tower.weights = weights
        tower.prepare_items()
        self.local[2] = tower.recommend

    def set_full_missing_modality_tower(self, checkpoint):
        assert not self.subset
        with np.load(checkpoint, allow_pickle=False) as saved:
            assert saved['track_ids'].tolist() == self.ids
            fw = saved['feature_weights']
            flag_scale = float(saved['flag_scale'])
            weights = saved['weights']
        w_e, w_a, w_l = (float(v) for v in fw)
        e = np.asarray(self.features['emotion'][0][self.ix], dtype=np.float32) * np.sqrt(np.float32(w_e))
        a_vec, a_mask = self.features['audio']
        a_m = np.asarray(a_mask[self.ix], dtype=bool)
        a = np.where(a_m[:, None], np.asarray(a_vec[self.ix], dtype=np.float32), np.float32(0.0)) * np.sqrt(np.float32(w_a))
        l_vec, l_mask = self.features['lyrics']
        l_m = np.asarray(l_mask[self.ix], dtype=bool)
        l = np.where(l_m[:, None], np.asarray(l_vec[self.ix], dtype=np.float32), np.float32(0.0)) * np.sqrt(np.float32(w_l))
        flags = np.stack([a_m.astype(np.float32), l_m.astype(np.float32)], axis=1) * np.float32(flag_scale)
        x = np.concatenate([e, a, l, flags], axis=1).astype(np.float32)
        tower = TwoTower(self.ids, x, np.ones(len(self.ids), bool), dimensions=weights.shape[-1])
        assert tower.weights.shape == weights.shape
        tower.weights = weights
        tower.prepare_items()
        self.local[2] = tower.recommend
        self.full[2] = tower.recommend
