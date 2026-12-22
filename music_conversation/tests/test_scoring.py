import json
import unittest
from music_conversation.scoring import SMALL, blend, score_pool
from music_conversation.phase9 import queries
from music_conversation.relevance import sample


class TestM9(unittest.TestCase):
    def test_splits(self):
        old = {q["playlist_id"] for q in sample()}
        new = {q["playlist_id"] for q in queries("holdout")}
        self.assertEqual(len(new),30)
        self.assertTrue(old.isdisjoint(new))
        self.assertTrue({q["playlist_id"] for q in queries("dev")} <= old)

    def test_blend(self):
        self.assertEqual(blend([1,3,20],[0,9,9],0), [1,2,0])
        self.assertEqual(blend([1,3,20],[0,9,9],1), [0,1,2])
        self.assertEqual(blend([1,3,20],[0,9,9],.5), [1,0,2])
        self.assertEqual(blend([4,10],[5,5],.5), [0,1])
        self.assertEqual(blend([1,2],None,.5), [0,1])
        with self.assertRaises(ValueError):
            blend([1,2],[1,2],-1)

    def test_scores(self):
        seed = dict(title="Example seed",artist="Y",genre=["Pop"],release_year=2022)
        state = dict(hard_constraints={},soft_preferences={},similar_artists=[])
        rows = [dict(seed, title="song", rank=i, evidence=dict(rrf_rank=7,source_ranks={"m1":1,"m4":5}))
                for i in (3,5)]
        def fake(prompt,n,model):
            data = json.loads(prompt.splitlines()[-1])
            self.assertEqual(data["seeds"][0][0],seed["title"])
            self.assertEqual(data["songs"]["A"][:3],[3,7,2])
            return '{"B":6,"A":6}'
        self.assertEqual(score_pool(rows,state,[seed],SMALL,fake), ([6,6],None))
        for s in ('{"A":1,"A":2,"B":3}', '{"A":true,"B":2}', '{"A":1,"C":2}', '{"A":10,"B":1}', "[true,2]", "[1,2,3]", "[3]", "[-1,2]", "[1,10]", "[1.5,3]", "{}", "bad"):
            scores,error = score_pool(rows,state,[seed],SMALL,lambda *_:s)
            self.assertIsNone(scores)
            self.assertIsNotNone(error)
