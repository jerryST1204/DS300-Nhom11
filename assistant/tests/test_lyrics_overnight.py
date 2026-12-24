import sqlite3
import unittest
from unittest.mock import Mock,patch

import numpy as np
import requests

from scripts import lyrics_overnight as pipeline


class CollectorTest(unittest.TestCase):
    def test_queue(self):
        rows,existing=pipeline.queue()
        self.assertFalse(set(t for t,_,_ in rows)&existing)
        self.assertEqual(len(rows),len(set(t for t,_,_ in rows)))
        self.assertTrue(all(u.startswith(pipeline.HOST+'/bai-hat/') and n>0 for t,u,n in rows))
        self.assertEqual([n for _,_,n in rows[:100]],sorted((n for _,_,n in rows[:100]),reverse=True))

    @patch('scripts.lyrics_overnight.time.sleep')
    def test_stop(self,sleep):
        for code in (401,403,429):
            session=Mock()
            session.request.return_value.status_code=code
            with self.assertRaises(PermissionError):
                pipeline.request(session,'GET','test')
            self.assertEqual(session.request.call_count,1)

    @patch('scripts.lyrics_overnight.time.sleep')
    def test_retry_limit(self,sleep):
        session=Mock()
        session.request.side_effect=requests.Timeout()
        with self.assertRaises(requests.Timeout):
            pipeline.request(session,'GET','test')
        self.assertEqual(session.request.call_count,3)

    @patch('scripts.lyrics_overnight.time.sleep')
    def test_recover(self,sleep):
        session=Mock()
        session.request.side_effect=[requests.ConnectionError(),Mock(status_code=200)]
        self.assertEqual(pipeline.request(session,'GET','test').status_code,200)
        self.assertEqual(session.request.call_count,2)

    def test_bad_vectors(self):
        for a in [np.zeros((1,1024)),np.zeros((1,32)),np.full((1,1024),np.nan),np.full((1,1024),np.inf)]:
            with self.assertRaises(ValueError):
                pipeline.validate(a,1)

    def test_audit(self):
        db=sqlite3.connect(':memory:')
        db.execute('CREATE TABLE results(id,status,vector)')
        blob=np.full(1024,1/32,dtype=np.float32).tobytes()
        db.execute("INSERT INTO results VALUES('x','success',?)",(blob,))
        self.assertEqual(pipeline.audit(db,{'x'}),({'x'},1))
        with self.assertRaises(ValueError):
            pipeline.audit(db,set())
        db.execute("INSERT INTO results VALUES('x','success',?)",(blob,))
        with self.assertRaises(ValueError):
            pipeline.audit(db,{'x'})
        db.close()

    @patch('scripts.lyrics_overnight.request')
    def test_refuse_short_text(self,req):
        req.return_value=Mock(status_code=200,content=b'<div class="lyrics-wrapper"><div class="lyrics-text">test</div></div>')
        self.assertEqual(pipeline.collect(None,'test',1),('no_valid_lyrics',1,None))
        self.assertEqual(req.call_count,1)

    @patch('scripts.lyrics_overnight.request')
    def test_rules(self,req):
        data='User-agent: *\nDisallow: /private/\nCrawl-delay: 5\n'
        req.return_value=Mock(status_code=200,text=data,content=data.encode())
        robot,delay=pipeline.rules(None)
        self.assertEqual(delay,5)
        self.assertFalse(robot.can_fetch(pipeline.AGENT,pipeline.HOST+'/private/example'))

    def test_checkpoint_resume(self):
        import tempfile
        from pathlib import Path
        import argparse
        import json
        digest=json.loads((pipeline.DATA/'manifest.json').read_text(encoding='utf8'))['song_text']['digest']
        rows=[(t,pipeline.HOST+'/bai-hat/'+t+'.html',4) for t in ('A','B','C')]
        args=argparse.Namespace(limit=3,total=100,hours=1,audit=False)
        blob=np.full(1024,1/32,dtype=np.float32).tobytes()
        ok=('success',80,blob)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline,'WORK',Path(tmp)), \
             patch.object(pipeline,'queue',return_value=(rows,set())), \
             patch.object(pipeline,'rules',return_value=(Mock(),1)), \
             patch.object(pipeline,'request') as get, patch.object(pipeline,'collect') as collect:
            get.return_value.json.return_value={'models':[dict(name=pipeline.MODEL,digest=digest)]}
            collect.side_effect=[ok,KeyboardInterrupt(),ok,ok]
            with self.assertRaises(KeyboardInterrupt):
                pipeline.run(args)
            pipeline.run(args)
            pipeline.run(args)
            self.assertEqual([c.args[1].split('/')[-1] for c in collect.call_args_list],
                             ['A.html','B.html','B.html','C.html'])
            db=sqlite3.connect(Path(tmp)/'progress.sqlite')
            self.assertEqual(pipeline.audit(db,{'A','B','C'}),({'A','B','C'},3))
            db.close()

    def test_redirect_is_recorded_and_collection_continues(self):
        import tempfile
        from pathlib import Path
        import argparse
        import json
        digest=json.loads((pipeline.DATA/'manifest.json').read_text(encoding='utf8'))['song_text']['digest']
        rows=[(t,pipeline.HOST+'/bai-hat/'+t+'.html',4) for t in ('A','B')]
        args=argparse.Namespace(limit=3,total=100,hours=1,audit=False)
        blob=np.full(1024,1/32,dtype=np.float32).tobytes()
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline,'WORK',Path(tmp)), \
             patch.object(pipeline,'queue',return_value=(rows,set())), \
             patch.object(pipeline,'rules',return_value=(Mock(),1)), \
             patch.object(pipeline,'request') as get, patch.object(pipeline,'collect') as collect:
            get.return_value.json.return_value={'models':[dict(name=pipeline.MODEL,digest=digest)]}
            collect.side_effect=[('http_302',0,None),('success',80,blob)]
            pipeline.run(args)
            pipeline.run(args)
            self.assertEqual(collect.call_count,2)
            from contextlib import closing
            with closing(sqlite3.connect(Path(tmp)/'progress.sqlite')) as db:
                self.assertEqual(db.execute('SELECT id,status FROM results ORDER BY id').fetchall(),
                                 [('A','http_302'),('B','success')])
