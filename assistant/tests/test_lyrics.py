import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant.engine import MusicEngine
from assistant.lyrics import exact,index
from assistant.nlu import lyrics_request
from assistant.seeds import matches


class LyricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine(legacy=True)

    def setUp(self):
        self.c = self.engine.session()

    def ask(self,text):
        trace={}
        r=self.engine.reply(self.c,text,trace=trace)
        self.trace=trace
        ids=[x['track_id'] for x in r['items']]
        self.assertEqual(len(set(ids)),len(ids))
        self.assertFalse(set(ids).intersection(r['excluded_ids']))
        f=self.engine.finder
        for t in ids:
            self.assertTrue(matches(f.rows[f.lookup[t]],r['hard_constraints']))
        return r

    def test_intent(self):
        self.assertIsNone(lyrics_request('Nhạc không lời'))
        self.assertEqual(lyrics_request('Nhạc nói về tình yêu đơn phương')['query'],'tình yêu đơn phương')
        self.assertEqual(lyrics_request('Tìm bài có câu “đèn xanh”')['kind'],'quote')

    def test_possessive(self):
        artists=self.engine.finder.nlu.artists
        self.assertEqual(lyrics_request('Nhạc nói về sự hy sinh của cha',artists)['query'],'sự hy sinh của cha')
        self.assertIn('Lệ Quyên',lyrics_request('Nhạc nói về tình yêu của Lệ Quyên',artists)['filters'])

    def test_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.jsonl'
            path.write_text(json.dumps(dict(track_id='a',lyrics='Một đèn xanh, hai đèn đỏ.')),encoding='utf8')
            self.assertEqual(exact('den xanh',path),{'a'})
            self.assertFalse(exact('èn xanh',path))
            self.assertFalse(exact('đèn hai',path))

    def test_quote_missing(self):
        index()
        with patch('assistant.lyrics.BASE',Path('missing/path')):
            r=self.ask('Tìm bài có câu anh nhớ em')
            self.assertFalse(r['items'])
            self.assertIsNone(self.c.lyrics)
        self.assertNotEqual(self.ask('Nhạc Việt')['mode'],'Lyrics')

    def test_failure(self):
        with patch('assistant.lyrics.vectors',side_effect=TimeoutError):
            self.assertEqual(self.ask('Nhạc về tình bạn')['fallback'],'lyrics_unavailable')
            self.assertIsNone(self.c.lyrics)

    def test_combined(self):
        with patch('assistant.lyrics.vectors',return_value=index()[1][:1]):
            r=self.ask('Nhạc Việt nói về chia tay từ 2020 đến 2024, tránh rap')
            self.assertEqual(r['hard_constraints'],dict(language=['vi'],year_min=2020,year_max=2024,exclude_genres=['rap']))
            self.assertTrue(r['items'])
            more=self.ask('Cho thêm 5 bài giống vậy')
            self.assertEqual(len(more['items']),5)
            self.assertEqual(more['mode'],'Lyrics')
            self.assertNotEqual(self.ask('Nhạc không lời')['mode'],'Lyrics')

    def test_seed(self):
        self.ask('Z860A6I9')
        with patch('assistant.lyrics.vectors',return_value=index()[1][:1]):
            r=self.ask('Nhạc nói về tuổi trẻ')
            self.assertEqual(self.trace['channels_count'],5)
            self.assertTrue(r['items'])
            self.assertTrue(all(x['track_id'] in index()[0] for x in r['items']))
            self.ask('Đặt lại')
            self.assertIsNone(self.c.lyrics)

    def test_empty(self):
        r=self.ask('Nhạc nói về tình yêu trước 1901')
        self.assertFalse(r['items'])
        self.assertIn('1900',r['message'])
