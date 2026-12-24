import unittest
from unittest.mock import patch
from assistant.engine import MusicEngine

class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine(legacy=True, adaptive=True)

    def reply(self, text, enabled=True):
        return self.engine.reply(self.engine.session(), text, generate=None, context_llm=enabled)

    @patch("assistant.context_nlu.classify", return_value="exercise")
    def test_optional(self, mock):
        self.reply("Nhạc để nâng tạ", False)
        self.reply("Nhạc để học bài")
        self.reply("Nhạc Việt không remix")
        self.reply("Z6ZZACB6")
        mock.assert_not_called()
        r = self.reply("Gợi ý 3 bài nhạc Việt để nâng tạ")
        self.assertEqual(r["mode"],"M7")
        self.assertEqual(r["soft_preferences"]["context"],["exercise"])
        self.assertEqual(r["hard_constraints"]["language"],["vi"])
        self.assertEqual(len(r["items"]),3)

    @patch("assistant.context_nlu.classify")
    def test_failure(self, mock):
        mock.side_effect = [TimeoutError(), "invalid_label"]
        query = "Nhạc Việt để nâng tạ"
        baseline = self.reply(query,False)
        for _ in range(2):
            self.assertEqual(self.reply(query),baseline)
        self.assertEqual(mock.call_count,2)
