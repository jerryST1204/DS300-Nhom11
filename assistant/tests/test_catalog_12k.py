import unittest
from assistant.engine import MusicEngine


class CompleteCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine()

    def test_catalog_and_tower(self):
        model = self.engine.model
        cfg = model.multimodal_config
        expected = 12728 if (cfg and cfg.get('subset')) else 28665
        self.assertEqual(len(model.ids), expected)
        self.assertEqual(set(model.ids), {r['track_id'] for r in self.engine.finder.rows})
        self.assertIn('80/10/10', model.version_label)
        if cfg and cfg.get('subset'):
            for key in ('audio', 'lyrics'):
                self.assertTrue(model.multimodal.features[key][1][model.multimodal.ix].all())

    def test_recommendations_stay_in_catalog(self):
        model = self.engine.model
        seed = model.ids[0]
        rows = model.suggest([seed], 20, explain=True)
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(r['track_id'] in model.catalog and r['track_id'] != seed for r in rows))

    def test_outside_seed_rejected(self):
        model = self.engine.model
        outside = next((t['track_id'] for t in model.tracks if t['track_id'] not in model.catalog),
                       'UNKNOWN_TRACK_ID_XYZ')
        with self.assertRaises(ValueError):
            model.suggest([outside])
        with self.assertRaises(ValueError):
            self.engine.finder.canonical(outside)
