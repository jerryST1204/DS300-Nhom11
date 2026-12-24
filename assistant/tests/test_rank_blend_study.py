import unittest

from experiments.dialogue.rank_blend_study import blend


class RankBlendTest(unittest.TestCase):
    def test_endpoints_and_validation(self):
        a, b = list("abcd"), list("dcba")
        self.assertEqual(blend(a, b, 0), a)
        self.assertEqual(blend(a, b, 1), b)
        self.assertEqual(set(blend(a, b, .5)), set(a))
        with self.assertRaises(ValueError):
            blend(a, list("abcc"), .5)
        with self.assertRaises(ValueError):
            blend(a, b, 2)

    def test_ties_are_stable(self):
        self.assertEqual(blend(list("abcd"), list("dcba"), .5), list("abcd"))
