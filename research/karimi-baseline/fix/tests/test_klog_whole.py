import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import klog
import klog_whole


class WholeLogTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.pos = rng.integers(3, 7, (120, 4))
        self.neg = rng.integers(3, 7, (80, 4))
        self.pa = ('read',) * 60 + ('write',) * 60
        self.na = ('read',) * 40 + ('write',) * 40

    def test_deterministic_and_actions_kept(self):
        a, _ = klog_whole.mine(self.pos, self.neg, self.pa, self.na, (), klog.Parameters())
        b, audit = klog_whole.mine(self.pos, self.neg, self.pa, self.na, (), klog.Parameters())
        self.assertEqual([r.key for _, r in a], [r.key for _, r in b])
        self.assertTrue({r.action for _, r in a} <= {'read', 'write'})
        self.assertTrue(all(c['action'] == '*' for c in audit['clustering']))

    def test_k_is_chosen_once_over_the_whole_log(self):
        _, audit = klog_whole.mine(self.pos, self.neg, self.pa, self.na, (), klog.Parameters())
        first = audit['clustering'][0]
        self.assertEqual((first['phase'], first['rows']), ('permit', 120))
        self.assertTrue(10 <= first['k'] <= 20)

    def test_old_miner_unchanged(self):
        _, audit = klog.mine(self.pos, self.neg, self.pa, self.na, (), klog.Parameters())
        self.assertEqual({c['action'] for c in audit['clustering']}, {'read', 'write'})

    def test_background_is_the_whole_log(self):
        log = klog_whole.WholeLog(np.concatenate((self.pos, self.neg)), self.pa + self.na, (), klog.Parameters())
        self.assertEqual(len(log.rows), 200)


if __name__ == '__main__':
    unittest.main()
