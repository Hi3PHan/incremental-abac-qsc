import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'vendor/qsc_v1'))
from types import SimpleNamespace as S
from selector import FollowupSelector


def item(name):
    return S(candidate_id=name,rule=S(canonical_key=(name,)),wsc=1.,score=0.)


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.s=FollowupSelector();self.pool=[item(i) for i in ('w','r','x','y')]
        self.sets={'w':set('ab'),'r':set('abc'),'x':{'x'},'y':{'y'}}
        self.counts={'w':(2,2),'r':(3,2),'x':(1,1),'y':(1,1)}
        self.cover=lambda c:self.sets[c.candidate_id]
    def first(self):
        return self.s.choose(self.pool,self.counts,0,set(),self.cover)
    def after(self,current=None,counts=None,pool=None,pos=1):
        return self.s.choose(pool or self.pool[1:],counts or {'r':(1,0),'x':(1,1),'y':(1,1)},
                             pos,set('ab') if current is None else current,self.cover)
    def test_approval_followup_replaces_only_existing_slot(self):
        self.assertEqual(self.first()['candidate_id'],'w')
        c=self.after();self.assertEqual(c['candidate_id'],'r');self.assertTrue(c['followup'])
        self.assertEqual(c['feedback_position'],2);self.assertEqual(c['Q_rank'],3)
    def test_rejection_cannot_trigger(self):
        self.first();self.assertFalse(self.after(current=set())['followup'])
    def test_partial_overlap_is_not_containment(self):
        self.sets['r']=set('bcd');self.first();self.assertFalse(self.after()['followup'])
    def test_positive_remaining_demand_cannot_trigger(self):
        self.first();self.assertFalse(self.after(counts={'r':(100,1),'x':(1,1),'y':(1,1)})['followup'])
    def test_native_ineligible_runner_is_not_resurrected(self):
        self.first();self.assertFalse(self.after(pool=self.pool[2:],counts={'x':(1,1),'y':(1,1)})['followup'])
    def test_reset_discards_previous_batch_state(self):
        self.first();self.s.begin_batch();self.assertFalse(self.after()['followup'])
    def test_followup_quota_consumed_even_without_feedback(self):
        self.first();self.after();self.assertTrue(self.s.used)
        self.assertFalse(self.s.choose(self.pool,self.counts,2,set(),self.cover)['followup'])
    def test_position_guard_and_adjacent_only(self):
        self.first();self.assertFalse(self.after(pos=2)['followup'])
        with self.assertRaises(ValueError):self.after(pos=10)

if __name__=='__main__':unittest.main()
