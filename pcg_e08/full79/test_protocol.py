"""Boundary checks only. These in-memory examples are never exported as observations."""
import unittest
from audit_full import one_visit, core, T_POS, T_NEG

def example(weak=False):
    return [dict(subject='test',visit='test',site=s,group='weak' if weak else 'absent',
        offset_ms=0,block_ms=250,audible=(weak and i<2),decision_us=2000000,alert=0)
        for i,s in enumerate(core.SITES)]
class Tests(unittest.TestCase):
    def test_deadline_inclusive(self):
        z=example(True)
        z[0].update(decision_us=T_POS,alert=1)
        self.assertEqual(one_visit(z)['timely_tp'],1)
        z[0]['decision_us']+=1
        r=one_visit(z)
        self.assertEqual((r['timely_tp'],r['late_tp'],r['detected']),(0,1,1))
    def test_unmarked_site_excluded(self):
        z=example(True)
        z[-1]['alert']=1
        self.assertEqual(one_visit(z)['detected'],0)
        z[0].update(alert=1,decision_us=T_POS+1)
        self.assertEqual(one_visit(z)['timely_tp'],0)
    def test_no_double_counting(self):
        z=example()
        z[0].update(alert=1,decision_us=T_NEG)
        z[2].update(alert=1,decision_us=T_POS)
        r=one_visit(z)
        self.assertEqual((r['early_fp'],r['late_fp'],r['fp_by3']),(1,0,1))
        z[2]['decision_us']+=1
        r=one_visit(z)
        self.assertEqual((r['early_fp'],r['late_fp'],r['fp_by3']),(0,1,1))
    def test_unresolved_never_a_true_negative(self):
        z=example()
        z[0].update(decision_us=T_NEG+1)
        r=one_visit(z)
        self.assertEqual((r['timeout'],r['tn_by3'],r['fp_by3']),(1,0,0))
        z[1]['alert']=1
        r=one_visit(z)
        self.assertEqual((r['timeout'],r['fp_by3']),(1,1))
    def test_incomplete_rejected(self):
        with self.assertRaises(AssertionError):one_visit(example()[:3])
        z=example()
        z[0]['site']=z[1]['site']
        with self.assertRaises(AssertionError):one_visit(z)
    def test_nonalert(self):
        self.assertEqual(one_visit(example())['tn_by3'],1)
        self.assertEqual(one_visit(example(True))['tn_by3'],0)
if __name__=='__main__':unittest.main()
