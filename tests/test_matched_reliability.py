import unittest
import numpy as np
from scipy import sparse
from marrow.reliability.matched import FrozenSupport, TranscriptPool, SplitAudit, score

class Tests(unittest.TestCase):
    def test_frozen_real_support(self):
        f=FrozenSupport(); self.assertEqual(len(f.support),30832)
        for slide in f.prov:
            g,d,y,_,_=f.for_slide(slide); self.assertEqual(y.shape,(len(g),4)); self.assertTrue(np.array_equal(d==0,np.isnan(y).all(1)))
    def test_pool_nonzero_origin_boundary_and_missing(self):
        c=sparse.csr_matrix([[1,0,0,0],[0,3,0,0],[0,0,5,0],[0,0,0,9]])
        g=np.array([[0,0],[1,0],[2,0]])
        x=np.array([[10,20],[138,20],[137.999,20],[9.999,20]])
        a,n=TranscriptPool.aggregate(g,x,c,[10,20]); np.testing.assert_array_equal(a,[[1,0,5,0],[0,3,0,0],[0,0,0,0]]); np.testing.assert_array_equal(n,[2,1,0])
        d,y=score(a,[0,1,2,3]); self.assertTrue(np.isnan(y[2]).all());self.assertEqual(y[0,1],0)
    def test_split_reproducible(self):
        a=np.array([[1,4,2,5],[4,1,4,2],[8,1,4,10],[0,0,0,0],[20,4,2,10]])
        s=SplitAudit();x=s.calculate(a,[0,1,2,3],0); y=s.calculate(a,[0,1,2,3],0);self.assertTrue(x.equals(y));self.assertEqual(len(x),40);self.assertTrue((x.both_halves_measured<=4).all())
    def test_undefined_correlation_is_not_zero(self):
        a=np.zeros((3,4),dtype=np.int64);a[:,0]=100
        x=SplitAudit().calculate(a,[0,1,2,3],0);self.assertTrue(x.split_spearman.isna().all())
    def test_locked_config(self):
        with self.assertRaises(ValueError):SplitAudit(repeats=99)
    def test_duplicate_grid(self):
        with self.assertRaises(ValueError):TranscriptPool.aggregate(np.array([[0,0],[0,0]]),np.array([[1,1]]),sparse.csr_matrix([[1,2]]),[0,0])
