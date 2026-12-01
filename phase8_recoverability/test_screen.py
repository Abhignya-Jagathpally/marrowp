import unittest
import numpy as np
from scipy import sparse
from screen import RankScreen, load

class TestScreen(unittest.TestCase):
    def test_lock(self):
        u,w=load(); self.assertEqual(len(u),292); self.assertEqual(np.count_nonzero(w),9)
    def test_score_ties_and_zero(self):
        x=RankScreen([1,-1,0]); s=x.scores([[2,0,0],[0,0,0],[5,5,5]])
        self.assertAlmostEqual(s[0],(3-1.5)/8); self.assertTrue(np.isnan(s[1])); self.assertEqual(s[2],0)
    def test_pooled_not_mean(self):
        x=RankScreen([1,-1,0],min_cells=2); c=sparse.csr_matrix([[1,0,0],[0,8,2],[7,0,0]])
        tile,n,a=x.aggregate(c,np.array([[1,1],[2,2],[40,40]]),32,0)
        np.testing.assert_array_equal(a,[[1,8,2]]); np.testing.assert_array_equal(n,[2]); self.assertNotAlmostEqual(x.scores(a)[0],np.mean(x.scores(c.toarray()[:2])))
    def test_split_reproducible(self):
        x=RankScreen([1,-1,0]); a=np.array([[100,2,10],[10,50,15],[5,2,60],[0,0,0]])
        s=x.summarize(a,np.random.default_rng(7)); t=x.summarize(a,np.random.default_rng(7)); self.assertEqual(s,t); self.assertEqual(s['positive_depth'],3)
    def test_empty(self):
        x=RankScreen([1,-1,0]); s=x.summarize(np.zeros((0,3),int),np.random.default_rng(7)); self.assertEqual(s['valid_split_repeats'],0)

if __name__=='__main__': unittest.main()
