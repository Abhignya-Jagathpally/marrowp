import unittest
import numpy as np
from marrow.biology.screen.main import Registry,Neighborhood,score,corr
class TestScreen(unittest.TestCase):
    def test_registry(self):
        r=Registry(); self.assertEqual(len(r.programs['wnt_camdr']),15);self.assertEqual(len(r.programs['wnt_core']),8);self.assertEqual(len(r.programs['adhesion_survival']),7)
    def test_neighbors(self):
        xy=np.array([[0,0],[30,0],[61,0]],float); a=Neighborhood.adjacency(xy,np.arange(3),30);np.testing.assert_array_equal(a.toarray(),[[1,1,0],[1,1,0],[0,0,1]])
    def test_single(self):
        a=Neighborhood.adjacency(np.zeros((3,2)),np.array([2,0]),0);np.testing.assert_array_equal(a.toarray(),[[0,0,1],[1,0,0]])
    def test_missing(self):
        x=score(np.array([0,0,1]),np.array([0,5,5]));self.assertTrue(np.isnan(x[0]));self.assertEqual(x[1],0);self.assertAlmostEqual(x[2],np.log1p(2000))
    def test_correlations(self):
        p,s,n=corr(np.array([1,2,3,np.nan]),np.array([3,2,1,2]));self.assertAlmostEqual(p,-1);self.assertAlmostEqual(s,-1);self.assertEqual(n,3)
    def test_partition(self):
        r=Registry(); z=np.ones((3,len(r.union)),dtype=int); a=Neighborhood.adjacency(np.array([[0,0],[20,0],[100,0]]),np.arange(3),30); half=np.random.default_rng(1).binomial(z,.5);np.testing.assert_array_equal((a@half)@r.W+(a@(z-half))@r.W,(a@z)@r.W)
    def test_end_to_end(self):
        import tempfile, pathlib, json, h5py, pandas as pd
        from scipy import sparse
        from marrow.biology.screen.main import Screen
        r=Registry()
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp); ids=np.array(['a','b','c','d','e','f'],dtype='S'); arr=np.zeros((len(r.genes),6),dtype=int);arr[:100,:]=1;arr[r.genes.index('WNT5A'),:]=np.arange(6)*5;x=sparse.csc_matrix(arr)
            with h5py.File(d/'m.h5','w') as f:
                m=f.create_group('matrix');m['data']=x.data;m['indices']=x.indices;m['indptr']=x.indptr;m['shape']=x.shape;m['barcodes']=ids;m.create_group('features')['name']=np.array(r.genes,dtype='S')
            pd.DataFrame({'cell_id':[v.decode() for v in ids],'x_centroid':np.arange(6)*40,'y_centroid':0}).to_csv(d/'c.csv',index=False)
            (d/'manifest.json').write_text(json.dumps([{'slide':'GSM9035029','matrix':'m.h5','cells':'c.csv'}]));Screen(r,repeats=2,cap=6).run(d/'manifest.json',d/'out',allow_subset=True)
            self.assertEqual(len(pd.read_csv(d/'out/specimen_reliability.csv')),24);self.assertEqual(len(pd.read_csv(d/'out/split_repeats.csv')),48)
