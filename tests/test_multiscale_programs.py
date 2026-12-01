import unittest
import numpy as np
from scipy import sparse
from marrow.multiscale.programs import ProgramPanel


class TestPrograms(unittest.TestCase):
    def test_pool_union_and_missing(self):
        p = ProgramPanel()
        genes = p.genes
        a = np.zeros((3,len(genes)), dtype=int)
        a[0,genes.index(p.programs['wnt_core'][0])] = 2
        a[1,genes.index(p.programs['adhesion_survival'][0])] = 3
        y,d = p.aggregate(sparse.csr_matrix(a),genes,np.array([[0,0],[10,0],[100,0]]),np.arange(3))
        self.assertEqual(d[0,1],5)
        self.assertTrue(np.isnan(y[2]).all())
        self.assertAlmostEqual(ProgramPanel.with_union(y)[0,1,0],np.log1p(10000))
