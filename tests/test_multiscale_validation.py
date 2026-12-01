import unittest
import numpy as np
from marrow.multiscale.validation import PatientFolds,score_samples


class TestValidation(unittest.TestCase):
    def test_group_disjoint_and_coverage(self):
        p=np.repeat(np.arange(6),4); all_test=[]
        for a,b in PatientFolds(p,3):
            self.assertFalse(set(p[a])&set(p[b]));all_test.extend(b)
        self.assertEqual(sorted(all_test),list(range(len(p))))

    def test_crps_and_energy(self):
        y=np.zeros((2,1,1)); draws=np.stack([y-1,y+1]); crps,energy=score_samples(y,draws)
        np.testing.assert_allclose(crps,.5);np.testing.assert_allclose(energy,.5)
