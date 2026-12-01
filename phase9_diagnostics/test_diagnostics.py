import unittest
import pandas as pd
import numpy as np
from phase9_diagnostics.main import wide_table,diagnostics,verify_folds,compare_metrics,VAR
class Tests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(patient='p',slide='s',fold=0,grid_x=x,grid_y=y,endpoint='MZB1',actual=float(x+y),depth=1,variant=v,predicted=5. if v=='median' else float(x+y+3)) for x in range(12) for y in range(12) for v in VAR])
    def test_centered(self):
        w=wide_table(self.fixture()); m,d=diagnostics(w); a=m[m.variant=='image_texture'].iloc[0]; self.assertAlmostEqual(a.mae,3); self.assertAlmostEqual(a.centered_mae,0); self.assertAlmostEqual(a.spearman,1); self.assertTrue((d.n>=0).all()); self.assertEqual(compare_metrics(m,m)['mae'],0)
    def test_missing_variant(self):
        with self.assertRaises(ValueError): wide_table(self.fixture().iloc[:-1])
    def test_bad_target(self):
        f=self.fixture(); f.loc[0,'actual']=123
        with self.assertRaises(ValueError): wide_table(f)
    def test_missing_target(self):
        f=self.fixture(); f.loc[:7,'actual']=np.nan; f.loc[:7,'depth']=0; w=wide_table(f); self.assertEqual(w.actual.isna().sum(),1)
    def test_fold_overlap(self):
        with self.assertRaises(ValueError): verify_folds(wide_table(self.fixture()),{'folds':[{'fold':0,'train':['p'],'test':['p']}]})
if __name__=='__main__':unittest.main()
