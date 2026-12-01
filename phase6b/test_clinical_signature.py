import gzip, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from clinical_signature import platform_map, read_selected, review, select_model, metrics
class TestSignature(unittest.TestCase):
    def test_map(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'map.gz'
            with gzip.open(p,'wt') as f: f.write('!platform_table_begin\nID\tGene Symbol\n123_at\tA\n124_s_at\tA\n125_at\tA /// B\n126_at\tB\n!platform_table_end\n')
            self.assertEqual(platform_map(p,{'A','B'}),{'123_at':'A','126_at':'B'})
    def test_read_only_selected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.gz'
            with gzip.open(p,'wt') as f: f.write('!series_matrix_table_begin\n"ID_REF"\t"GSM1"\t"GSM2"\n"123_at"\t3\tNOT_READ\n!series_matrix_table_end\n')
            self.assertEqual(read_selected(p,{'123_at':'A'},{'GSM1':'S1'}).iloc[0,0],2.)
    def test_review_reject_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.csv'; a=pd.DataFrame(index=['A','B'])
            pd.DataFrame(dict(sample_title=['A','B'],patient_id=['P','P'],identity_source=['x','x'],reviewer=['r','r'],approved=['yes','yes'])).to_csv(p,index=False)
            with self.assertRaises(ValueError): review(p,a)
    def test_model_and_metrics(self):
        rng=np.random.default_rng(42); y=np.tile([0,1],24); s=np.repeat([24,25,40],16); X=rng.normal(0,.1,(48,20)); X[:,0]+=y
        m,rows=select_model(X,y,s); self.assertEqual(len(rows),12); self.assertGreater(metrics(y,m.decision_function(X),.5)['auroc'],.9)
        null=metrics(y,np.zeros(len(y)),.5); self.assertAlmostEqual(null['auroc'],.5); self.assertAlmostEqual(null['p_auc_gt_half'],1.)
if __name__=='__main__': unittest.main()
