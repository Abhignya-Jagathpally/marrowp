import tempfile, unittest, json
from unittest.mock import patch
import pandas as pd
import torch
from pathlib import Path
import numpy as np
from scipy import sparse
from phase9_tiles.main import ImageGrid, MolecularJoin, ring, feature_views, Study, FrozenEncoder
import yaml
C=yaml.safe_load((Path(__file__).parent/'config.yaml').read_text())
class Tests(unittest.TestCase):
 def test_no_molecular_read(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); z=np.zeros((256,256),np.float32);z[:128,:128]=1;z[::5,::5]=.2;np.save(p/'im.npy',z)
   (p/'manifest.json').write_text(json.dumps([dict(slide='x',patient='p',image='im.npy',pixel_um=1,origin_um=[0,0],matrix='DOES_NOT_EXIST',cells='DOES_NOT_EXIST')]))
   ImageGrid(C,None).run(p/'manifest.json',p/'out'); a=json.loads((p/'out/audit.json').read_text());self.assertEqual(a['entries'][0]['eligible'],1)
 def test_pool_zero_and_missing(self):
  j=MolecularJoin(C); genes=j.universe; counts=np.zeros((3,336));counts[0,genes.index('MZB1')]=2;counts[0,0]=2;counts[1,0]=3;counts[2,0]=5
  y,d,n,g=j.pool(np.array([[0,0],[1,0],[2,0]]),np.array([[1,1],[130,1],[999,999]]),sparse.csr_matrix(counts),genes,np.zeros(2));self.assertAlmostEqual(y[0,0],np.log1p(5000));self.assertEqual(y[1,0],0);self.assertTrue(np.isnan(y[2,0]));self.assertEqual(n.sum(),2)
 def test_ring(self):
  r,n=ring(np.array([[0,0],[1,0],[4,0]]),np.array([[1],[3],[9]]));np.testing.assert_array_equal(n,[1,1,0]);np.testing.assert_array_equal(r[:,0],[3,1,0])
 def test_feature_isolation(self):
  d=dict(basic=np.ones((2,6)),texture=np.ones((2,6)),embedding=np.ones((2,3)),context=np.zeros((2,3)),degree=np.array([1,1]),assay_geometry=np.ones((2,3)))
  a=feature_views(d);d['assay_geometry']=d['assay_geometry']*9;b=feature_views(d)
  for key in ('image_signal','image_texture','image_embedding','image_context'): np.testing.assert_array_equal(a[key],b[key])
  self.assertFalse(np.array_equal(a['assay_geometry'],b['assay_geometry']))
 def test_encoder_shape_fixture(self):
  # Random weights ONLY to exercise tensor plumbing, never a production substitute.
  from torchvision.models import resnet18
  torch.set_num_threads(2); enc=FrozenEncoder.__new__(FrozenEncoder); enc.model=resnet18(weights=None);enc.model.fc=torch.nn.Identity();enc.model.eval()
  z=enc.encode([np.zeros((31,32),np.float32),np.ones((32,31),np.float32)]);self.assertEqual(z.shape,(2,512));self.assertTrue(np.isfinite(z).all())
 def test_grouped_oof_fixture(self):
  cfg=dict(C,endpoints=['MZB1'],ridge_alphas=[1]);rng=np.random.default_rng(7); ds=[]
  for i in range(5):
   ds.append(dict(patient=str(i),slide=str(i),grid=np.array([[0,0],[1,0],[2,0],[3,0]]),basic=rng.random((4,6)),texture=rng.random((4,6)),embedding=rng.random((4,3)),context=rng.random((4,3)),degree=np.ones(4),assay_geometry=rng.random((4,3)),y=np.array([[0.],[1.],[2.],[np.nan]]),depth=np.array([1,2,3,0])))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'audit.json').write_text('{}')
   with patch.object(MolecularJoin,'load',return_value=(ds,[])): Study(cfg).run('unused',p,p/'out')
   a=json.loads((p/'out/audit.json').read_text()); self.assertTrue(all(not set(f['train'])&set(f['test']) for f in a['folds']));q=pd.read_csv(p/'out/oof_predictions.csv.gz');self.assertEqual(len(q),5*4*8);self.assertEqual(q.actual.isna().sum(),5*8)
if __name__=='__main__': unittest.main()
