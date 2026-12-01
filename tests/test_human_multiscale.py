import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csc_matrix

from marrow.common import config
from marrow.multiscale.cohort import CohortBuilder, PairedManifest
from marrow.multiscale.human import Alignment, Cache, HumanStudy, ProgramModel
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.shells import ShellSimplex

class HumanMultiscaleTests(unittest.TestCase):
    def test_shell_coherence(self):
        shell=torch.tensor([[[2,1,0,0,0,17],[3,0,1,1,0,35],[2,2,1,0,1,70]]],dtype=torch.float32)
        counts=shell.cumsum(-2);self.assertTrue(torch.equal(ShellSimplex.partition(counts),shell))
        expected=torch.log1p(1e4*counts[...,:5]/counts.sum(-1,keepdim=True))
        s=ShellSimplex(); h=s.encode(counts); mass=s.mass(h); prediction=s.scores(mass)
        self.assertTrue(torch.allclose(prediction,expected,atol=.02))
        self.assertTrue(torch.allclose(mass.sum((-1,-2)),torch.ones(1)))
        with self.assertRaises(ValueError):s.partition(counts.flip(-2))

    def test_shell_meanflow_gradients(self):
        torch.manual_seed(7);x=torch.randn(4,3,8);y=torch.randn(4,17);res=torch.randn(4,3,5)
        model=ProgramModel(8,8,'shell_meanflow',True); groups=torch.arange(4); stages=torch.zeros(4,dtype=torch.long);xy=torch.randn(4,2);counts=torch.ones(4,3,6).cumsum(1)
        loss,_,_=model.loss(x,y,counts,res,groups,stages,groups,xy,.1);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        sample,_=model.sample(x,3,torch.Generator().manual_seed(7));self.assertEqual(sample.shape,(3,4,17))

    def test_alignment_no_valid_negatives(self):
        model=Alignment(4,8); x=torch.randn(3,3,4); y=torch.randn(3,3,5); groups=torch.arange(3);xy=torch.zeros(3,2)
        self.assertEqual(model(x,y,groups,groups,groups,xy).item(),0)

    @staticmethod
    def fixture(root):
        panel=ProgramPanel();rng=np.random.default_rng(2);rows=[]
        for i,sid in enumerate(['GSM9035029','GSM9035030','GSM9035031','GSM9035032']):
            n=24; ids=np.asarray([f'cell-{j}' for j in range(n)],dtype='S');xy=rng.uniform(80,176,(n,2));a=rng.integers(0,4,(len(panel.genes),n),dtype=np.int32);a[rng.random(a.shape)>.04]=0
            for g in panel.programs['wnt_core']:a[panel.genes.index(g)]+=rng.integers(0,3,n)
            m=csc_matrix(a);path=root/f'{sid}.h5'
            with h5py.File(path,'w') as f:
                g=f.create_group('matrix');g['data']=m.data;g['indices']=m.indices;g['indptr']=m.indptr;g['shape']=m.shape;g['barcodes']=ids;ft=g.create_group('features');ft['name']=np.asarray(panel.genes,dtype='S');ft['feature_type']=np.asarray(['Gene Expression']*len(panel.genes),dtype='S')
            cp=root/f'{sid}.csv';pd.DataFrame(dict(cell_id=ids.astype(str),x_centroid=xy[:,0],y_centroid=xy[:,1])).sample(frac=1,random_state=3).to_csv(cp,index=False)
            ip=root/f'{sid}.npy';np.save(ip,rng.integers(1,255,(256,256),dtype=np.uint8))
            rows.append(dict(slide=sid,matrix=str(path),cells=str(cp),image=str(ip),pixel_um=1.,origin_um=[0,0],patient=None))
        mp=root/'manifest.json';mp.write_text(json.dumps(rows));return mp

    def test_actual_file_contract_end_to_end(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);mp=self.fixture(root);cfg=config('configs/multiscale_human.yaml');cfg.update(encoder='texture',resize=24,image_batch=8,center_cap=12,folds=2,hidden=8,epochs=1,steps_per_epoch=1,per_group=4,draws=4,eval_batch=8,export_chunk=8,threads=1,reliability_repeats=2)
            with self.assertRaises(ValueError):PairedManifest(mp,False,True)
            CohortBuilder(cfg,'cpu').run(PairedManifest(mp,True,True),root/'cache')
            cache=Cache(root/'cache');self.assertEqual(cache.data['counts'].shape,(48,3,6))
            self.assertEqual(len(pd.read_csv(root/'cache/reliability.csv')),4*3*6*2)
            HumanStudy(cfg,'cpu').run(cache,root/'study')
            tab=pd.read_csv(root/'study/specimen_metrics.csv');self.assertEqual(len(tab),4*3*6*len(cfg['variants']));self.assertFalse(tab.duplicated(['fold','model','slide','radius_um','program']).any())
            self.assertTrue(np.isfinite(tab.mae).all())
            audit=json.loads((root/'study/audit.json').read_text());self.assertTrue(audit['provisional'])
            self.assertTrue(all(not(set(f['train'])&set(f['test'])) for f in audit['folds']))
            from marrow.multiscale.exports import PredictionAudit
            PredictionAudit(root/'study').run_audit(root/'verified','image:shell_meanflow:clip')
            self.assertEqual(json.loads((root/'verified/verification.json').read_text())['metrics'],len(tab))
            first=json.loads((root/'study/predictions/index.json').read_text())[0]
            with np.load(root/'study/predictions'/first['file'],allow_pickle=False) as z:self.assertEqual(z['draws'].shape[2:],(3,5))

if __name__=='__main__':unittest.main()
