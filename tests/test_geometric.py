import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from scipy import sparse
from marrow.geometric.graph import TissueGraph
from marrow.geometric.field import FieldVelocity
from marrow.geometric.design import CrossFit,StableScaler
from marrow.geometric.study import GeometricStudy,SpatialPairs,POINT_MODELS,FIELD_MODELS
from marrow.geometric.verify import FieldAudit
from marrow.geometric.coherence import SharedSupport, CoherentStudy
from marrow.geometric.specificity import DominantGeneAudit


class GeometricTests(unittest.TestCase):
    def test_graph(self):
        xy=np.array([[0.,0.],[10,0],[20,0],[500,0]])
        g=TissueGraph.build(xy,30,3);self.assertEqual(g.diagnostics['isolated'],1)
        np.testing.assert_allclose(g.transition.sum(1),1)
        np.testing.assert_allclose(g.features(np.ones((4,2)))[:,:6],0,atol=1e-6)
        x=np.arange(8).reshape(4,2).astype('float32');bands=g.features(x).reshape(4,4,2)
        np.testing.assert_allclose(bands.sum(1),x,atol=1e-6)
        op=g.torch('cpu');np.testing.assert_allclose(op.apply(torch.tensor(x)[None]).numpy()[0],g.transition@x,atol=1e-6)
        self.assertTrue((g.lengths<=30).all())

    def test_noise(self):
        g=TissueGraph.build(np.array([[0,0],[1,0],[2,0.]]),3,2).torch('cpu')
        eps=torch.randn(10000,3,1,generator=torch.Generator().manual_seed(7));z=g.noise(eps,.35).squeeze(-1)
        self.assertTrue(torch.allclose(z.var(0),torch.ones(3),atol=.05));self.assertGreater(float(torch.corrcoef(z.T)[0,1]),.05)

    def test_flow_identity_and_gradient(self):
        g=TissueGraph.build(np.array([[0,0],[1,0],[2,0.]]),3,2).torch('cpu');net=FieldVelocity(17,4,8)
        y=torch.randn(1,3,17);c=torch.randn(1,3,4);eps=torch.randn_like(y);t=torch.ones(1,1,1)*.5
        a=net.loss(y,c,g,.35,noise=eps,times=(t,t));b=net.loss(y,c,g,.35,flow=True,noise=eps,times=(t,t));torch.testing.assert_close(a,b)
        l=net.loss(y,c,g,.35,noise=eps,times=(t/2,t));l.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(net.sample(c,g,.35,3,torch.Generator().manual_seed(7)).shape,(3,3,17))

    def test_crossfit_no_heldout_outcomes(self):
        rng=np.random.default_rng(7);g=np.repeat(np.arange(5),8);x=rng.normal(size=(40,3));y=rng.normal(size=(40,2));tr=np.arange(32);te=np.arange(32,40)
        a,b,_=CrossFit(5,3).run(x,y,g,tr,te);y[te]+=1000;c,d,_=CrossFit(5,3).run(x,y,g,tr,te)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

    def test_near_constant_scaling(self):
        x=np.array([[1,1e-15],[2,2e-15],[3,3e-15]]);s=StableScaler().fit(x);z=s.transform(np.array([[1e10,2.]]));np.testing.assert_allclose(z,[[8.,0.]])

    def test_spatial_score(self):
        x=np.array([[0,0],[10,0],[40,0],[90,0.]]);a=np.arange(4*3*6).reshape(4,3,6);rows=list(SpatialPairs(x,7).scores(a,np.repeat(a[None],3,0)))
        self.assertTrue(all(r['variogram']<1e-12 for r in rows if r['pairs']))

    def test_shared_field(self):
        xy=np.column_stack((np.arange(7)*12.,np.zeros(7)));g=SharedSupport(xy,[1,3,5]);rng=np.random.default_rng(7);truth=rng.uniform(1,4,size=(2,len(g.covered),6)).astype("float32");shell=g.aggregate(truth);mass=shell/shell.sum((-1,-2),keepdims=True)
        q,x,stats=g.fit(mass,np.repeat(100.,3),np.repeat(2.,6),iterations=30);self.assertLess(stats["objective_after"],stats["objective_before"]);np.testing.assert_allclose(q.sum((-1,-2)),1,atol=1e-6);s=g.aggregate(x);np.testing.assert_allclose(q,s/s.sum((-1,-2),keepdims=True),atol=1e-6);self.assertTrue((x>=0).all())

    def test_raw_shared_pipeline(self):
        from test_human_multiscale import HumanMultiscaleTests
        from marrow.common import config,digest
        from marrow.multiscale.cohort import CohortBuilder,PairedManifest
        from marrow.multiscale.human import Cache
        from sklearn.model_selection import GroupKFold
        with TemporaryDirectory() as td:
            root=Path(td);manifest=HumanMultiscaleTests.fixture(root);cfg=config('configs/multiscale_human.yaml');cfg.update(encoder='texture',resize=24,image_batch=8,center_cap=8,threads=1,reliability_repeats=2)
            CohortBuilder(cfg,'cpu').run(PairedManifest(manifest,True,True),root/'cache');cache=Cache(root/'cache')
            folds=[]
            for k,(tr,te) in enumerate(GroupKFold(2).split(cache.group,groups=cache.group)):
                folds.append(dict(fold=k,train=sorted(set(cache.group[tr])),test=sorted(set(cache.group[te])),test_slides=sorted(set(cache.slide[te]))))
            prior=root/'prior.json';prior.write_text(json.dumps(dict(cache_sha256=digest(cache.path/'manifest.json'),folds=folds)))
            cfg=config('configs/geometric.yaml');cfg.update(threads=1,folds=2,inner_folds=2,hidden=8,epochs=1,draws=4,draw_batch=2,models=['control:field','combined:field','combined:iid','control:count','combined:count'])
            GeometricStudy(cfg).run(cache,root/'study',prior);FieldAudit().run(root/'study',root/'verified')
            CoherentStudy().run(cache,manifest,root/'study',root/'shared',['control:field','combined:field'],iterations=10,batch=2)
            FieldAudit().run(root/'shared',root/'shared_verified')
            result=json.loads((root/'shared_verified/verification.json').read_text());self.assertEqual(result['shared_fields_verified'],8)
            old=cache.data['counts'].copy();DominantGeneAudit().run(cache,manifest,root/'dominance',['FRZB','IRF4']);np.testing.assert_array_equal(old.sum(-1),cache.data['counts'].sum(-1));self.assertTrue((cache.data['counts'][...,:2]<=old[...,:2]).all())

    def test_end_to_end(self):
        rng=np.random.default_rng(7);n=48;g=np.repeat(['a','b','c','d','e','f'],8);x=np.tile(np.arange(8)*12.,6);xy=np.column_stack((x,np.zeros(n)));shell=rng.poisson(3,size=(n,3,6))+1;counts=shell.cumsum(1);y=np.log1p(1e4*counts[...,:5]/counts.sum(-1,keepdims=True)).astype('float32')
        cfg=dict(seed=7,threads=1,radius_um=128,neighbors=4,pca_components=3,folds=3,inner_folds=2,ridge_alpha=10,residual_alpha=50,shrinkage=.25,rho=.35,hidden=8,epochs=1,lr=.001,draws=4,draw_batch=2,pair_cap=20,models=list(POINT_MODELS+FIELD_MODELS))
        with TemporaryDirectory() as td:
            root=Path(td);(root/'manifest.json').write_text('{}');cache=SimpleNamespace(path=root,audit={'provisional':True},group=g,stage=np.repeat('MM',n),slide=g,y=y,data=dict(ids=np.asarray([str(i) for i in range(n)]),xy=xy,counts=counts,texture=rng.normal(size=(n,3,3)).astype('float32'),embedding=rng.normal(size=(n,3,5)).astype('float32'),geometry=rng.normal(size=(n,3,3)).astype('float32'),composition=rng.normal(size=(n,3,2)).astype('float32')))
            GeometricStudy(cfg).run(cache,root/'out');FieldAudit().run(root/'out',root/'verified')
            v=json.loads((root/'verified/verification.json').read_text());self.assertEqual(v['metrics'],len(cfg['models'])*6*18)


if __name__=='__main__':unittest.main()
