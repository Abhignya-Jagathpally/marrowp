import numpy as np
import pytest
import torch

from marrow.biology.programs import ProgramRegistry, proportions
from marrow.data.graph import SpatialGraph
from marrow.models.morphospatial import MechanismDecoder, count_nll
from marrow.evaluation.metrics import recoverability


def registry():
    return ProgramRegistry({'universe':['WNT5A','ROR2','ACTB'], 'programs':{
        'ligand':{'weights':{'WNT5A':1}}, 'receptor':{'weights':{'ROR2':1}},
        'combined':{'weights':{'WNT5A':1,'ROR2':1}}}})


def test_bands_no_self_or_cross_band_duplication():
    graph=SpatialGraph(np.array([[0,0],[10,0],[20,0],[50,0]]),[15,30,60],5,30)
    for i,row in enumerate(graph.indices):
        valid=row[row>=0]; assert i not in valid and len(set(valid))==len(valid)
    assert graph.degree[0].tolist()==[1,1,1]


def test_coherent_programs_and_isolate():
    r=registry(); graph=SpatialGraph(np.array([[0,0],[10,0],[100,0]]),[15,30],5,30)
    p=np.array([[.1,.2,.7],[.3,.1,.6],[.2,.2,.6]]) # alphabetical ROR2, WNT5A
    y,names=r.endpoints(p,graph,np.ones(3,bool))
    np.testing.assert_allclose(np.expm1(y[:,2]),np.expm1(y[:,0])+np.expm1(y[:,1]),rtol=1e-5)
    assert np.isnan(y[2,3:]).all()
    assert y[0,-1]>0


def test_count_loss_gradients_and_masked_attention():
    r=registry(); model=MechanismDecoder(8,2,r.membership(),12,'joint_attention')
    geometry=torch.ones(4,2); center=torch.randn(4,8); neighbors=torch.randn(4,2,3,8); dist=torch.ones(4,2,3); mask=torch.zeros(4,2,3,dtype=torch.bool)
    p,k=model(geometry,center,neighbors,dist,mask)
    q,_=model(geometry,center,neighbors*100,dist,mask)
    torch.testing.assert_close(p,q); torch.testing.assert_close(p.sum(-1),torch.ones(4))
    loss=count_nll(torch.tensor([[1.,2.,20.]]*4),p,k).mean(); loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)


def test_neighbor_only_does_not_use_center():
    model=MechanismDecoder(8,2,registry().membership(),12,'neighbors').eval()
    g=torch.zeros(2,2); h=torch.randn(2,8); n=torch.randn(2,2,3,8); d=torch.ones(2,2,3); m=torch.ones(2,2,3,dtype=torch.bool)
    torch.testing.assert_close(model(g,h,n,d,m)[0],model(g,h*100,n,d,m)[0])


def test_registry_rejects_missing_genes_and_empty_other():
    with pytest.raises(ValueError): ProgramRegistry({'universe':['A'],'programs':{'x':{'weights':{'A':1}}}})
    with pytest.raises(ValueError): ProgramRegistry({'universe':['A','B'],'programs':{'x':{'weights':{'C':1}}}})


def test_shapley_efficiency():
    import pandas as pd
    rows=[dict(patient=p,endpoint='x',variant=v,mae=e) for p in ['a','b','c'] for v,e in [('geometry',.5),('local',.3),('neighbors',.4),('joint_mean',.2)]]
    r=recoverability(pd.DataFrame(rows),{'seed':1,'evaluation':{'bootstrap':20}}).set_index('contrast').gain
    assert r.local_shapley+r.neighbor_shapley==pytest.approx(r.total_gain)


def test_zero_depth_is_not_measurement():
    p,valid=proportions(np.array([[0,0],[1,3]])); assert valid.tolist()==[False,True]; assert p[1].sum()==1
