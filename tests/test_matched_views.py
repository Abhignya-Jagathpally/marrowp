import numpy as np
import pandas as pd
from types import SimpleNamespace
from marrow.models.region_predictor import views, RegionPredictor, BOOSTED_VIEWS
from marrow.training.regional import RegionalStudy
from sklearn.ensemble import HistGradientBoostingRegressor


def test_matched_views():
    r=SimpleNamespace(geometry=np.ones((9,3)),local=np.arange(135).reshape(9,15),context=np.arange(270).reshape(9,30),grid=np.zeros((9,2)),composition=np.arange(36).reshape(9,4),annotation_availability=np.arange(18).reshape(9,2),nuclear=np.arange(216).reshape(9,24))
    for nonlinear,base in BOOSTED_VIEWS.items():
        np.testing.assert_array_equal(views(r,nonlinear),views(r,base))
    assert [views(r,v).shape[1] for v in ('boosted_geometry','boosted_local','boosted_neighbors','boosted')]==[3,18,33,48]


def test_same_estimator_and_loss():
    x=np.arange(90).reshape(30,3); y=np.arange(30,dtype=float); g=np.repeat(['a','b','c'],10)
    predictor=RegionPredictor({'ridge_alphas':[1], 'boosted_l2':[1]},7)
    for v in BOOSTED_VIEWS:
        m=predictor.fit_once(x,y,g,v,1,True)
        assert isinstance(m.estimator,HistGradientBoostingRegressor)
        assert m.estimator.loss=='absolute_error'
        assert m.estimator.max_iter==80 and m.estimator.max_leaf_nodes==7


def test_spatial_and_paired_report(tmp_path):
    study=RegionalStudy({'seed':7,'regional':{'bootstrap':100,'minimum_gain':.05}},None,tmp_path)
    rows=[]
    for patient in ['a','b']:
        for i in range(4):
            for v in ['median','geometry','local','neighbors','joint','boosted_geometry','boosted_local','boosted_neighbors','boosted','boosted_shifted']:
                pred=2. if v=='median' else i+({'boosted_geometry':1.,'boosted_local':.5,'boosted':0.}.get(v,.8))
                rows.append(dict(patient=patient,slide=patient,scale_um=64,grid_x=i,grid_y=0,endpoint='A',variant=v,actual=float(i),predicted=pred))
    study.report(pd.DataFrame(rows),'oof')
    d=pd.read_csv(tmp_path/'oof_recoverability.csv').set_index('contrast')
    assert np.isclose(d.loc['boosted_local_gain','gain'],.5)
    assert np.isclose(d.loc['boosted_context_gain','gain'],.5)
    assert d.sign_p.isna().all()
    s=pd.read_csv(tmp_path/'oof_spatial_summary.csv').set_index('variant')
    assert s.loc['median','defined_rank_patients']==0
    assert np.isclose(s.loc['boosted','median_rank'],1.)
