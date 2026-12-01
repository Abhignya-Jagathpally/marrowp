import numpy as np
import pandas as pd
import json, yaml, pytest
from marrow.data.regions import RegionBuilder
from marrow.data.xenium import Slide
from marrow.models.region_predictor import views
from scripts.attach_reviewed_cell_types import attach


def test_availability_and_support():
    b=RegionBuilder({'seed':7,'regional':{'min_cells':1,'cell_types':['plasma','unknown'],'nuclear_patches':{'max_patches':3}}},None)
    xy=np.array([[10,10],[20,20],[40,40],[50,50]],float)
    s=Slide('p','s',np.array(['a','b','c','d']),xy,np.arange(4096).reshape(64,64),1,np.zeros(2),cell_types=np.array(['plasma','unknown','unknown','unknown']))
    r=b.build(s,np.ones((4,2)),32)
    np.testing.assert_allclose(r.annotation_availability,[[.5,1],[1,.5]])
    np.testing.assert_allclose(views(r,'boosted_composition_availability')[:,-2:],r.annotation_availability)
    assert views(r,'boosted_composition_availability_local_nuclear').shape[1]==46
    assert views(r,'boosted_composition_local_nuclear').shape[1]==48
    s.cell_types=None
    t=b.build(s,np.ones((4,2)),32)
    np.testing.assert_array_equal(r.grid,t.grid)
    np.testing.assert_array_equal(r.counts,t.counts)
    np.testing.assert_array_equal(r.geometry,t.geometry)


def test_partial_attach_is_explicit(tmp_path):
    p=tmp_path/'cells.csv';pd.DataFrame(dict(cell_id=['a','b','c'],x_centroid=[1,2,3],y_centroid=[2,3,4])).to_csv(p,index=False)
    m=tmp_path/'manifest.json';m.write_text(json.dumps([dict(slide='S',patient='P',cells=str(p))]))
    l=tmp_path/'labels.csv';pd.DataFrame(dict(slide=['S'],cell_id=['a'],cell_type=['plasma'])).to_csv(l,index=False)
    c=tmp_path/'cfg.yaml';c.write_text(yaml.safe_dump({'regional':{'variants':['boosted_local']}}))
    with pytest.raises(ValueError): attach(m,l,c,tmp_path/'fail','reviewer','source',0)
    attach(m,l,c,tmp_path/'out','reviewer','source',0,True)
    r=json.loads((tmp_path/'out/manifest.json').read_text());t=pd.read_csv(r[0]['cells']);assert t.cell_type.tolist()==['plasma','unknown','unknown']
    cfg=yaml.safe_load((tmp_path/'out/config.yaml').read_text());assert 'boosted_composition_availability' in cfg['regional']['variants']
    assert json.loads((tmp_path/'out/provenance.json').read_text())['partial_diagnostic']
