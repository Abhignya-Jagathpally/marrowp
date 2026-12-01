import numpy as np
from marrow.data.nuclear import NuclearPatchEncoder
from marrow.data.regions import RegionBuilder
from marrow.data.xenium import Slide
from marrow.models.region_predictor import views


def test_patch_support_and_determinism():
    e=NuclearPatchEncoder(patch_um=12,max_patches=2)
    t=np.arange(64**2,dtype=np.float32).reshape(64,64)/4096
    c=np.array([[2,2],[20,20],[30,30],[40,40]])
    z,n,k=e.encode(t,c,1,(0,0)); assert (n,k)==(3,2) and z.shape==(24,)
    np.testing.assert_array_equal(z,e.encode(t,c[::-1],1,(0,0))[0])
    assert e.encode(t,c[:1],1,(0,0))[1:]==(0,0)


def test_region_features_do_not_use_rna():
    b=RegionBuilder({'seed':7,'regional':{'min_cells':1,'nuclear_patches':{'max_patches':3}}},None)
    xy=np.array([[10,10],[20,20],[40,40],[50,50]],float)
    s=Slide('p','s',np.array(['a','b','c','d']),xy,np.arange(4096).reshape(64,64),1,np.zeros(2))
    a=b.build(s,np.ones((4,2)),32); c=b.build(s,None,32)
    for v in ['boosted_geometry','boosted_local','boosted_nuclear','boosted_local_nuclear']:
        np.testing.assert_array_equal(views(a,v),views(c,v))
    assert [views(a,v).shape[1] for v in ['boosted_geometry','boosted_local','boosted_nuclear','boosted_local_nuclear']]==[5,20,29,44]


def test_annotation_join(tmp_path):
    import json,pandas as pd,yaml,pytest
    from scripts.attach_reviewed_cell_types import attach
    p=tmp_path/'cells.csv'; pd.DataFrame(dict(cell_id=['a','b'],x_centroid=[1,2],y_centroid=[2,3])).to_csv(p,index=False)
    m=tmp_path/'manifest.json';m.write_text(json.dumps([dict(slide='S',patient='P',cells=str(p))]))
    l=tmp_path/'labels.csv';pd.DataFrame(dict(slide=['S'],cell_id=['a'],cell_type=['plasma'])).to_csv(l,index=False)
    c=tmp_path/'cfg.yaml'; c.write_text(yaml.safe_dump({'regional':{'variants':['boosted_local']}}))
    attach(m,l,c,tmp_path/'out','reviewer','source',.5)
    r=json.loads((tmp_path/'out/manifest.json').read_text()); t=pd.read_csv(r[0]['cells']);assert t.cell_type.tolist()==['plasma','unknown']
    with pytest.raises(ValueError): attach(m,l,c,tmp_path/'failed','reviewer','source',.9)
