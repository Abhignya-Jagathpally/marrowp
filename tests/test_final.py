import json
from pathlib import Path
import numpy as np
import pytest
import tifffile
from scipy import sparse
from marrow.data.geo import GeoCatalog
from marrow.data.regions import RegionBuilder, region_targets
from marrow.data.xenium import Slide
from marrow.biology.programs import ProgramRegistry
from marrow.models.region_predictor import weights, weighted_median, RegionPredictor, views
from scripts.project_dapi import project
from scripts.freeze_registry import freeze


def test_geo_soft_parser():
    lines=['^SAMPLE = GSM123\n','!Sample_title = sample a\n','!Sample_supplementary_file_1 = ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSMnnn/GSM123/suppl/a_cell_feature_matrix.h5\n','^PLATFORM = GPL1\n','!Sample_title = wrong\n']
    rows=GeoCatalog.parse(lines)
    assert len(rows)==1 and rows[0]['title']=='sample a' and len(rows[0]['files'])==1


def test_projection(tmp_path):
    image=np.arange(2*16*24,dtype=np.uint16).reshape(2,16,24)
    source=tmp_path/'z.ome.tif'; out=tmp_path/'projection.npy'
    tifffile.imwrite(source,image,ome=True,metadata={'axes':'ZYX','PhysicalSizeX':.5,'PhysicalSizeY':.5,'PhysicalSizeXUnit':'µm','PhysicalSizeYUnit':'µm'},photometric='minisblack')
    meta=project(source,out); assert meta['pixel_um']==.5 and not meta['registration_reviewed']; np.testing.assert_array_equal(np.load(out),image.max(0))


def test_weights_and_median():
    g=np.array(['a','a','a','b']); w=weights(g); assert np.isclose(w[:3].sum(),w[3]); assert weighted_median(np.array([1.,2.,3.,100.]),w) in (3.,100.)


def test_regions_independent_of_counts():
    reg=ProgramRegistry({'universe':['A','B'],'programs':{'a':{'weights':{'A':1.}}}})
    cfg={'regional':{'min_cells':1},'synthetic':True}
    xy=np.array([[10,10],[20,20],[40,40],[50,50]],float); image=np.arange(64**2,dtype=float).reshape(64,64)
    s=Slide('p','s',np.array(['1','2','3','4']),xy,image,1,np.zeros(2))
    c=np.array([[1,2],[3,4],[5,6],[7,8]])
    builder=RegionBuilder(cfg,reg); a=builder.build(s,c,32); b=builder.build(s,None,32)
    np.testing.assert_array_equal(a.counts,[[4,6],[12,14]])
    np.testing.assert_array_equal(a.grid,b.grid); np.testing.assert_array_equal(views(a,'joint'),views(b,'joint'))
    assert np.isfinite(region_targets(a,reg)).all()


def test_registry_reject_missing(tmp_path):
    panel=tmp_path/'panel.json'; candidate=tmp_path/'candidate.json'; out=tmp_path/'registry.json'
    panel.write_text(json.dumps({'intersection':['A','B']})); candidate.write_text(json.dumps({'programs':{'present':['A'],'missing':['C']}}))
    with pytest.raises(ValueError): freeze(panel,candidate,['missing'],out,reviewed_by='test')
    result=freeze(panel,candidate,['present'],out,reviewed_by='test'); assert result['universe']==['A','B']


def test_patient_tuning():
    groups=np.repeat(['a','b','c','d'],4); x=np.arange(16,dtype=float)[:,None]; y=2*x[:,0]+1
    m=RegionPredictor({'ridge_alphas':[.001,100.]},7).fit(x,y,groups,'local',True)
    assert np.mean(np.abs(m.predict(x)-y))<.1
