import json
import numpy as np
import pandas as pd
import pytest
import h5py
from scipy.sparse import csc_matrix
from scripts.cohort_molecular import MolecularScaleScreen


def test_screen_preserves_zero_and_rejects_missing(tmp_path):
    # Tiny deterministic software fixture, not a simulated scientific benchmark.
    mat=csc_matrix(np.array([[0,0,0,0,0,0,0,0,0],[2,3,4,5,6,7,8,9,10],[20]*9]))
    ids=[f'c{i}' for i in range(9)]
    with h5py.File(tmp_path/'a.h5','w') as f:
        m=f.create_group('matrix'); m['data']=mat.data; m['indices']=mat.indices; m['indptr']=mat.indptr; m['shape']=mat.shape
        m['barcodes']=np.array(ids,dtype='S'); m['features/name']=np.array(['A','B','C'],dtype='S'); m['features/feature_type']=np.array(['Gene Expression']*3,dtype='S')
    pd.DataFrame(dict(cell_id=ids,x_centroid=np.arange(9)*40,y_centroid=np.zeros(9))).iloc[::-1].to_csv(tmp_path/'cells.csv',index=False)
    (tmp_path/'manifest.json').write_text(json.dumps([dict(slide='fixture',matrix='a.h5',cells='cells.csv')]))
    (tmp_path/'programs.json').write_text(json.dumps(dict(programs={'zero':['A'],'positive':['B'],'missing':['D'],'partial':['B','D']})))
    out=tmp_path/'out'; screen=MolecularScaleScreen(repeats=3,min_cells=1)
    with pytest.raises(ValueError,match='ten NDMM'): screen.run(tmp_path/'manifest.json',tmp_path/'programs.json',out)
    screen.run(tmp_path/'manifest.json',tmp_path/'programs.json',out,True)
    report=json.loads((out/'panel_report.json').read_text()); assert set(report['compatible_programs'])=={'zero','positive'}
    df=pd.read_csv(out/'region_reliability.csv'); assert len(df)==12; assert df[df.program=='zero'].target_transcripts.eq(0).all(); assert df[df.program=='zero'].median_split_spearman.isna().all()
    assert df[df.program=='positive'].target_transcripts.eq(54).all()
    g=pd.read_csv(out/'gene_detection.csv').set_index('gene'); assert g.loc['A','present'] and g.loc['A','detected_cells']==0; assert not g.loc['D','present']


def test_alignment_fails_closed():
    cells=pd.DataFrame(dict(cell_id=['a','b'],x_centroid=[0,1],y_centroid=[0,1]))
    with pytest.raises(ValueError,match='identical barcode'): MolecularScaleScreen.align(None,['a','c'],cells)


def test_thinning_defined_only_for_nonconstant():
    s=MolecularScaleScreen(repeats=4,min_cells=1); g=np.arange(3); t=np.array([100,100,100]); a=np.array([0,0,0]); r=s.summarize(a,t,g,np.random.default_rng(2)); assert r['valid_split_repeats']==0 and r['median_split_spearman'] is None
