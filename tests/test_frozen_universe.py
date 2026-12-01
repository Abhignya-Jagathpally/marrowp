import json
import numpy as np
import pandas as pd
import pytest
import h5py
from scipy.sparse import csc_matrix
from scripts.cohort_molecular import MolecularScaleScreen

def test_frozen_universe_changes_denominator_and_preserves_zeros(tmp_path):
    mat=csc_matrix(np.array([[0,0,0,0],[2,3,4,5],[100,100,100,100]]))
    ids=['c1','c2','c3','c4']
    with h5py.File(tmp_path/'a.h5','w') as f:
        m=f.create_group('matrix'); m['data']=mat.data; m['indices']=mat.indices; m['indptr']=mat.indptr; m['shape']=mat.shape
        m['barcodes']=np.array(ids,dtype='S'); m['features/name']=np.array(['A','B','C'],dtype='S'); m['features/feature_type']=np.array(['Gene Expression']*3,dtype='S')
    pd.DataFrame(dict(cell_id=ids,x_centroid=np.arange(4)*200,y_centroid=np.zeros(4))).to_csv(tmp_path/'cells.csv',index=False)
    (tmp_path/'manifest.json').write_text(json.dumps([dict(slide='fixture',matrix='a.h5',cells='cells.csv')]))
    (tmp_path/'programs.json').write_text(json.dumps(dict(programs={'zero':['A'],'positive':['B'],'excluded':['C']})))
    u=tmp_path/'u.json'; u.write_text(json.dumps(['A','B'])); out=tmp_path/'out'
    s=MolecularScaleScreen(repeats=3,min_cells=1); s.run(tmp_path/'manifest.json',tmp_path/'programs.json',out,True,u)
    r=json.loads((out/'panel_report.json').read_text()); assert r['intersection']==['A','B']; assert r['measured_intersection']==['A','B','C']; assert set(r['compatible_programs'])=={'zero','positive'}
    df=pd.read_csv(out/'region_reliability.csv'); assert df.median_depth.eq(3.5).all(); assert df[df.program=='zero'].target_transcripts.eq(0).all(); assert df[df.program=='positive'].target_transcripts.eq(14).all()
    u.write_text(json.dumps(['A','D']))
    with pytest.raises(ValueError,match='Frozen denominator absent'): s.run(tmp_path/'manifest.json',tmp_path/'programs.json',out,True,u)

def test_supplied_panel_universes():
    from pathlib import Path
    p=Path(__file__).resolve().parents[1]/'resources'
    for label,n in [('shared336',336),('development5001',5001)]:
        u=json.loads((p/f'{label}_universe.json').read_text()); c=json.loads((p/f'{label}_candidates.json').read_text())['programs']; assert len(u)==len(set(u))==n; assert all(set(v)<=set(u) for v in c.values())
