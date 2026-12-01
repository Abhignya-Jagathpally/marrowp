import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import pytest
from scripts.human_phase3 import panel, feature_names, reviewed_manifest, registration, CANDIDATES


def matrix(p,names):
    # Deliberately omit count arrays; proves metadata-only operation.
    with h5py.File(p,'w') as f:
        g=f.create_group('matrix/features');g['name']=np.asarray(names,dtype='S');g['feature_type']=np.asarray(['Gene Expression']*len(names),dtype='S')


def test_panel(tmp_path):
    d=tmp_path/'d.h5';e=tmp_path/'e.h5';matrix(d,['A','B','C']);matrix(e,['A','C','D'])
    for f,i,m in [('dev','d',d),('ext','e',e)]: (tmp_path/f).write_text(json.dumps([{'accession':i,'matrix':str(m)}]))
    (tmp_path/'c').write_text(json.dumps({'programs':{n:['A','B'] if j==0 else ['C'] for j,n in enumerate(CANDIDATES)}}))
    r=panel(tmp_path/'dev',tmp_path/'ext',tmp_path/'c',tmp_path/'out',('d',),('e',));assert not r[0]['shared_complete'];assert all(x['shared_complete'] for x in r[1:]);assert json.loads((tmp_path/'out/panel_report.json').read_text())['intersection']==['A','C']


def test_registration_and_review(tmp_path):
    image=tmp_path/'dapi.npy';np.save(image,np.arange(128*128,dtype=np.uint16).reshape(128,128)); cells=tmp_path/'cells.csv';pd.DataFrame({'x_centroid':[20,60,100],'y_centroid':[20,60,100]}).to_csv(cells,index=False)
    q=registration(cells,image,1,[0,0],tmp_path); assert q['inside_fraction']==1 and not q['registration_reviewed'];assert (tmp_path/'local_overlays.png').exists()
    matrix(tmp_path/'x.h5',['A']); meta=tmp_path/'projection.json';meta.write_text(json.dumps(dict(image=str(image),pixel_um=1,origin_um=[0,0],shape=[128,128])))
    a=tmp_path/'acquired.json';a.write_text(json.dumps([dict(accession='d',matrix=str(tmp_path/'x.h5'),cells=str(cells))])); r=tmp_path/'review.json';review=dict(accession='d',patient='P1',patient_identity_source='fixture',reviewer='fixture',coordinate_source='fixture',review_notes='fixture',registration_reviewed=False,projection=str(meta),registration_report=str(tmp_path/'registration.json'));r.write_text(json.dumps([review]))
    with pytest.raises(ValueError): reviewed_manifest(a,r,tmp_path/'out.json',('d',))
    review['registration_reviewed']=True;r.write_text(json.dumps([review]));reviewed_manifest(a,r,tmp_path/'out.json',('d',));assert json.loads((tmp_path/'out.json').read_text())[0]['patient']=='P1'
