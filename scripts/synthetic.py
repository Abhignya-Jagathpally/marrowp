import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree


def generate(root, patients=9, seed=42, prefix='SYNTH'):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    genes=['WNT5A','ROR2','DKK1','SFRP1','SFRP2','FRZB','NKG7','GNLY','PRF1','GZMB','MIF','HSPA5','HSP90B1','DNAJB9','DDIT3','PSMB5','PSMB6','PSMB7','ACTB']
    manifest=[]
    for p in range(patients):
        name=f'{prefix}_{p:02d}'
        xy=np.array([(x,y) for y in range(20,181,16) for x in range(20,181,16)])+rng.integers(-2,3,(121,2))
        signal=(np.sin(xy[:,0]/25+p)+np.cos(xy[:,1]/30))/2
        image=rng.normal(20,2,(205,205))
        mask=np.zeros(image.shape, dtype=np.int32)
        size_signal = rng.choice([-1., 1.], len(xy))
        yy,xx=np.ogrid[-6:7,-6:7]
        for label, ((x,y),s,size) in enumerate(zip(xy,signal,size_signal),1):
            disk = xx**2+yy**2 <= (4.5+1.5*size)**2
            image[y-6:y+7,x-6:x+7]+=disk*(40+25*s)
            mask[y-6:y+7,x-6:x+7][disk]=label
        neighbors = cKDTree(xy).query_ball_point(xy, 30)
        niche = np.array([np.mean(size_signal[[j for j in nb if j != i]]) if len(nb)>1 else 0 for i,nb in enumerate(neighbors)])
        cell_type = np.where(rng.random(len(xy)) < 0.5 + 0.25*signal, "plasma", "other")
        # Distinct mechanisms: local latent signal, identity-only and independent noise.
        rates=np.column_stack([np.exp(1+signal),np.exp(1+signal),np.ones((len(xy),8))*2,
                               np.where(cell_type=="plasma", 8, 1),
                               np.repeat(np.exp(1+2*niche[:,None]),4,axis=1),
                               np.ones((len(xy),3))*2,np.ones(len(xy))*80])
        counts=rng.poisson(rates); ids=np.array([f'c{i:04d}' for i in range(len(xy))])
        np.save(root/f'{name}.npy',image.astype('float32'))
        np.save(root/f'{name}_mask.npy',mask)
        pd.DataFrame({'cell_id':ids,'x_centroid':xy[:,0],'y_centroid':xy[:,1], 'cell_type':cell_type}).to_csv(root/f'{name}.csv',index=False)
        matrix=sparse.csc_matrix(counts[::-1].T)
        with h5py.File(root/f'{name}.h5','w') as f:
            m=f.create_group('matrix'); m['data']=matrix.data; m['indices']=matrix.indices; m['indptr']=matrix.indptr; m['shape']=matrix.shape
            m['barcodes']=ids[::-1].astype('S'); m['features/name']=np.array(genes,dtype='S')
            m['features/feature_type']=np.array(['Gene Expression']*len(genes),dtype='S')
        manifest.append(dict(patient=name,slide=name,cells=f'{name}.csv',image=f'{name}.npy',matrix=f'{name}.h5',mask=f'{name}_mask.npy',pixel_um=1,origin_um=[0,0]))
        print(f'[synthetic] {name}: {len(ids)} cells, {len(genes)} genes',flush=True)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='data/synthetic'); p.add_argument('--patients',type=int,default=9); p.add_argument('--seed',type=int,default=42); p.add_argument('--prefix',default='SYNTH')
    a=p.parse_args(); generate(a.out,a.patients,a.seed,a.prefix)
