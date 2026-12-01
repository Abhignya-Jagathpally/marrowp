"""Quantitative coordinate QC plus a visual overview; never auto-approve registration."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def review(cells,image,pixel_um,origin_um,out):
    cells=Path(cells); df=pd.read_parquet(cells) if cells.suffix=='.parquet' else pd.read_csv(cells)
    im=np.load(image,mmap_mode='r',allow_pickle=False); xy=(df[['x_centroid','y_centroid']].to_numpy()-np.asarray(origin_um))/pixel_um
    good=np.isfinite(xy).all(1)&(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<im.shape[1])&(xy[:,1]<im.shape[0]); stride=max(1,int(np.ceil(max(im.shape)/1500)))
    fig,ax=plt.subplots(figsize=(10,8)); preview=im[::stride,::stride]; a,b=np.quantile(preview,[.01,.995]); ax.imshow(preview,cmap='gray',vmin=a,vmax=b)
    ax.scatter(xy[good,0]/stride,xy[good,1]/stride,s=.5,c='orange',alpha=.3); ax.set_title('Coordinate overlay — inspect alignment and orientation'); fig.tight_layout(); fig.savefig(str(out)+'.png',dpi=150); plt.close(fig)
    result=dict(cells=len(xy),inside=int(good.sum()),inside_fraction=float(good.mean()),image_shape=list(im.shape),pixel_um=pixel_um,origin_um=list(origin_um),registration_reviewed=False)
    Path(str(out)+'.json').write_text(json.dumps(result,indent=2)+'\n'); print(f'[registration] {result}; inspect overlay at higher magnification as needed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cells',required=True); p.add_argument('--image',required=True); p.add_argument('--pixel-um',type=float,required=True); p.add_argument('--origin-um',type=float,nargs=2,default=[0,0]); p.add_argument('--out',required=True); a=p.parse_args(); review(a.cells,a.image,a.pixel_um,a.origin_um,a.out)
