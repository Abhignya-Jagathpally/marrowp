"""Image-only DAPI segmentation pilot. No RNA/assay cell files are opened."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def log(s): print(s,flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def local_path(root,p): return (Path(root)/p).resolve()

class PilotWindows:
    def __init__(self,cfg): self.cfg=cfg
    def select(self,image,pixel):
        n=round(self.cfg['window_um']/pixel)
        if n<16: raise ValueError('Insufficient pixels per window')
        step=max(1,int(np.sqrt(image.size/200000)))
        sample=np.asarray(image[::step,::step],float)
        if not np.isfinite(sample).all(): raise ValueError('Nonfinite sampled image')
        lo,hi=np.quantile(sample,[.01,.995]);
        if hi<=lo: raise ValueError('Degenerate intensity')
        windows=[]
        for y in range(0,image.shape[0]-n+1,n):
            for x in range(0,image.shape[1]-n+1,n):
                tile=np.asarray(image[y:y+n:8,x:x+n:8],float)
                if not np.isfinite(tile).all(): raise ValueError('Nonfinite image tile')
                frac=float(np.mean(tile>lo+.15*(hi-lo)))
                windows.append((x,y,n,frac))
        rng=np.random.default_rng(self.cfg['seed']); selected=[]
        # Stratify by image signal only; tie-break randomly using fixed seed.
        order=np.lexsort((rng.random(len(windows)),[t[3] for t in windows]))
        strata=np.array_split(order,4)
        if any(len(ids)<self.cfg['per_stratum'] for ids in strata): raise ValueError('Not enough full windows for four strata')
        for k,ids in enumerate(strata):
            for i in sorted(rng.choice(ids,self.cfg['per_stratum'],replace=False)):
                selected.append((*windows[i],k))
        log(f'[windows] image={image.shape}, full_windows={len(windows)}, selected={len(selected)}, intensity=[{lo:.4g},{hi:.4g}]')
        return selected,float(lo),float(hi)

class WatershedNuclei:
    """Fixed physical-unit parameters; baseline, not a validated nuclei segmenter."""
    def __init__(self,cfg): self.cfg=cfg
    def predict(self,z,pixel):
        c=self.cfg; smooth=ndi.gaussian_filter(z,c['sigma_um']/pixel)
        raw=smooth>=c['foreground_threshold']; components,_=ndi.label(raw); sizes=np.bincount(components.ravel()); keep=sizes>=max(1,round(c['min_area_um2']/pixel**2)); keep[0]=False; mask=keep[components]
        dist=ndi.distance_transform_edt(mask)
        peaks=peak_local_max(dist,min_distance=max(1,round(c['min_peak_um']/pixel)),labels=mask.astype(np.uint8),exclude_border=False)
        markers=np.zeros(mask.shape,np.int32)
        if not len(peaks): return markers
        markers[tuple(peaks.T)]=np.arange(1,len(peaks)+1)
        return watershed(-dist,markers,mask=mask)

class StarDistNuclei:
    """Optional separately installed local model, exact model-tree hash required."""
    def __init__(self,cfg):
        from stardist.models import StarDist2D
        model=Path(cfg['model_dir']).resolve()
        if not model.is_dir(): raise ValueError('Local StarDist model directory required')
        h=hashlib.sha256()
        for p in sorted(model.rglob('*')):
            if p.is_file(): h.update((str(p.relative_to(model))+'\0'+sha(p)+'\n').encode())
        if h.hexdigest()!=cfg['model_sha256']: raise ValueError('StarDist model directory hash mismatch')
        self.model=StarDist2D(None,name=model.name,basedir=str(model.parent)); self.cfg=cfg
    def predict(self,z,pixel):
        # Fixed explicit thresholds; no adjustment using molecular outcomes.
        return self.model.predict_instances(z,prob_thresh=self.cfg['prob_thresh'],nms_thresh=self.cfg['nms_thresh'],verbose=False)[0]

class ImagePilot:
    def __init__(self,cfg,backend):
        self.cfg=cfg; self.backend=backend; self.segmenter=WatershedNuclei(cfg['watershed']) if backend=='watershed' else StarDistNuclei(cfg['stardist'])
    def run(self,manifest,out):
        manifest=Path(manifest); out=Path(out)
        if out.exists(): raise FileExistsError(out)
        rows=json.loads(manifest.read_text()); lookup={r['slide']:r for r in rows}
        if len(lookup)!=len(rows) or not set(self.cfg['pilot_slides'])<=set(lookup): raise ValueError('Missing/duplicate pilot slides')
        out.mkdir(parents=True); (out/'raw').mkdir(); (out/'overlays').mkdir()
        windows=[]; points=[]; provenance=[]
        for slide in self.cfg['pilot_slides']:
            row=lookup[slide]; p=local_path(manifest.parent,row['image']); image=np.load(p,mmap_mode='r',allow_pickle=False); pixel=float(row['pixel_um']); origin=np.asarray(row['origin_um'],float)
            if image.ndim!=2 or not np.isfinite(pixel) or pixel<=0 or origin.shape!=(2,) or not np.isfinite(origin).all(): raise ValueError('Invalid image calibration')
            selected,lo,hi=PilotWindows(self.cfg).select(image,pixel); halo=round(self.cfg['halo_um']/pixel)
            provenance.append(dict(slide=slide,image_sha256=sha(p),shape=list(image.shape),pixel_um=pixel,origin_um=origin.tolist(),normalization=[lo,hi]))
            for i,(x,y,n,frac,stratum) in enumerate(selected):
                wid=f'{slide}_{i:02d}'; x0=max(0,x-halo);y0=max(0,y-halo);x1=min(image.shape[1],x+n+halo);y1=min(image.shape[0],y+n+halo)
                z=np.clip((np.asarray(image[y0:y1,x0:x1],np.float32)-lo)/(hi-lo),0,1)
                if not np.isfinite(z).all(): raise ValueError('Nonfinite window')
                labels=self.segmenter.predict(z,pixel); found=[]
                for obj in regionprops(labels):
                    yy,xx=obj.centroid; xx+=x0-x; yy+=y0-y
                    # Core ownership avoids counting halo detections; boundary-truncated objects flagged.
                    if 0<=xx<n and 0<=yy<n:
                        a,b,c,d=obj.bbox; edge=(a==0 or b==0 or c==z.shape[0] or d==z.shape[1]); found.append((xx,yy,obj.area*pixel**2,edge))
                core=z[y-y0:y-y0+n,x-x0:x-x0+n]
                plt.imsave(out/'raw'/f'{wid}.png',core,cmap='gray',vmin=0,vmax=1)
                fig,ax=plt.subplots(figsize=(5,5)); ax.imshow(core,cmap='gray',vmin=0,vmax=1); ax.scatter([p[0] for p in found],[p[1] for p in found],s=7,facecolors='none',edgecolors='lime',linewidths=.5);ax.set_xlim(-.5,n-.5);ax.set_ylim(n-.5,-.5);ax.set_title(wid);fig.savefig(out/'overlays'/f'{wid}.png',dpi=120,bbox_inches='tight');plt.close(fig)
                windows.append(dict(window_id=wid,slide=slide,x_px=x,y_px=y,width_px=n,pixel_um=pixel,signal_fraction=frac,stratum=stratum,n_predicted=len(found),n_edge=sum(p[3] for p in found)))
                for j,(xx,yy,area,edge) in enumerate(found): points.append(dict(window_id=wid,point_id=j,x_px=xx,y_px=yy,x_um=(x+xx)*pixel+origin[0],y_um=(y+yy)*pixel+origin[1],area_um2=area,edge_truncated=edge))
                log(f'[segment] {wid} stratum={stratum} pixels={n}x{n} predicted={len(found)}')
        pd.DataFrame(windows).to_csv(out/'windows.csv',index=False);pd.DataFrame(points,columns=['window_id','point_id','x_px','y_px','x_um','y_um','area_um2','edge_truncated']).to_csv(out/'predicted_points.csv',index=False)
        pd.DataFrame([dict(window_id=w['window_id'],reviewer='',reviewed=False,disposition='',reason='',n_manual='') for w in windows]).to_csv(out/'review_template.csv',index=False)
        pd.DataFrame(columns=['window_id','point_id','x_px','y_px']).to_csv(out/'manual_points_template.csv',index=False)
        dump(out/'audit.json',dict(backend=self.backend,config=self.cfg,manifest_sha256=sha(manifest),images=provenance,windows=len(windows),predicted=len(points),windows_sha256=sha(out/'windows.csv'),points_sha256=sha(out/'predicted_points.csv'),interpretation='image-only development segmentation pilot; not validated, no RNA read'))
        log(f'[complete] windows={len(windows)}, detections={len(points)}; manual review required')

def match_points(pred,ref,radius):
    if not len(pred) or not len(ref): return 0
    pairs=cKDTree(pred).query_ball_tree(cKDTree(ref),radius); rr=[];cc=[]
    for i,js in enumerate(pairs): rr.extend([i]*len(js));cc.extend(js)
    graph=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(pred),len(ref)))
    return int(np.sum(maximum_bipartite_matching(graph,perm_type='column')>=0))

class ReviewAudit:
    def run(self,pilot,review,manual,out):
        pilot=Path(pilot);out=Path(out)
        if out.exists(): raise FileExistsError(out)
        info=json.loads((pilot/'audit.json').read_text()); w=pd.read_csv(pilot/'windows.csv');p=pd.read_csv(pilot/'predicted_points.csv');r=pd.read_csv(review,keep_default_na=False);m=pd.read_csv(manual,keep_default_na=False)
        if sha(pilot/'windows.csv')!=info['windows_sha256'] or sha(pilot/'predicted_points.csv')!=info['points_sha256']: raise ValueError('Frozen pilot output hash mismatch')
        if r.window_id.duplicated().any() or set(r.window_id)!=set(w.window_id) or m.duplicated(['window_id','point_id']).any() or not set(m.window_id)<=set(w.window_id): raise ValueError('Invalid review or point linkage')
        if not r.reviewed.astype(str).str.lower().eq('true').all() or not r.reviewer.astype(str).str.strip().ne('').all() or not r.disposition.isin(['include','unreviewable']).all(): raise ValueError('All windows need explicit review and disposition')
        if (r.disposition.eq('unreviewable') & r.reason.astype(str).str.strip().eq('')).any(): raise ValueError('Unreviewable window needs reason')
        records=[];rad=float(info['config']['match_um'])
        for row in w.itertuples():
            disp=r.set_index('window_id').loc[row.window_id,'disposition'];ref=m[m.window_id==row.window_id][['x_px','y_px']].to_numpy(float);pred=p[p.window_id==row.window_id][['x_px','y_px']].to_numpy(float)
            if not np.isfinite(ref).all() or np.any(ref<0) or np.any(ref>=row.width_px): raise ValueError('Manual coordinate outside raw core window')
            if disp=='unreviewable':
                if len(ref): raise ValueError('Unreviewable window has reference points')
                continue
            declared=float(r.set_index('window_id').loc[row.window_id,'n_manual'])
            if not np.isfinite(declared) or declared!=len(ref): raise ValueError('Declared manual count mismatch')
            tp=match_points(pred,ref,rad/row.pixel_um); records.append(dict(window_id=row.window_id,slide=row.slide,stratum=row.stratum,predicted=len(pred),reference=len(ref),tp=tp,fp=len(pred)-tp,fn=len(ref)-tp))
        if not records or not sum(v['reference'] for v in records): raise ValueError('No manually annotated reference nuclei across included windows')
        d=pd.DataFrame(records);s=d.groupby('slide')[['predicted','reference','tp','fp','fn']].sum();s['precision']=s.tp/s.predicted.replace(0,np.nan);s['recall']=s.tp/s.reference.replace(0,np.nan);s['f1']=2*s.tp/(s.predicted+s.reference).replace(0,np.nan)
        out.mkdir(parents=True);d.to_csv(out/'window_metrics.csv',index=False);s.to_csv(out/'slide_metrics.csv');dump(out/'audit.json',dict(pilot_audit_sha256=sha(pilot/'audit.json'),manual_sha256=sha(manual),review_sha256=sha(review),included=len(d),unreviewable=len(w)-len(d),radius_um=rad,interpretation='development pilot, manually reviewed centroid agreement only; no automated approval'))
        log(s.to_string());log(f'[review] included={len(d)}/{len(w)}; no automatic certification')
