"""Deterministic centroid-conditioned DAPI patch summaries, not segmentation."""
import numpy as np
from scipy.ndimage import sobel


class NuclearPatchEncoder:
    width = 24

    def __init__(self, patch_um=12., max_patches=16, seed=7):
        self.patch_um, self.max_patches, self.seed = float(patch_um), int(max_patches), int(seed)
        if self.patch_um <= 0 or self.max_patches < 1:
            raise ValueError('Positive patch size and sample cap required')

    def encode(self, tile, centers, pixel_um, grid):
        """Only complete patches within focal tile; coordinates in tile pixels (x,y)."""
        r=max(2, int(round(self.patch_um/(2*pixel_um))))
        xy=np.rint(centers).astype(int)
        h,w=tile.shape
        keep=(xy[:,0]>=r)&(xy[:,0]+r<w)&(xy[:,1]>=r)&(xy[:,1]+r<h)
        xy=xy[keep]; eligible=len(xy)
        if not eligible: return np.zeros(self.width,np.float32), 0, 0
        # Deterministic order, independent of barcode and RNA.
        xy=xy[np.lexsort((xy[:,1],xy[:,0]))]
        rng=np.random.default_rng(np.random.SeedSequence([self.seed, int(grid[0])%2**32,int(grid[1])%2**32]))
        if len(xy)>self.max_patches: xy=xy[np.sort(rng.choice(len(xy),self.max_patches,replace=False))]
        yy,xx=np.mgrid[-r:r+1,-r:r+1]; rr=np.hypot(xx,yy)/r
        core=rr<=.4; ring=(rr>=.65)&(rr<=1.)
        f=[]
        for x,y in xy:
            p=tile[y-r:y+r+1,x-r:x+r+1]; grad=np.hypot(sobel(p,axis=0),sobel(p,axis=1))
            q=np.quantile(p,[.1,.5,.9]); inner=p[core].mean(); outer=p[ring].mean()
            f.append([p.mean(),p.std(),*q,inner,outer,inner-outer,grad.mean(),grad.std(),(p>.5).mean(),p.max()])
        f=np.asarray(f,dtype=np.float32); z=np.r_[f.mean(0),f.std(0)]
        if not np.isfinite(z).all(): raise ValueError('Nonfinite nuclear patch features')
        return z,eligible,len(xy)
