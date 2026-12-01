"""Generate image-only centroids from a registered DAPI instance-label raster."""
import argparse
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mask', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--pixel-um', type=float, required=True)
    p.add_argument('--origin-um', type=float, nargs=2, default=[0,0])
    a = p.parse_args()
    mask = np.load(a.mask, mmap_mode='r', allow_pickle=False)
    if mask.ndim != 2 or mask.dtype.kind not in 'iu' or mask.min()<0 or a.pixel_um<=0:
        raise ValueError('Expected 2D nonnegative integer mask and positive pixel scale')
    ids = np.unique(mask); ids = ids[ids>0]
    if not len(ids):
        raise ValueError('No foreground instances')
    # center_of_mass may lie outside concave masks; choose nearest foreground pixel in that case.
    from scipy.ndimage import find_objects
    if ids[-1] > 10*len(ids):
        raise ValueError('Relabel excessively sparse instance IDs first')
    boxes = find_objects(mask)
    rows = []
    for label in ids:
        box = boxes[label-1]
        yy,xx = np.nonzero(mask[box]==label)
        y,x = yy.mean(),xx.mean()
        if mask[box[0].start+round(y),box[1].start+round(x)] != label:
            j = np.argmin((yy-y)**2+(xx-x)**2); y,x=yy[j],xx[j]
        rows.append((f'nucleus_{label}',(x+box[1].start)*a.pixel_um+a.origin_um[0],(y+box[0].start)*a.pixel_um+a.origin_um[1]))
    pd.DataFrame(rows,columns=['cell_id','x_centroid','y_centroid']).to_csv(a.output,index=False)
    print(f'[centroids] mask={mask.shape}, positive labels={len(ids)} -> {len(rows)} image-only coordinates in micrometers',flush=True)


if __name__=='__main__':
    main()
