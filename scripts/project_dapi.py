"""Project a registered OME-TIFF level with bounded RAM and record scale metadata."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import tifffile


def project(source, destination, level=0, channel=None, pixel_um=None, origin_um=(0.,0.)):
    source=Path(source); destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        actual=source
        if source.suffix=='.gz':
            actual=Path(tmp)/'input.ome.tif'
            print(f'[projection] decompress {source.stat().st_size} bytes to disk',flush=True)
            with gzip.open(source,'rb') as a, actual.open('wb') as b: shutil.copyfileobj(a,b,1024*1024)
        with tifffile.TiffFile(actual) as f:
            base=f.series[0]; series=base.levels[level]; axes=series.axes
            print(f'[projection] level={level}, axes={axes}, shape={series.shape}, decoded_bytes={np.prod(series.shape)*series.dtype.itemsize}',flush=True)
            if 'Y' not in axes or 'X' not in axes: raise ValueError('Missing physical image axes')
            metadata=f.ome_metadata
            if pixel_um is None:
                if not metadata: raise ValueError('No OME physical scale; supply reviewed --pixel-um for selected level')
                pixels=ET.fromstring(metadata).find('.//{*}Pixels')
                if pixels is None: raise ValueError('OME Pixels missing')
                if pixels.get('PhysicalSizeXUnit','µm') not in ('µm','um') or pixels.get('PhysicalSizeYUnit','µm') not in ('µm','um'): raise ValueError('Review physical units explicitly')
                if pixels.get('PhysicalSizeX') is None or pixels.get('PhysicalSizeY') is None: raise ValueError('Physical sizes missing')
                sx=float(pixels.get('PhysicalSizeX'))*base.shape[base.axes.index('X')]/series.shape[axes.index('X')]
                sy=float(pixels.get('PhysicalSizeY'))*base.shape[base.axes.index('Y')]/series.shape[axes.index('Y')]
                if not np.isclose(sx,sy,rtol=.01): raise ValueError('Anisotropic physical pixels need explicit resampling')
                pixel_um=(sx+sy)/2
            if not np.isfinite(pixel_um) or pixel_um<=0: raise ValueError('Invalid pixel scale')
            # Decode to scratch file instead of full image RAM; each projection stripe is bounded.
            decoded=series.asarray(out=str(Path(tmp)/'decoded.bin'))
            selectors=[]; kept=''
            for ax,n in zip(axes,decoded.shape):
                if ax in 'YXZ': selectors.append(slice(None)); kept+=ax
                elif ax=='C' and channel is not None:
                    if not 0<=channel<n: raise ValueError('Invalid channel')
                    selectors.append(channel)
                elif n==1: selectors.append(0)
                else: raise ValueError(f'Non-singleton axis {ax}; review and select DAPI explicitly')
            view=decoded[tuple(selectors)]; order=[kept.index(a) for a in ('Z','Y','X') if a in kept]; view=view.transpose(order)
            if view.ndim==2: view=view[None]
            out=np.lib.format.open_memmap(destination,mode='w+',dtype=view.dtype,shape=view.shape[-2:])
            stripe=max(1,int(64*1024*1024/(view.shape[0]*view.shape[2]*view.dtype.itemsize)))
            for y in range(0,out.shape[0],stripe): out[y:y+stripe]=view[:,y:y+stripe].max(0)
            out.flush(); shape=list(out.shape); dtype=str(out.dtype); del out,view,decoded
    report=dict(source=str(source),image=str(destination),shape=shape,dtype=dtype,pixel_um=float(pixel_um),origin_um=list(origin_um),level=level,channel=channel,registration_reviewed=False)
    destination.with_suffix('.projection.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'[projection] output={shape} {dtype}, pixel_um={pixel_um:.6g}; registration NOT yet reviewed',flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('destination'); p.add_argument('--level',type=int,default=0); p.add_argument('--channel',type=int); p.add_argument('--pixel-um',type=float); p.add_argument('--origin-um',type=float,nargs=2,default=[0,0]); a=p.parse_args(); project(a.source,a.destination,a.level,a.channel,a.pixel_um,a.origin_um)
