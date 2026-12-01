"""Matrix-first acquisition from GEO family SOFT; no inferred sample file names."""
import gzip
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse, unquote
from urllib.request import urlopen

from marrow.common import digest, log, write_json


class GeoCatalog:
    @staticmethod
    def download(url, destination):
        parsed = urlparse(url)
        if parsed.hostname != 'ftp.ncbi.nlm.nih.gov' or parsed.scheme not in ('ftp', 'https'):
            raise ValueError(f'Unexpected GEO file URL: {url}')
        url = parsed._replace(scheme='https').geturl()
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            log(f'[geo] cached {path.name}: bytes={path.stat().st_size}, sha256={digest(path)}'); return path
        temp = path.with_suffix(path.suffix + '.part')
        log(f'[geo] download {url} -> {path}')
        with urlopen(url, timeout=90) as response, temp.open('wb') as file:
            size = response.headers.get('Content-Length')
            shutil.copyfileobj(response, file, length=1024*1024)
        if size is not None and temp.stat().st_size != int(size):
            raise IOError(f'Incomplete download {temp}')
        temp.replace(path)
        log(f'[geo] complete bytes={path.stat().st_size}, sha256={digest(path)}')
        return path

    @staticmethod
    def parse(lines):
        rows, sample = [], None
        for line in lines:
            key, sep, value = line.strip().partition(' = ')
            if not sep: continue
            if key == '^SAMPLE':
                sample = dict(accession=value, title='', files=[], characteristics=[]); rows.append(sample)
            elif key.startswith('^'):
                sample = None
            elif sample is not None:
                if key == '!Sample_title': sample['title'] = value
                elif key.startswith('!Sample_supplementary_file') and value.startswith(('ftp://','https://')): sample['files'].append(value)
                elif key.startswith('!Sample_characteristics_ch'): sample['characteristics'].append(value)
        if not rows or len({r['accession'] for r in rows}) != len(rows):
            raise ValueError('Expected unique samples in GEO family SOFT')
        return rows

    @classmethod
    def build(cls, accession, out, soft=None):
        if not re.fullmatch(r'GSE\d+', accession): raise ValueError('Expected GSE accession')
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        prefix = accession[:-3]+'nnn'
        if soft is None:
            soft = cls.download(f'https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{accession}/soft/{accession}_family.soft.gz', out/f'{accession}_family.soft.gz')
        opener = gzip.open if str(soft).endswith('.gz') else open
        with opener(soft, 'rt', errors='replace') as file: rows = cls.parse(file)
        write_json(out/'catalog.json', dict(series=accession, soft_sha256=digest(soft), samples=rows))
        log(f'[catalog] {accession}: samples={len(rows)}, files={sum(len(r["files"]) for r in rows)}; patient mapping NOT inferred')
        return rows

    @classmethod
    def acquire(cls, catalog, out, sample_ids, images=False):
        spec = json.loads(Path(catalog).read_text()); out = Path(out)
        if not sample_ids: raise ValueError('Supply explicit --samples GSM... after reviewing catalog')
        selected = [r for r in spec['samples'] if r['accession'] in sample_ids]
        if {r['accession'] for r in selected} != set(sample_ids): raise ValueError('Unknown sample accession')
        records = []
        for row in selected:
            sample = row['accession']; files = {}
            for url in row['files']:
                name = Path(unquote(urlparse(url).path)).name
                if name.endswith('cell_feature_matrix.h5'): kind='matrix'
                elif name.endswith(('cells.csv.gz','cells.csv','cells.parquet')): kind='cells'
                elif images and name.endswith(('morphology.ome.tif.gz','morphology.ome.tif')): kind='image_raw'
                else: continue
                if kind in files: raise ValueError(f'{sample}: ambiguous {kind}, select manually')
                path=cls.download(url, out/sample/name)
                files[kind]=str(path.resolve())
            if 'matrix' not in files: raise ValueError(f'{sample}: no individual H5 in SOFT; inspect catalog for archive layout')
            records.append(dict(accession=sample,title=row['title'],patient=None,slide=sample,**files))
        write_json(out/'acquired.json', records)
        log(f'[acquire] samples={len(records)}, images_requested={images}; review patient mapping and registration before creating manifest')
        return records
