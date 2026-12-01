import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marrow.common import config, log, write_json, digest, seed_all
from marrow.biology.programs import ProgramRegistry
from marrow.biology.signatures import DrugSignatureDiscovery
from marrow.data.dataset import CohortReader
from marrow.models.encoder import MorphologyEncoder
from marrow.training.trainer import Trainer
from marrow.training.study import PatientStudy
from marrow.evaluation.metrics import evaluate
from marrow.data.geo import GeoCatalog
from marrow.biology.feasibility import MolecularFeasibility
from marrow.training.regional import RegionalStudy


def arguments():
    p = argparse.ArgumentParser(description='Marrow Niche Final: regional and cellular molecular recoverability')
    p.add_argument('--config', required=True)
    p.add_argument('--mode', choices=['preflight','study','predict','external','signature','catalog','acquire','feasibility','regional','regional-external','regional-predict'], default='regional')
    for arg in ('manifest','external-manifest','registry','out','checkpoint','discovery','replication'):
        p.add_argument('--'+arg)
    p.add_argument('--drug', default='bortezomib')
    p.add_argument('--accession'); p.add_argument('--soft'); p.add_argument('--catalog'); p.add_argument('--samples', nargs='+'); p.add_argument('--images', action='store_true'); p.add_argument('--candidates', default='resources/programs_v2.json')
    return p.parse_args()


def predict(args, cfg, manifest, out, device):
    if not args.checkpoint:
        raise ValueError('Supply --checkpoint')
    ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if bool(cfg['synthetic']) != bool(ck['config']['synthetic']):
        raise ValueError('Synthetic and human checkpoints cannot be mixed')
    cfg = ck['config']
    registry = ProgramRegistry(ck['registry'])
    log(f'[checkpoint] sha256={digest(args.checkpoint)}, locked variant={ck["variant"]}')
    tissues = CohortReader(cfg, registry).load(manifest, measured=args.mode=='external')
    if args.mode=='external' and (set(ck['development_patients']) & {t.patient for t in tissues} or set(ck['development_slides']) & {t.slide for t in tissues}):
        raise ValueError('External cohort overlaps development patient or slide IDs')
    enc = MorphologyEncoder(cfg, device, cfg['seed'])
    enc.restore(ck['encoder'])
    emb = enc.transform(tissues)
    trainer = Trainer(cfg, registry, device, cfg['seed'])
    model = trainer.model(ck['embedding_dim'], ck['variant'])
    model.load_state_dict(ck['model'])
    frames, scored = [], []
    for t in tissues:
        prob = trainer.predict(model, t, emb[t.slide], ck['variant'])
        scores, names = registry.endpoints(prob, t.graph, np.ones(len(prob), bool))
        frame = pd.DataFrame(dict(patient=t.patient, slide=t.slide, cell_id=t.ids, x_um=t.xy[:,0], y_um=t.xy[:,1]))
        for j, name in enumerate(registry.categories):
            frame['proportion/'+name] = prob[:,j]
        for j, name in enumerate(names):
            frame[name] = scores[:,j]
            frame[name+'/half_width'] = ck['widths'].get(name)
        frames.append(frame)
        if args.mode=='external':
            scored.append(evaluate(t, registry, prob, ck['variant'], -1))
    pd.concat(frames, ignore_index=True).to_csv(out/'predictions.csv.gz', index=False, compression='gzip')
    if scored:
        f = pd.concat(scored, ignore_index=True)
        PatientStudy(cfg, registry, device, out).report(f, 'external')
        f['half_width'] = f.endpoint.map(ck['widths'])
        f['covered'] = (f.actual-f.predicted).abs() <= f.half_width
        f.dropna(subset=['actual','predicted','half_width']).groupby(['patient','endpoint']).covered.mean().reset_index().to_csv(out/'external_coverage.csv', index=False)
    log(f'[complete] {args.mode}: {sum(len(t.ids) for t in tissues)} image-eligible nuclei -> {out}')


def main():
    args = arguments()
    cfg = config(args.config)
    out = Path(args.out or cfg['output']); out.mkdir(parents=True, exist_ok=True)
    manifest, registry_path = args.manifest or cfg['manifest'], args.registry or cfg['registry']
    torch.set_num_threads(cfg.get('cpu_threads',2)); seed_all(cfg['seed'])
    device = torch.device(cfg.get('device','cpu'))
    log(f'[start] mode={args.mode}, device={device}, synthetic={cfg["synthetic"]}, torch={torch.__version__}, seed={cfg["seed"]}')
    write_json(out/'run.json', dict(mode=args.mode, config=cfg, arguments=vars(args), manifest_sha256=digest(manifest) if Path(manifest).is_file() else None, registry_sha256=digest(registry_path) if Path(registry_path).is_file() else None, python=platform.python_version(), torch=str(torch.__version__)))
    if args.mode=='catalog':
        GeoCatalog.build(args.accession or 'GSE299193',out,args.soft); return
    if args.mode=='acquire':
        GeoCatalog.acquire(args.catalog,out,args.samples,args.images); return
    if args.mode=='feasibility':
        MolecularFeasibility().run(manifest,args.candidates,out); return
    if args.mode in ('regional-external','regional-predict'):
        if not args.checkpoint: raise ValueError('Supply trusted local --checkpoint')
        RegionalStudy.locked(cfg,manifest,args.checkpoint,out,args.mode=='regional-external'); return
    if args.mode=='preflight':
        paths = [manifest]+([args.external_manifest] if args.external_manifest else [])
        report = CohortReader.panel_report(paths)
        write_json(out/'panel_report.json', report)
        if Path(registry_path).exists():
            registry = ProgramRegistry.load(registry_path)
            missing = sorted(set(registry.universe)-set(report['intersection']))
            write_json(out/'registry_compatibility.json', dict(missing=missing, compatible=not missing))
            log(f'[preflight] frozen universe missing={len(missing)} {missing}')
        log(f'[complete] panel intersection={len(report["intersection"])}; no training')
        return
    if args.mode=='signature':
        if not args.discovery or not args.replication:
            raise ValueError('Supply --discovery and --replication')
        universe = json.loads(Path(registry_path).read_text())['universe']
        DrugSignatureDiscovery(cfg['seed']).run(args.discovery,args.replication,universe,args.drug,out,synthetic=cfg['synthetic'])
        return
    if args.mode in ('external','predict'):
        predict(args,cfg,manifest,out,device)
        return
    registry = ProgramRegistry.load(registry_path)
    if not cfg['synthetic'] and registry.spec.get('synthetic_only',False):
        raise ValueError('Human study requires a curated human registry')
    write_json(out/'frozen_registry.json', registry.spec)
    if args.mode=='regional':
        RegionalStudy(cfg,registry,out).run(manifest); return
    log('[1/3] Input registration, nuclei, graph and frozen counts')
    tissues = CohortReader(cfg,registry).load(manifest)
    log('[2/3] Patient-disjoint training, ablations and checkpoint')
    PatientStudy(cfg,registry,device,out).run(tissues)
    log(f'[3/3] Outputs verified for duplicate prediction keys; results in {out}')


if __name__=='__main__':
    main()
