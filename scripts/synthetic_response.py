"""Artificial patient-level functional response fixture; never a human signature."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='datasets/signature')
    p.add_argument('--registry', default='resources/synthetic_registry.json')
    a = p.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    genes = json.loads(Path(a.registry).read_text())['universe']
    rng = np.random.default_rng(73)
    for name, n in [('discovery',50),('replication',25)]:
        proportions = rng.dirichlet(np.ones(len(genes))*2,n)
        x = np.log1p(1e4*proportions)
        response = 2*x[:,0]-1.5*x[:,1]+rng.normal(0,.4,n)
        frame = pd.DataFrame(x,columns=genes)
        frame['patient'] = [name+str(i) for i in range(n)]
        frame['drug'] = 'bortezomib'
        frame['resistance'] = response
        frame.to_csv(root/f'{name}.csv',index=False)
        print(f'[synthetic response] {name}: {n} artificial patients, {len(genes)} genes, response sd={response.std():.4f}',flush=True)


if __name__=='__main__':
    main()
