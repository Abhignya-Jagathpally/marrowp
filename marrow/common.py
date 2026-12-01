import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def log(message):
    print(message, flush=True)


def describe(name, x):
    x = np.asarray(x)
    finite = np.isfinite(x)
    values = x[finite]
    log(f'{name}: shape={x.shape}, dtype={x.dtype}, finite={finite.sum()}/{x.size}, '
        f'min={values.min():.5g}, mean={values.mean():.5g}, max={values.max():.5g}' if values.size
        else f'{name}: shape={x.shape}, no finite values')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg
