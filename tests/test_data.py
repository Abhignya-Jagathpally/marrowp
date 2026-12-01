import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from marrow.common import config
from marrow.biology.programs import ProgramRegistry
from marrow.data.dataset import CohortReader
from marrow.biology.signatures import DrugSignatureDiscovery

ROOT=Path(__file__).resolve().parents[1]


def test_image_count_alignment_and_parity(tmp_path):
    subprocess.run([sys.executable,str(ROOT/'scripts/synthetic.py'),'--out',str(tmp_path),'--patients','1'],check=True)
    cfg=config(ROOT/'configs/synthetic.yaml'); r=ProgramRegistry.load(ROOT/'resources/synthetic_registry.json')
    a=CohortReader(cfg,r).load(tmp_path/'manifest.json',True)[0]
    b=CohortReader(cfg,r).load(tmp_path/'manifest.json',False)[0]
    np.testing.assert_array_equal(a.ids,b.ids); np.testing.assert_array_equal(a.patches,b.patches)
    np.testing.assert_array_equal(a.graph.indices,b.graph.indices)
    assert b.counts is None and b.cell_types is None and a.counts.shape[0]==len(a.ids)


def test_signature_overlap_rejected(tmp_path):
    import pandas as pd
    p=tmp_path/'a.csv'; pd.DataFrame({'patient':list('abcde'),'drug':'bortezomib','resistance':range(5),'A':range(5)}).to_csv(p,index=False)
    with pytest.raises(ValueError,match='overlap'): DrugSignatureDiscovery(7).run(p,p,['A'],'bortezomib',tmp_path)
