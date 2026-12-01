import sys,hashlib
from pathlib import Path
from pilot import sha
p=Path(sys.argv[1]).resolve()
if not p.is_dir():raise ValueError('Not a model directory')
h=hashlib.sha256();files=[f for f in sorted(p.rglob('*')) if f.is_file()]
if not files:raise ValueError('Empty model directory')
for f in files:h.update((str(f.relative_to(p))+'\0'+sha(f)+'\n').encode())
print(h.hexdigest())
