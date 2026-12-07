import numpy as np, json
from indoorgs import plyio
from indoorgs.stages.snap import load_planes
from indoorgs.stages.fill import refit_from_splats
from types import SimpleNamespace
from pathlib import Path
R = Path('C:/3DGS/joint_c12_refit/sections/corridor12')
paths = SimpleNamespace(planes_json=R/'walls/planes.json')
planes, fit, d = load_planes(paths)
dd = plyio.read(R/'train/lichtfeld_default/splat.ply').data
P = np.stack([dd['x'], dd['y'], dd['z']], 1).astype(np.float64)
ms = np.exp(np.max(np.stack([dd['scale_0'], dd['scale_1'], dd['scale_2']], 1), 1))
ids = ['corr1_1:w3']
for band in (1.0, 1.5):
    _, new, recs = refit_from_splats(planes, ids, P, np.asarray(dd['opacity'], float), ms, band=band)
    print('band', band)
    for r in recs: print('  ', {k: r.get(k) for k in ('id','splats','offset_m','peak_frac','cover','applied')})
