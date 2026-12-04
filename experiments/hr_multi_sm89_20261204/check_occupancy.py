from pathlib import Path
import json
import sys
import numpy as np
import trimesh

root=Path(__file__).resolve().parent
for name in sys.argv[1:]:
    folder=root/name
    metrics=json.loads((folder/'metrics.json').read_text())
    surface_cells=[]
    counts={}
    for mode in ['sdpa','hr']:
        mesh=trimesh.load_scene(folder/f'{mode}.glb',process=False).to_geometry()
        vox=mesh.voxelized(metrics['voxel_pitch'])
        coords=np.rint(vox.points/metrics['voxel_pitch']).astype(np.int64)
        surface_cells.append(np.ascontiguousarray(coords).view(np.dtype((np.void,24))).ravel())
        counts[mode]={'surface':len(coords),'filled':int(vox.fill(method='holes').filled_count)}
    a,b=surface_cells
    inter=len(np.intersect1d(a,b,assume_unique=True))
    counts['unfilled_surface_iou']=inter/(len(a)+len(b)-inter)
    (folder/'occupancy-check.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(name,counts)
