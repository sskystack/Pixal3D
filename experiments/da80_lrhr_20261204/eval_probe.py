import sys
from tools.evaluate_mesh import load_mesh,evaluate
import torch
import trimesh
mesh=load_mesh(sys.argv[1])
m=evaluate(mesh,mesh,2000,16,.01,42)
assert m['voxel_iou']==1 and m['surface_f1']==1
print('CPU_EVAL_OK',trimesh.__version__)
