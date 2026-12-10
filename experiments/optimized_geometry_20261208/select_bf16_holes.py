"""Locate matched SDPA triangles behind interior coverage failures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label
from export_mesh_channels import SIZE, camera, rasterizer, render
from render_turntables import load_mesh
from pick_attention_queries import world
from export_mesh_channels import framed

root = Path("outputs")
out = root / "HR_BF16_SUBDIVISION_TRACE_20261210"
base = root / "HR_RESIDUAL_TOGGLE_SM89_20261209/raw/sdpa.npz"
paths = {"sdpa": base, "bf16": Path("/tmp/pixal-bf16-shape.rXJ2v2/neighbor_blocks.npz")}
meshes = {mode: load_mesh(p) for mode, p in paths.items()}
basis = camera(115)
center, extent = framed([meshes["sdpa"]])
size = SIZE * 2
views = {}
ids = {}
depths = {}
barycentric = None
with TemporaryDirectory() as tmp:
    engine = rasterizer(tmp)
    for name, mesh in meshes.items():
        vertices = (mesh.vertices - center) @ basis
        vertices[:, :2] = vertices[:, :2] * (size / extent) + size / 2
        depth = np.full((size, size), -np.inf, np.float32)
        face_id = np.full((size, size), -1, np.int32)
        bary = np.empty((size, size, 2), np.float32)
        engine(np.ascontiguousarray(vertices, np.float32), np.ascontiguousarray(mesh.faces, np.int32),
               len(mesh.faces), size, depth, face_id, bary)
        views[name] = render(mesh, engine, basis, center, extent)["shape"]
        ids[name] = face_id
        depths[name] = depth
        if name == "sdpa":
            barycentric = bary
inner = distance_transform_edt(ids["sdpa"] >= 0) > 5
holes = (ids["bf16"] < 0) & inner
centers = (world(np.array([[48,31,51],[34,18,58]]))-center) @ basis
head,leg = ((centers[:,:2]/extent+.5)*size).tolist()
yy,xx=np.indices(holes.shape)
def ellipse(x,y,rx,ry):
    return ((xx-x)/rx)**2+((yy-y)/ry)**2<=1
regions = {
    "head":ellipse(*head,35,30),
    "front_leg":ellipse(leg[0],leg[1]+12,40,47),
    "shell":ellipse(head[0]-102,head[1]-52,59,65),
}
groups = {name:holes & mask for name,mask in regions.items()}
result = {"view": 115, "size": size, "center": center.tolist(), "extent": extent,
          "basis": basis.tolist(), "targets": {}}
for name, mask in groups.items():
    components, count = label(mask, structure=np.ones((3,3), bool))
    assert count > 0
    sizes = np.bincount(components.ravel())[1:]
    for sub, component in enumerate(np.argsort(sizes)[-2:][::-1]):
        component = int(component) + 1
        dist = distance_transform_edt(components == component)
        y,x = np.unravel_index(np.argmax(dist), dist.shape)
        face_id = int(ids["sdpa"][y,x])
        indices = meshes["sdpa"].faces[face_id]
        vertex_pos = (meshes["sdpa"].vertices[indices]*[-1,1,-1]).tolist()
        result["targets"][f"{name}_{sub+1}"] = {
            "pixel": [int(x),int(y)], "component_pixels": int(sizes[component-1]),
            "sdpa_face": face_id, "sdpa_vertex_indices": indices.tolist(),
            "sdpa_vertex_positions": vertex_pos, "sdpa_bary": barycentric[y,x].tolist(),
            "visible": {mode: bool(ids[mode][y,x]>=0) for mode in ids},
            "depth": {mode: float(depths[mode][y,x]) if ids[mode][y,x]>=0 else None for mode in ids},
        }
(out/"holes.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
panel=Image.new("RGB",(2*SIZE,SIZE+26),(243,246,249))
draw=ImageDraw.Draw(panel)
colors=("magenta","red","coral","blue","cyan","purple")
for col,(mode,view) in enumerate(views.items()):
    panel.paste(view,(col*SIZE,26))
    draw.text((col*SIZE+12,5),mode,fill="black")
    for color,(name,t) in zip(colors,result["targets"].items()):
        x,y=t["pixel"]
        x=x//2+col*SIZE
        y=y//2+26
        draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
panel.save(out/"selected-rays.png")
for name, entry in result["targets"].items():
    print(name, entry["pixel"], entry["component_pixels"], entry["sdpa_vertex_indices"])
