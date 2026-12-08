"""Export matched triangle renders, geometry GLBs, and PBR atlas channels."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh


ANGLES = (25, 115, 215)
BACKGROUND = (243, 246, 249)
SIZE = 420
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
NEW_LABELS = ("RTX 4090 | SDPA", "RTX 4090 | DraftAttention2, original blocks",
              "RTX 4090 | DraftAttention2, 3D neighbor blocks")
OLD_LABELS = ("A100 weekly report | SDPA", "A100 weekly report | DraftAttention2, HR only")


def rasterizer(work):
    library = Path(work) / "raster.so"
    source = Path(__file__).with_name("triangle_preview.cpp")
    subprocess.run(["clang++", "-std=c++17", "-O3", "-shared", "-fPIC",
                    str(source), "-o", str(library)], check=True)
    function = ctypes.CDLL(str(library)).rasterize
    function.argtypes = (
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
        ctypes.c_int, ctypes.c_int,
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    )
    function.restype = None
    return function


def camera(azimuth):
    az, el = np.deg2rad([azimuth, 13])
    front = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    right = np.cross([0, 1, 0], front)
    right /= np.linalg.norm(right)
    up = np.cross(front, right)
    return np.stack([right, -up, front], axis=1)


def sample_map(image, uv):
    h, w = image.shape[:2]
    u = uv[:, 0] * w - .5
    v = (1 - uv[:, 1]) * h - .5
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    fu = (u - u0)[:, None]
    fv = (v - v0)[:, None]
    return ((image[v0 % h, u0 % w] * (1 - fu) + image[v0 % h, (u0 + 1) % w] * fu) * (1 - fv)
            + (image[(v0 + 1) % h, u0 % w] * (1 - fu) + image[(v0 + 1) % h, (u0 + 1) % w] * fu) * fv)


def render(mesh, ctx, basis, center, extent):
    side = SIZE * 2
    projected = (mesh.vertices - center) @ basis
    projected[:, :2] = projected[:, :2] * (side / extent) + side / 2
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    depth = np.full((side, side), -np.inf, dtype=np.float32)
    face_id = np.full((side, side), -1, dtype=np.int32)
    bary = np.empty((side, side, 2), dtype=np.float32)
    ctx(np.ascontiguousarray(projected, dtype=np.float32), faces, len(faces), side, depth, face_id, bary)
    visible = face_id >= 0
    assert visible.any()
    triangle = faces[face_id[visible]]
    coords = bary[visible]
    weights = np.column_stack([1 - coords.sum(1), coords])
    textured = isinstance(mesh.visual, trimesh.visual.TextureVisuals)
    if textured:
        normal = np.einsum("ni,nij->nj", weights, mesh.vertex_normals[triangle])
    else:
        a, b, c = mesh.vertices[triangle].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    normal *= np.where((normal @ basis[:, 2])[:, None] >= 0, 1, -1)
    light = basis @ np.array([-.38, -.58, .72])
    light /= np.linalg.norm(light)
    shade = np.maximum(0, normal @ light)[:, None]
    half = light + basis[:, 2]
    half /= np.linalg.norm(half)
    highlight = np.maximum(0, normal @ half)[:, None]
    clay_spec = highlight ** 23
    clay = np.array([185, 192, 201]) * (.38 + .62 * shade) + 9 * clay_spec

    def compose(pixel):
        result = np.full((side, side, 3), BACKGROUND, dtype=np.uint8)
        result[visible] = np.clip(pixel, 0, 255).astype(np.uint8)
        return Image.fromarray(result).resize((SIZE, SIZE), Image.Resampling.LANCZOS)

    result = {"shape": compose(clay), "visible": visible, "depth": depth}
    if not textured:
        return result

    uv = np.einsum("ni,nij->nj", weights, mesh.visual.uv[triangle])
    mat = mesh.visual.material
    texture = np.asarray(mat.baseColorTexture.convert("RGB"))
    albedo = sample_map(texture, uv)
    if mat.baseColorFactor is not None:
        albedo *= mat.baseColorFactor[:3] / 255
    mr = sample_map(np.asarray(mat.metallicRoughnessTexture.convert("RGB")), uv)
    roughness = mr[:, 1:2] / 255
    metallic = mr[:, 2:3] / 255
    if mat.roughnessFactor is not None:
        roughness *= mat.roughnessFactor
    if mat.metallicFactor is not None:
        metallic *= mat.metallicFactor
    spec = highlight ** (6 + 42 * (1 - roughness))
    photo = albedo * (.50 + .50 * shade) + spec * (12 + 28 * metallic)
    result.update(textured=compose(photo), albedo=compose(albedo))
    return result


def font(size):
    if Path(FONT).exists():
        return ImageFont.truetype(FONT, size)
    return ImageFont.load_default(size=size)


def gallery(rows, labels, destination, column_titles=None):
    cols = len(rows[0])
    size = rows[0][0].size[0]
    margin, header, stride = 22, 26, size + 34
    image = Image.new("RGB", (cols * size + 2 * margin,
                             len(rows) * stride + (header if column_titles else 0) + 2 * margin), BACKGROUND)
    draw = ImageDraw.Draw(image)
    if column_titles:
        for j, title in enumerate(column_titles):
            draw.text((margin + j * size + 12, margin), title, font=font(17), fill=(33, 47, 65))
    for i, (row, label) in enumerate(zip(rows, labels)):
        top = margin + i * stride + (header if column_titles else 0)
        draw.text((margin, top), label, font=font(18), fill=(17, 31, 46))
        for j, im in enumerate(row):
            image.paste(im, (margin + j * size, top + 24))
    image.save(destination)


def load_mesh(path):
    scene = trimesh.load_scene(path, process=False)
    meshes = scene.dump()
    assert len(meshes) == 1 and meshes[0].visual.uv is not None
    return meshes[0]


def framed(meshes):
    center = meshes[0].bounds.mean(0)
    extent = 0.
    for m in meshes:
        for angle in ANGLES:
            corners = trimesh.bounds.corners(m.bounds)
            extent = max(extent, np.abs((corners - center) @ camera(angle))[:, :2].max() * 2)
    return center, extent * 1.02


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("sdpa", "original_blocks", "neighbor_blocks", "a100_sdpa", "a100_draftattention")
    new_meshes = [load_mesh(path) for path in args.glb]
    legacy_meshes = [load_mesh(path) for path in args.legacy]
    atlas = []
    for name, mesh in zip(names, new_meshes + legacy_meshes):
        path = args.output / name
        path.mkdir(exist_ok=True)
        trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False).export(path / "shape.glb")
        mat = mesh.visual.material
        rgb = mat.baseColorTexture.convert("RGB")
        _, rough, metal = mat.metallicRoughnessTexture.convert("RGB").split()
        atlases = (rgb, rough, metal)
        for image, channel in zip(atlases, ("base_color", "roughness", "metallic")):
            image.save(path / f"{channel}.png")
        atlas.append([im.resize((SIZE, SIZE), Image.Resampling.LANCZOS).convert("RGB") for im in atlases])
    channels = ("Base color", "Roughness", "Metallic")
    gallery(atlas[:3], NEW_LABELS, args.output / "04-pbr-uv-atlases.png", channels)
    gallery(atlas[3:], OLD_LABELS, args.output / "07-a100-pbr-uv-atlases.png", channels)

    with tempfile.TemporaryDirectory() as work:
        ctx = rasterizer(work)
        center, extent = framed(new_meshes + legacy_meshes)
        views = [[render(m, ctx, camera(a), center, extent) for a in ANGLES]
                 for m in new_meshes + legacy_meshes]
        if args.raw:
            raw_views = []
            for name in names[:3]:
                with np.load(args.raw / f"{name}.npz") as data:
                    # Match the Z-up to Y-up transform used in o_voxel's GLB export.
                    vertices = data["vertices"][:, [0, 2, 1]] * [1, 1, -1]
                    mesh = trimesh.Trimesh(vertices=vertices, faces=data["faces"], process=False)
                mesh.export(args.output / name / "raw_shape.glb")
                raw_views.append([render(mesh, ctx, camera(a), center, extent)["shape"] for a in ANGLES])
            gallery(raw_views, NEW_LABELS, args.output / "08-shape-decoder-three-view.png")
    for key, filename in (("textured", "01-textured-three-view.png"),
                          ("shape", "02-shape-three-view.png"),
                          ("albedo", "03-base-color-three-view.png")):
        gallery([[v[key] for v in row] for row in views[:3]], NEW_LABELS, args.output / filename)
    gallery([[v[key] for v in row] for key in ("textured", "shape") for row in views[3:]],
            [*OLD_LABELS, *(f"{label} | geometry" for label in OLD_LABELS)],
            args.output / "05-a100-weekly-rerender.png")
    gallery([[v["albedo"] for v in row] for row in views[3:]], OLD_LABELS,
            args.output / "06-a100-base-color-three-view.png")

    result = {}
    for name, i, j in (("rtx4090_original", 0, 1), ("rtx4090_neighbor", 0, 2), ("a100", 3, 4)):
        items = []
        for angle, a, b in zip(ANGLES, views[i], views[j]):
            intersection = a["visible"] & b["visible"]
            union = a["visible"] | b["visible"]
            items.append({"azimuth": angle, "silhouette_iou": intersection.sum().item() / union.sum().item(),
                          "median_depth_abs_diff": float(np.median(np.abs(a["depth"][intersection] - b["depth"][intersection])))})
        result[name] = items
    (args.output / "view-stats.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", nargs=3, type=Path)
    parser.add_argument("--legacy", nargs=2, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="Decoder-only mesh arrays from decode_shape_galleries.py")
    run(parser.parse_args())
