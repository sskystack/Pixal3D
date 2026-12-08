"""Render reproducible, aligned three-view previews of the exported GLB surfaces."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh


MODES = (("sdpa", "SDPA"), ("hr50", "DraftAttention2 | Original blocks"),
         ("neighbor50", "DraftAttention2 | 3D neighbor blocks"))
ANGLES = (25, 115, 215)
BACKGROUND = (243, 246, 249)


def surface(scene):
    xyz, rgb = [], []
    meshes = scene.dump()
    area = sum(mesh.area for mesh in meshes)
    for mesh in meshes:
        count = max(1, int(750_000 * mesh.area / area))
        points, face = trimesh.sample.sample_surface(mesh, count, seed=42)
        source = mesh.visual
        material = getattr(source, "material", None)
        texture = getattr(material, "baseColorTexture", None)
        if texture is not None and source.uv is not None:
            bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face], points)
            uv = np.einsum("ni,nij->nj", bary, source.uv[mesh.faces[face]])
            pixels = np.asarray(texture.convert("RGB"))
            u, v = uv.T % 1
            color = pixels[np.minimum(((1-v) * pixels.shape[0]).astype(int), pixels.shape[0] - 1),
                           (u * pixels.shape[1]).astype(int)]
            factor = material.baseColorFactor
            if factor is not None:
                color = color * (np.asarray(factor[:3]) / 255)
        else:
            color = np.asarray(source.to_color().face_colors[face, :3] if hasattr(source, "to_color")
                               else source.face_colors[face, :3])
        illumination = .69 + .31 * np.maximum(0, mesh.face_normals[face] @ np.array([.32, .91, .26]))
        xyz.append(points)
        rgb.append(np.clip(color * illumination[:, None], 0, 255).astype(np.uint8))
    return np.concatenate(xyz), np.concatenate(rgb)


def view(xyz, rgb, center, scale, angle, size):
    az, el = np.deg2rad([angle, 13])
    camera = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    u = np.cross(np.array([0, 1, 0]), camera)
    u /= np.linalg.norm(u)
    v = np.cross(camera, u)
    shifted = xyz - center
    width = size * 2
    uv = shifted @ np.stack((u, -v), axis=1)
    x, y = np.rint(uv * (width / scale) + (width - 1) / 2).astype(int).T
    keep = (x >= 1) & (x < width - 1) & (y >= 1) & (y < width - 1)
    point = y[keep] * width + x[keep]
    depth = shifted[keep] @ camera
    order = np.argsort(-depth)
    _, nearest = np.unique(point[order], return_index=True)
    chosen = order[nearest]

    canvas = np.full((width * width, 3), BACKGROUND, dtype=np.uint8)
    colors = rgb[keep][chosen]
    closest = point[chosen]
    for offset in (1, -1, width, -width):
        canvas[closest + offset] = colors
    canvas[closest] = colors
    return Image.fromarray(canvas.reshape(width, width, 3)).resize((size, size), Image.Resampling.LANCZOS)


def render(paths, destination, font_path=None, labels=None):
    scenes = [trimesh.load_scene(path, process=False) for path in paths]
    center = scenes[0].bounds.mean(0)
    scale = float(max(np.linalg.norm(scene.bounds - center, axis=-1).max() for scene in scenes) * 2.03)
    cell = 346
    row_height = 362
    margin = 24
    image = Image.new("RGB", (2 * margin + 3 * cell, 2 * margin + 3 * row_height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, 19) if font_path else ImageFont.load_default(size=19)
    labels = labels or [label for _, label in MODES]
    for idx, (scene, label) in enumerate(zip(scenes, labels)):
        top = margin + idx * row_height
        draw.text((margin, top), label, font=font, fill=(24, 36, 49))
        xyz, rgb = surface(scene)
        for column, az in enumerate(ANGLES):
            image.paste(view(xyz, rgb, center, scale, az, cell), (margin + column * cell, top + 20))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("glb", nargs=3, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font")
    parser.add_argument("--labels", nargs=3)
    args = parser.parse_args()
    render(args.glb, args.output, args.font, args.labels)
