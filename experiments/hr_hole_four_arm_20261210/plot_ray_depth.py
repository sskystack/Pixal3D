"""Plot local first-hit depth errors at native ray resolution for four sparse arms."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from export_mesh_channels import rasterizer

TITLES = ['Head 1', 'Head 2', 'Front leg 1', 'Front leg 2', 'Shell 1', 'Shell 2']
LABELS = ['Reselect', 'Reuse', 'Reselect + residual', 'Reuse + residual']
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'


def render_depth(path, rays, engine):
    basis = np.asarray(rays['basis'])
    size = rays['size']
    with np.load(path) as obj:
        v = (obj['vertices']*[-1,1,-1] - rays['center']) @ basis
        v[:,:2] = v[:,:2]*(size/rays['extent']) + size/2
        f = np.ascontiguousarray(obj['faces'], np.int32)
    depth = np.full((size,size),-np.inf,np.float32)
    engine(np.ascontiguousarray(v,np.float32), f, len(f), size, depth,
           np.full((size,size),-1,np.int32),np.empty((size,size,2),np.float32))
    return depth


def plot(args):
    ray = json.loads(args.rays.read_text())
    font=ImageFont.truetype(FONT,14)
    im=Image.new('RGB',(850,578),'white')
    draw=ImageDraw.Draw(im)
    draw.text((12,10),'First-hit depth relative to SDPA | side view, 21 x 21 rays per crop',fill='black',font=font)
    for i,title in enumerate(TITLES):
        draw.text((157+i*113,42), title,fill='black',font=font)
    with TemporaryDirectory() as temp:
        engine=rasterizer(temp)
        ref=render_depth(args.meshes[0],ray,engine)
        for j,(path,label) in enumerate(zip(args.meshes[1:],LABELS)):
            d=render_depth(path,ray,engine)
            a,b=np.isfinite(ref),np.isfinite(d)
            delta=np.zeros_like(ref)
            np.subtract(d,ref,out=delta,where=a & b)
            delta*=1024
            rgb=np.full((*ref.shape,3), 238, np.uint8)
            valid=a & b
            for sign,color in [(1,[192,98,13]),(-1,[40,99,169])]:
                mask=valid & (sign*delta>=0)
                amount=np.clip(np.abs(delta[mask])/6,0,1)[:,None]
                rgb[mask]=np.rint((1-amount)*238+amount*np.asarray(color)).astype('uint8')
            rgb[a & ~b]=[211,14,116]
            rgb[~a]=[50,50,50]
            draw.text((8,108+j*112),label,fill='black',font=font)
            for i,t in enumerate(ray['targets'].values()):
                x,y=t['pixel']
                cell=Image.fromarray(rgb[y-10:y+11,x-10:x+11]).resize((105,105),Image.Resampling.NEAREST)
                col,row=153+i*113,67+j*112
                im.paste(cell,(col,row))
                draw.rectangle((col+49,row+49,col+55,row+55),outline='black',width=1)
    for x,clr,txt in [(12,(211,14,116),'Uncovered'),(127,(40,99,169),'Behind ref.'),(243,(238,238,238),'Same depth'),(373,(192,98,13),'Ahead of ref.'),(520,(50,50,50),'Outside ref.')]:
        draw.rectangle((x,529,x+12,541),fill=clr,outline='grey')
        draw.text((x+17,526),txt,fill='black',font=font)
    draw.text((12,550),'Color saturates at +/-6 voxel widths. Black outline marks the selected ray.', fill='black',font=font)
    im.save(args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('rays',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('meshes',nargs=5,type=Path,metavar='MESH')
    plot(p.parse_args())
