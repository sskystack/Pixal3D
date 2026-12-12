"""Preselect the largest connected final gap by area and follow the same rays backwards."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image,ImageDraw
from scipy.ndimage import label
import export_mesh_channels as r

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
root=p.parse_args().root
out=root/'results'
gaps=np.load(out/'gaps.npz')['gaps']
cam=json.loads(Path('/data/zhouchongtian/pixal-three-diagonal-1210/holes.json').read_text())
candidates=[]
for j,mask in enumerate(gaps[-1]):
    ix,n=label(mask,np.ones((3,3),bool))
    area=np.bincount(ix.ravel())[1:]
    candidates.append((int(area.max()),j,np.where(ix==area.argmax()+1)))
n,j,(y,x)=max(candidates,key=lambda t:t[0])
az=r.ANGLES[j]
basis=r.camera(az)
width=82.
cx,cy=(x.min()+x.max()+1.)*.5,(y.min()+y.max()+1.)*.5
center=np.array(cam['center'])+basis[:,:2]@np.array([cx-420,cy-420])*(cam['extent']/840)
def depth(mode,i):
    with np.load(root/'cache'/f'{mode}-{i:02}.npz') as a:
        return a['depth'][j,y,x]
def raw(mode,i):
    with np.load(root/f'{mode}-{i:02}.npz') as data:
        mesh=trimesh.Trimesh(vertices=data['vertices']*[-1,1,-1],faces=data['faces'],process=False)
    return r.render(mesh,engine,basis,center,cam['extent']*width/840)['shape']
def measure(i):
    arms=['dd','ss','sd','ds','mix']
    if i==12:
        arms+=['sh','dh','shsh','sshh','shhh','sdsh','ssdh','sddh','dssh']
    ref=depth('dd',i)
    values={}
    for m in arms:
        z=depth(m,i)
        valid=np.isfinite(z)&np.isfinite(ref)
        near=int((abs(z[valid]-ref[valid])*1024<=4).sum())
        values[m]=dict(background=int((~np.isfinite(z)).sum()),near=near,
                       near_ref_count=int(np.isfinite(ref).sum()))
    return dict(step=i,lost_now=int(gaps[i-1,j,y,x].sum()),
        lost_until_end=int(gaps[i-1:,j][:,y,x].all(0).sum()),arms=values)
rows=[measure(i) for i in range(1,13)]
(out/'focus.json').write_text(json.dumps(dict(angle=az,rays=n,center=[cx,cy],width=width,
    xy=np.stack([x,y],axis=1).tolist(),steps=rows),indent=2)+'\n')
print([(e['step'],e['lost_now'],e['lost_until_end']) for e in rows],rows[-1]['arms'],flush=True)
bg=r.BACKGROUND
ink=(24,40,62)
tile=236
grid=Image.new('RGB',(6*tile+48,3*(tile+12)+112),bg)
pen=ImageDraw.Draw(grid)
pen.text((21,12),f'Largest final gap    /    {az} deg    /    Raw x0 surface, same camera crop',font=r.font(23),fill=ink)
pen.text((22,49),'Rows: SDPA reference   /   Sparse, FP16 only   /   Sparse history with current SDPA velocity',font=r.font(17),fill=ink)
with tempfile.TemporaryDirectory() as tmp:
    engine=r.rasterizer(tmp)
    for i in range(7,13):
        xx=(i-7)*tile+24
        pen.text((xx+5,78),f'Step {i:02}     {rows[i-1]["lost_now"]}/{n} gaps',font=r.font(16),fill=ink)
        for k,m in enumerate(['dd','ss','sd']):
            grid.paste(raw(m,i).resize((tile-4,tile-4),Image.Resampling.LANCZOS),(xx,108+k*(tile+12)))
        print('ZOOM',i,flush=True)
grid.save(out/'focus.png')
