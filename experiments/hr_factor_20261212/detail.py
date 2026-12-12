"""Local rerenders on one fixed set of rays per subject, chosen from baseline alone."""
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label,distance_transform_edt
from PIL import Image,ImageDraw
from visuals import load_mesh,render

COLUMNS=['sdpa','bg','bu','self','tg','tt']
CAPTIONS=['SDPA','Pooled / global','Pooled / even','Protect self','Mass / frozen','Mass / global']
def one(root,s,engine):
    out=root/'show'
    frame=json.loads((out/f'{s}-factor.json').read_text())
    folder=root/s
    def depth(m):
        with np.load(folder/'cache'/f'{m}.npz') as d:
            return d['depth']
    ref=depth('sdpa')
    b=depth('bg')
    candidates=[]
    for j,dep in enumerate(ref):
        missing=(distance_transform_edt(np.isfinite(dep))>5)&~np.isfinite(b[j])
        lbl,n=label(missing,np.ones((3,3),bool))
        sizes=np.bincount(lbl.ravel())[1:]
        if n: candidates.append((int(sizes.max()),j,np.where(lbl==sizes.argmax()+1)))
    size,j,(y,x)=max(candidates,key=lambda a:a[0])
    angle=render.ANGLES[j]
    basis=render.camera(angle)
    width=max(82.,min(840.,2.2*max(1+np.ptp(x),1+np.ptp(y))))
    cx,cy=.5*(x.min()+x.max()+1),.5*(y.min()+y.max()+1)
    ctr=np.array(frame['center'])+basis[:,:2]@np.array([cx-420,cy-420])*(frame['extent']/840)
    details=dict(angle=int(angle),area=size,cx=float(cx),cy=float(cy),width=float(width),arms={})
    tiles=[]
    for m in COLUMNS:
        d=depth(m)[j,y,x]
        near=int((np.abs(d-ref[j,y,x])*1024<=4).sum())
        details['arms'][m]=dict(near=near,open=int((~np.isfinite(d)).sum()))
        mesh=load_mesh(folder/f'{m}.npz')
        crop=render.render(mesh,engine,basis,ctr,frame['extent']*width/840)['shape']
        tiles.append(np.array(crop))
        del mesh,crop
    print(s,details,flush=True)
    np.savez(folder/'detail.npz',crops=np.stack(tiles))
    (out/f'{s}-detail.json').write_text(json.dumps(details,indent=2)+'\n')

def board(root,samples):
    out=root/'show'
    tile,stride=244,302
    bg=(246,248,250)
    img=Image.new('RGB',(tile*6+42,102+len(samples)*stride),bg)
    p=ImageDraw.Draw(img)
    ink=(19,38,56)
    p.text((22,10),'HR self-attention   /   Largest baseline opening in each sample',ink,font=render.font(23))
    p.text((22,43),'Same camera and scale within each row. Counts show rays restored within four voxels of the SDPA surface.',ink,font=render.font(16))
    for i,m in enumerate(CAPTIONS):
        p.text((22+tile*i,75),m,ink,font=render.font(17))
    for i,s in enumerate(samples):
        a=json.loads((out/f'{s}-detail.json').read_text())
        with np.load(root/s/'detail.npz') as f:
            tiles=f['crops']
        for k,m in enumerate(COLUMNS):
            x,y=22+k*tile,103+i*stride
            if k==0: tag=f"{s}    /    {a['angle']} deg"
            else: tag=f"{a['arms'][m]['near']:,} of {a['area']:,}"
            p.text((x,y),tag,ink,font=render.font(16))
            img.paste(Image.fromarray(tiles[k]).resize((tile-6,tile-6),Image.Resampling.LANCZOS),(x,y+28))
    img.save(out/('detail.png' if len(samples)>1 else f'{samples[0]}-detail.png'))

if __name__=='__main__':
    root=Path(sys.argv[1])
    samples=sys.argv[2:]
    with tempfile.TemporaryDirectory() as tmp:
        engine=render.rasterizer(tmp)
        for s in samples:
            if not (root/'show'/f'{s}-detail.json').exists():
                one(root,s,engine)
            if len(samples)>1:
                board(root,[s])
    board(root,samples)
