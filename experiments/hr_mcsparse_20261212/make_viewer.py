"""Pack the fixed-view PNG renders and aggregate data into an offline report."""
from pathlib import Path
import argparse
import base64
import json
from PIL import Image


def build(root):
    d=json.loads((root/'summary.json').read_text())
    graphics={}
    d['downloads']={}
    for s in d['order']:
        choices={'36 个角度与缺口标注':f'orbit/{s}.html',
                 'SDPA 灰模':f'meshes/{s}-sdpa.glb',
                 'Draft 50% 灰模':f'meshes/{s}-bg.glb',
                 'MC 15% 灰模':f'meshes/{s}-mc15.glb'}
        d['downloads'][s]={label:link for label,link in choices.items() if (root/link).is_file()}
    for s in d['order']:
        graphics[s]={}
        for m in ['sdpa',*d['methods']]:
            f=root/'show'/f'{s}-{m}.png'
            with Image.open(f) as im:
                assert im.size==(1260,420)
                im.verify()
            graphics[s][m]='data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode()
    page=Path(__file__).with_name('viewer.html').read_text()
    target=root/'compare.html'
    target.write_text(page.replace('/*DATA*/',json.dumps(d,ensure_ascii=False,allow_nan=False))
                      .replace('/*IMAGES*/',json.dumps(graphics)))
    print('Offline report',len(d['methods']),'comparisons',target.stat().st_size,'bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    build(p.parse_args().root)
