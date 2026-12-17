"""Package the portable viewer with the exact files it references, without private runtime logs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from gallery import SAMPLES, MODES


def gallery_files(root):
    html = (root/'index.html').read_text(encoding='utf-8')
    block = re.search(r'<script type="application/json" id="data">(.*?)</script>',html)
    if not block:
        raise ValueError('Missing gallery data')
    data = json.loads(block.group(1))
    files = {'index.html'}
    groups = [(data['results'],'')]
    if 'xyz' in data:
        groups.append((data['xyz'],'xyz/'))
    for group, prefix in groups:
        files.add(prefix+'summary.csv')
        for report in ('overview.png','timing.png','details.png','alignment.png','projections.png'):
            if (root/(prefix+report)).is_file():
                files.add(prefix+report)
        with (root/(prefix+'summary.csv')).open(encoding='utf-8-sig',newline='') as f:
            rows={(r['sample'],r['mode']):r for r in csv.DictReader(f)}
        for s in (*SAMPLES, 'mean'):
            for m in MODES:
                record=group[s][m]
                if not all(float(rows[s,m][k])==record[k] for k in ('total_s','hr_s','speedup')):
                    raise ValueError(f'{prefix}{s}/{m} CSV is out of sync')
                if s=='mean':
                    continue
                for key, folder, suffix in [('source','views','.png'), ('orbit','orbit','.webp')]:
                    if key=='orbit' and key not in record:
                        continue
                    expected=f'{prefix}{folder}/{s}-{m}{suffix}'
                    if record[key]!=expected:
                        raise ValueError(f'Invalid local path {record[key]}')
                    files.add(expected)
    return sorted(files)


def pack(root,dest):
    files=gallery_files(root)
    readme = ('先完整解压，再双击 index.html。无需联网。\n'
              '左、中、右为 SDPA、纯 DA15 和加权线性分支。点击权重或样本，图片和耗时会一起切换。\n'
              '在 1× 下左右拖动可同步环视。单击放大，拖动平移，按 Esc 复位。\n'
              '灰模直接来自 Shape Decoder，没做补洞或简化。大权重下部分网格只剩零散碎片。\n'
              '速度只覆盖 1024 级 HR Shape 的准备和 12 步采样，未计入解码或其他阶段。\n'
              'overview、details 和 timing 分别是总览、局部与速度图。主目录使用前 32 对。\n')
    if 'xyz/summary.csv' in files:
        readme+=('xyz 目录采用三轴隔对取样，单独重测两个基线。可在页面顶部切换两组。\n'
                 'alignment 图为同一组输入下的注意力诊断，生成质量请看灰模。\n')
    digests={}
    tmp=dest.with_suffix('.part.zip')
    with ZipFile(tmp,'w') as z:
        z.writestr('说明.txt',readme,compress_type=ZIP_DEFLATED)
        for f in files:
            data=(root/f).read_bytes()
            digests[f]=hashlib.sha256(data).hexdigest()
            z.writestr(f,data,compress_type=ZIP_STORED if f.endswith(('.png','.webp')) else ZIP_DEFLATED)
        z.writestr('SHA256SUMS',''.join(f'{h}  {f}\n' for f,h in digests.items()),compress_type=ZIP_DEFLATED)
    with ZipFile(tmp) as z:
        if len(z.namelist())!=len(files)+2 or z.read('说明.txt').decode()!=readme:
            raise ValueError('Incomplete archive')
        for f,h in digests.items():
            if hashlib.sha256(z.read(f)).hexdigest()!=h:
                raise ValueError('Archive readback mismatch '+f)
    tmp.replace(dest)
    print(f'Checked {len(files)} assets and viewer files, {dest.stat().st_size} bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    pack(a.root,a.dest)
