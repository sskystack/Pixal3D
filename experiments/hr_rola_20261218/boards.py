"""Static boards for the measured HR study. No geometric corrections or per-method crops."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gallery import ANGLES, MODES, SAMPLES, read_results

INK = '#112e43'
SUB = '#506877'
TEAL = '#006f68'
LIGHT = '#e1f2ef'
BG = '#f3f6f9'
RULE = '#c8d6de'
NAMES = dict(zip(SAMPLES, ('龟背城堡', '塔楼', '半身像', '盔甲')))
MAIN = {'0_img':2,'1_img':0,'4_img':2,'10_img':0}
HIGHLIGHTS = ('sdpa','da15','w1','w3','w4','w5','w9')
DETAILS = (
    ('1_img',1,195,44,'塔尖和塔身'),
    ('0_img',0,170,180,'龟壳与城墙'),
    ('0_img',1,170,180,'龟壳侧面'),
    ('4_img',2,180,103,'发髻与面部'),
    ('4_img',0,180,290,'背部衣领'),
    ('10_img',2,195,185,'双手与杯沿'),
)


@lru_cache(None)
def font(size, bold=False, latin=False):
    if latin:
        return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', size, int(bold))
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size,2 if bold else 0)


def label(m):
    return {'sdpa':'SDPA','da15':'DA15'}.get(m, 'DA15 + ' + '0.' + m[1:])


def text(d, xy, string, size=28, bold=False, color=INK, align='lm', latin=False):
    d.text(xy, string, font=font(size,bold,latin), fill=color, anchor=align)


def title(image, heading, caption, step):
    d = ImageDraw.Draw(image)
    d.rectangle((0,0,image.width,124),fill='white')
    d.rectangle((0,0,9,124),fill=TEAL)
    text(d,(34,40),heading,37,True)
    text(d,(34,92),caption,23,False,SUB)
    badge = '前 32 对   X21 / Y11 / Z0' if step==1 else '隔对取样   X11 / Y10 / Z11'
    text(d,(image.width-32,40),badge,23,True,TEAL,'rm')
    return d


def tile(root, sample, mode, view, side, box=None):
    with Image.open(root/'views'/f'{sample}-{mode}.png') as img:
        h=img.height
        region = img.crop((view*h,0,(view+1)*h,h))
        if box:
            region = region.crop(box)
        return region.resize((side,side), Image.Resampling.LANCZOS)


def overview(root, step, modes=HIGHLIGHTS):
    size,left,top = 378,175,198
    image = Image.new('RGB',(left + len(modes)*size, top+4*size+62), BG)
    d = title(image,'Pixal3D   /   HR Shape 灰模对照',
              '相同 HR 输入与相机  ·  未补洞、无材质  ·  稀疏分支权重固定为 1，列名中的小数为线性分支权重',step)
    d.rectangle((0,125,image.width,top-1),fill=INK)
    text(d,(28,161),'样本与角度',22,True,'white')
    for j,m in enumerate(modes):
        text(d,(left+(j+.5)*size,161),label(m),31,True,'white','mm',True)
    for i,s in enumerate(('1_img','0_img','4_img','10_img')):
        y = top + i*size
        angle = MAIN[s]
        text(d,(26,y+size*.5-29),NAMES[s],28,True)
        text(d,(26,y+size*.5+15),s,23,False,SUB,latin=True)
        text(d,(26,y+size*.5+50),f'{ANGLES[angle]}°',23,False,SUB,latin=True)
        for j,m in enumerate(modes):
            image.paste(tile(root,s,m,angle,size),(left+j*size,y))
        d.line((0,y+size-1,image.width,y+size-1),fill=RULE,width=2)
    d.line((left+2*size,top,left+2*size,top+4*size),fill=RULE,width=2)
    text(d,(26,image.height-31),'DA15 保留约 15% 的邻域块，BF16 打分，FP16 计算保留块。完整九档及三个视角见交互页。',23,False,SUB)
    image.save(root/'overview.png')
    image.resize((1280,round(image.height*1280/image.width)),Image.Resampling.LANCZOS).save(root/'overview-small.png')


def details(root, step):
    """Pixel-for-pixel crops of the six most informative low-weight panels."""
    side,left,top = 320,222,194
    modes=MODES[:6]
    image=Image.new('RGB',(left+side*len(modes),top+side*len(DETAILS)+60),BG)
    d=title(image,'局部对照   /   低权重下的表面变化',
            '同一行从原始 720 像素视图截取相同的 320 × 320 像素区域。观察同一物体的不同面，尤其是轮廓、透底和碎片。',step)
    d.rectangle((0,125,image.width,top-1), fill=INK)
    text(d,(26,159),'观察区域',24,True,'white')
    for j,m in enumerate(modes):
        text(d,(left+(j+.5)*side,159),label(m),29,True,'white','mm',True)
    for i,(s,a,x,y,part) in enumerate(DETAILS):
        pos=top+i*side
        text(d,(24,pos+120),part,28,True)
        text(d,(24,pos+163),f'{s}   {ANGLES[a]}°',23,False,SUB,latin=True)
        text(d,(24,pos+204),f'({x}, {y})',21,False,SUB,latin=True)
        for j,m in enumerate(modes):
            with Image.open(root/'views'/f'{s}-{m}.png') as im:
                if im.size!=(2160,720):
                    raise ValueError('Original 720 px three-view sheets are required for these crops')
                sx=720*a+x
                image.paste(im.crop((sx,y,sx+side,y+side)),(left+j*side,pos))
        d.line((0,pos+side-1,left-1,pos+side-1),fill=RULE,width=2)
    text(d,(26,image.height-29),'括号内为截取区域左上角在对应单视图中的像素坐标。各行直接使用解码结果，未做补洞或锐化。',23,False,SUB)
    image.save(root/'details.png')


def projections(root):
    """Show what changes at a given weight across the two rank-64 selectors."""
    other=root/'xyz'
    cols=[(root,'sdpa','SDPA'),(root,'da15','纯 DA15'),
          (root,'w3','前缀 · 0.3'),(other,'w3','三轴 · 0.3'),
          (root,'w5','前缀 · 0.5'),(other,'w5','三轴 · 0.5')]
    rows=[('1_img',1),('0_img',0),('4_img',2),('10_img',2)]
    side,left,top=384,186,196
    canvas=Image.new('RGB',(left+len(cols)*side,top+len(rows)*side+64),BG)
    d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,canvas.width,124),fill='white')
    d.rectangle((0,0,9,124),fill=TEAL)
    text(d,(34,39),'同一权重下的两种 64 维取样',38,True)
    text(d,(34,93),'前缀选取 X / Y / Z 各 21 / 11 / 0 对，三轴取样为 11 / 10 / 11 对。共享相机与尺度，所有基线网格和三视图均逐字节匹配。',24,False,SUB)
    d.rectangle((0,125,canvas.width,top-1),fill=INK)
    text(d,(28,160),'样本与角度',22,True,'white')
    for j,(_,_,name) in enumerate(cols):
        text(d,(left+(j+.5)*side,160),name,30,True,'white','mm')
    for i,(s,a) in enumerate(rows):
        first,second=[json.loads((p/'views'/f'{s}.json').read_text()) for p in [root,other]]
        if any(first[k]!=second[k] for k in ['angles','center','extent','elevation','side']):
            raise ValueError('Projection camera mismatch')
        for m in MODES[:2]:
            if any(first['renders'][m][k]!=second['renders'][m][k] for k in ['mesh_sha256','png_sha256']):
                raise ValueError('Projection reference mismatch')
        y=top+i*side
        text(d,(24,y+side/2-32),NAMES[s],28,True)
        text(d,(24,y+side/2+12),s,23,False,SUB,latin=True)
        text(d,(24,y+side/2+49),f'{ANGLES[a]}°',23,False,SUB,latin=True)
        for j,(folder,mode,_) in enumerate(cols):
            canvas.paste(tile(folder,s,mode,a,side),(left+j*side,y))
        d.line((0,y+side-1,canvas.width,y+side-1),fill=RULE,width=2)
    for j in [2,4]:
        d.line((left+j*side,top,left+j*side,top+side*len(rows)),fill=RULE,width=3)
    text(d,(26,canvas.height-31),'各组独立采样 12 步，四列融合的稀疏权重均为 1。改变取样也会改变 Q/K 通道和旋转频率，无法将差异单独归于某个轴。',23,False,SUB)
    canvas.save(root/'projections.png')
    canvas.resize((1360,round(1360*canvas.height/canvas.width)),Image.Resampling.LANCZOS).save(root/'projections-small.png')


def full(root, step, results, s):
    side,left,top=480,232,190
    image=Image.new('RGB',(left+3*side,top+len(MODES)*side+56),BG)
    d=title(image,f'{NAMES[s]}   /   {s}    全部权重与视角',
            'SDPA 与纯 Draft 为对照。各行使用相同尺度，左侧为含准备的 HR 耗时（两轮平均）及相对 SDPA 的加速比。',step)
    d.rectangle((0,125,image.width,top-1),fill=INK)
    text(d,(26,157),'方法',24,True,'white')
    for i,angle in enumerate(ANGLES):
        text(d,(left+(i+.5)*side,157),f'{angle}°',28,True,'white','mm',True)
    for j,m in enumerate(MODES):
        y=top+j*side
        t=results[s][m]
        text(d,(24,y+side*.5-40),label(m),30,True,INK,latin=True)
        text(d,(24,y+side*.5+12),f"{t['total_s']:.3f} s",26,False,SUB,latin=True)
        text(d,(24,y+side*.5+55),f"{t['speedup']:.3f}×",26,True,TEAL,latin=True)
        if t.get('viewMisses'):
            text(d,(24,y+side*.5+103),'投影不足 1 像素',21,True,'#854305')
        for i in range(3):
            image.paste(tile(root,s,m,i,side),(left+i*side,y))
        d.line((0,y+side-1,image.width,y+side-1), fill=TEAL if j==1 else RULE,width=2)
    text(d,(24,image.height-28),'Shape Decoder 直接输出，无修补、无材质。HR 计时不含解码、纹理或前序阶段。',21,False,SUB)
    image.save(root/'boards'/f'{s}.png')


def timing(root, step):
    with (root/'summary.csv').open() as f:
        avg={r['mode']:r for r in csv.DictReader(f) if r['sample']=='mean'}
    width,top,stride=1600,215,73
    canvas=Image.new('RGB',(width,top+len(MODES)*stride+116),'white')
    d=title(canvas,'HR Shape   /   相对 SDPA 的速度',
            'RTX 4090   ·   四张图等权平均   ·   每种配置预热后计时两轮   ·   包含布局准备和完整 12 步去噪',step)
    start,end = 265,1015
    scale = (end-start)/16.
    d.rectangle((0,125,width,183),fill=INK)
    for header,x,align in [('方法',34,'lm'), ('平均总耗时（秒）',start,'lm'),('耗时',1140,'rm'),
                           ('加速比',1328,'rm'), ('比纯 DA 多用',1554,'rm')]:
        text(d,(x,154),header,24,True,'white',align)
    for tick in (0,4,8,12,16):
        x=start+tick*scale
        d.line((x,top,x,top+len(MODES)*stride-3),fill='#e2ebef',width=2)
        text(d,(x,201),str(tick),20,False,SUB,'mm',True)
    for j,m in enumerate(MODES):
        r=avg[m]
        y=top+j*stride+stride//2
        color = INK if j==0 else '#2672a4' if j==1 else TEAL
        total=float(r['total_s'])
        text(d,(34,y),label(m),28,True,color,latin=True)
        d.rectangle((start,y-16,start+total*scale,y+16),fill=color)
        text(d,(1140,y),f'{total:.3f}',28,True,INK,'rm',True)
        text(d,(1328,y),f"{float(r['speedup']):.3f}×",28,True,color,'rm',True)
        delta = float(r['delta_vs_draft_s'])
        text(d,(1554,y),'—' if j==1 else f'{delta:+.3f} s',25,False,SUB,'rm',True)
        if j==1:
            d.line((30,y+stride//2,width-32,y+stride//2),fill=RULE,width=2)
    y=top+len(MODES)*stride
    d.line((32,y,width-32,y),fill=RULE,width=2)
    text(d,(34,y+35),'加速比由 SDPA 四图平均总耗时除以对应方法平均总耗时得到。解码和其他阶段不计入。',22,False,SUB)
    text(d,(34,y+77),'DA15 保留约 15% 的块。九档融合执行相同的线性算子，权重大小本身不改变计算量。',22,False,SUB)
    canvas.save(root/'timing.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--step',type=int,choices=(1,2),default=1)
    p.add_argument('--compare-xyz',action='store_true',help='Also draw matched cross-projection panels')
    a=p.parse_args()
    results=read_results(a.root,a.step)['results']
    (a.root/'boards').mkdir(exist_ok=True)
    overview(a.root,a.step)
    details(a.root,a.step)
    timing(a.root,a.step)
    for s in SAMPLES:
        full(a.root,a.step,results,s)
    if a.compare_xyz:
        if a.step!=1:
            p.error('Use --compare-xyz from the main results directory')
        projections(a.root)


if __name__=='__main__':
    main()
