"""Draw the same-input probe results. No data from the decoded meshes enters this plot."""
import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw

from boards import BG, INK, RULE, SUB, TEAL, text

BLUE = '#286a9b'
TAGS = {1:'前 32 对', 2:'隔对取样'}
COLORS = {1:BLUE, 2:TEAL}


def diagnostic(root):
    with (root/'alignment.csv').open(encoding='utf-8') as f:
        entries = {(int(r['pair_step']), r['layer']):r for r in csv.DictReader(f)
                   if r['sample']=='pooled'}
    with (root/'alignment_heads.csv').open(encoding='utf-8') as f:
        heads = {(int(r['pair_step']),int(r['layer']),int(r['head'])):int(r['improved_images_01'])
                 for r in csv.DictReader(f)}
    if len(entries)!=62 or len(heads)!=720 or not all(c in range(5) for c in heads.values()):
        raise ValueError('Expected 30 layers, 12 heads and both projections')
    w = 1930
    img=Image.new('RGB',(w,1594),'white')
    d=ImageDraw.Draw(img)
    d.rectangle((0,0,9,120),fill=TEAL)
    text(d,(36,40),'注意力诊断   /   线性增量和需要补回的方向',40,True)
    text(d,(36,94),'四个样本沿用纯 DA15 的轨迹，在同一 Q、K、V 上比较。目标方向为 SDPA 减去 DA15，增量取融合后实际输出的变化。',25,False,SUB)
    d.rectangle((0,134,w,199),fill=INK)
    text(d,(35,165),'固定投影',25,True,'white')
    for x,l in [(594,'方向余弦'),(1013,'降低误差所需余弦'),(1430,'α = 0.1 的误差变化'),(1884,'α = 0.9 的误差倍数')]:
        text(d,(x,165),l,25,True,'white','rm')
    for step,y in ((1,239),(2,314)):
        r=entries[step,'all']
        color=COLORS[step]
        text(d,(35,y),TAGS[step],29,True,color)
        vals = (f"{float(r['cos_to_error']):.4f}",f"> {float(r['cos_needed_01']):.4f}",
                f"{100*(float(r['error_ratio_01'])-1):+.2f}%",f"{float(r['error_ratio_09']):.2f}×")
        for x,v in zip((594,1013,1430,1884),vals):
            text(d,(x,y),v,31,True,INK,'rm',True)
        d.line((32,y+37,w-34,y+37),fill=RULE,width=2)
    text(d,(35,394),'误差均指相对同输入 SDPA 输出的平方误差之和。前两项对应 α = 0.1，按四图所有调用的能量累计。',24,False,SUB)
    text(d,(35,469),'每层加上 0.1 后，误差改变了多少？',33,True)
    for step,x in ((1,1375),(2,1620)):
        d.rectangle((x,454,x+26,480),fill=COLORS[step])
        text(d,(x+42,468),TAGS[step],25,True,COLORS[step])
    values = {(p,i):100.*(float(entries[p,str(i)]['error_ratio_01'])-1) for p in (1,2) for i in range(30)}
    bottom=min(0,math.floor(min(values.values())/10)*10)
    upper=max(10,math.ceil(max(values.values())/10)*10)
    left,right=117,1895
    y_at=lambda v: round(840-(v-bottom)/(upper-bottom)*292)
    for n in range(bottom,upper+1,10):
        d.line((left,y_at(n),right,y_at(n)),fill=RULE if n else SUB,width=2)
        text(d,(left-17,y_at(n)),f'{n}%',22,False,SUB,'rm',True)
    space=(right-left)/30
    for i in range(30):
        x=left+(i+.5)*space
        text(d,(x,871),str(i),22,False,SUB,'mm',True)
        for p,off in ((1,-19),(2,2)):
            a,b=sorted([y_at(values[p,i]),y_at(0)])
            d.rectangle((x+off,a,x+off+17,b),fill=COLORS[p])
    text(d,(50,871),'层',21,True,SUB)
    text(d,(35,950),'哪些头在不同样本上重复受益？',33,True)
    text(d,(35,1005),'每张图对同一层、同一头的 21 次前向求和。格内数字是加入 0.1 后误差降低的图片数，空白表示 0 张。层、头均从 0 计。',24,False,SUB)
    palette=(BG,'#c9e6e1','#87c3bd','#338980','#005f57')
    for p,x0 in ((1,80),(2,1046)):
        count=sum(v==4 for (k,l,h),v in heads.items() if k==p)
        text(d,(x0,1074),TAGS[p],27,True,COLORS[p])
        text(d,(x0+815,1074),f'4 张均下降的头有 {count} 个，共 360 个',23,False,SUB,'rm')
        text(d,(x0-20,1121),'层',19,True,SUB,'mm')
        for i in range(30):
            x=x0+i*27
            text(d,(x+12,1121),str(i),17,False,SUB,'mm',True)
            for j in range(12):
                y=1145+j*27
                n=heads[p,i,j]
                if i==0:
                    text(d,(x0-20,y+12),str(j),18,False,SUB,'mm',True)
                d.rectangle((x,y,x+24,y+24),fill=palette[n])
                if n:
                    text(d,(x+12,y+12),str(n),17,True,'white' if n>=3 else INK,'mm',True)
        text(d,(x0-20,1488),'头',19,True,SUB,'mm')
    d.line((32,1514,w-34,1514),fill=RULE,width=2)
    text(d,(36,1550),'探针只在预热时读取数值，采样器仍接收原始 DA15 输出。此图解释单次注意力输出的变化，生成几何须查看各自完整轨迹的灰模。',23,False,SUB)
    img.save(root/'alignment.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Directory containing alignment.csv and alignment_heads.csv')
    diagnostic(p.parse_args().root)
