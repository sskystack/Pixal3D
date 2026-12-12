"""Build a local, offline comparison from measured masks and unmodified contact sheets."""
from pathlib import Path
import argparse, base64, json
import numpy as np

def b64(blob):
    return base64.b64encode(blob).decode()

def load(root, name):
    render = json.loads((root/'figures'/f'{name}.json').read_text())
    audit = json.loads((root/name/'audit.json').read_text())
    modes = list(render['methods'])
    img = (root/'figures'/f'{name}.png').read_bytes()
    assert int.from_bytes(img[16:20],'big')==1094 and int.from_bytes(img[20:24],'big')==98+388*len(modes)
    with np.load(root/name/'masks.npz') as a:
        out = dict(b=audit['blocks'], budget=audit['kept'], sheet=b64(img), rows=modes,
                   zero=int((a['score']==0).sum()), mode={})
        for mode in ('sdpa','base','log','reverse','row','diag','fp32','oracle'):
            result = render['methods'][mode]
            row = dict(gaps=[v['newly_uncovered_rate'] for v in result['views']],
                       avg=result['mean_newly_uncovered'])
            if mode!='sdpa':
                mask = a[mode+'_mask']
                if mode=='oracle':
                    mask = np.ones_like(mask)
                row.update(mask=b64(np.packbits(mask.ravel()).tobytes()),
                           miss=int((~mask.diagonal()).sum()),error=audit['arms'][mode]['used_rel'])
            out['mode'][mode]=row
    return out

HTML = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>Pixal3D · HR 末步对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#14273c;font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,96%);margin:20px auto 36px}header,nav,.bottom,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:14px}header{justify-content:space-between}h1{font-size:24px;letter-spacing:.01em;margin:0}b{font-weight:600}
small,.sub{color:#516477;font-size:14px}select{font-size:15px;padding:6px 8px;color:inherit;background:white;border:1px solid #bccbd9;border-radius:6px}label{white-space:nowrap;margin-right:10px}
.top{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:12px 0}
article,.panel{border:1px solid #dbe2ea;border-radius:10px;background:white;overflow:hidden}
h2{font-size:16px;margin:10px 14px 0}article p{margin:6px 14px 12px;font-size:14px}
svg{display:block;width:100%;height:auto;margin:6px 0}article svg{background:#f5f7fa}
.panel{padding:12px 16px 16px}.bottom{display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:24px;align-items:start}
canvas{display:block;width:100%;image-rendering:pixelated;max-width:310px;margin:6px auto;cursor:crosshair}
.legend{gap:16px;margin-bottom:8px;font-size:14px}.legend i{display:inline-block;width:11px;height:11px;margin-right:5px;background:var(--c)}
.note{padding-top:6px}.note p{margin:8px 0}.note strong{color:#05685f}.line{display:flex;justify-content:space-between;align-items:center;gap:6px}
hr{border:none;border-top:1px solid #e2e8ef}footer{font-size:13px;color:#4e6376;margin:10px 0}
@media (max-width:820px){main{width:94%}.top{gap:4px}.bottom{grid-template-columns:1fr 1fr;gap:12px}.note{grid-column:1/-1}h2,article p{margin:6px;font-size:13px}.panel{padding:8px}.legend{gap:8px}.sub,small{font-size:12px}h1{font-size:20px}nav{gap:8px}label{margin:0}.line{flex-wrap:wrap;font-size:13px}}
</style>
<main><header><h1>HR 末步选块与灰模缺口</h1><nav>
<label>样本 <select id="sample"><option>1_img</option><option>0_img</option><option>4_img</option><option>10_img</option></select></label>
<label>视角 <select id="view"><option value="1">115° 侧视</option><option value="0">25°</option><option value="2">215°</option></select></label>
<label>干预 <select id="mode"><option value="diag">保留自块</option><option value="reverse">反转零分顺序</option><option value="log">对数域排序</option><option value="row">均分每行预算</option><option value="fp32">固定掩码用 FP32</option><option value="oracle">本头全量 FP32</option></select></label>
</nav></header>
<div class="sub">左图为全程 SDPA。中、右图共享前 11 步，第 12 步只改第 0 层 head 5。灰模采用同一相机与尺度，未经补洞或材质处理。</div>
<div class="top" id="gallery"></div>
<section class="panel"><div class="legend"><b>实际选块</b><span><i style="--c:#344f70"></i>保留</span><span><i style="--c:#e9edf3"></i>跳过</span><span><i style="--c:#07a88e"></i>保留自块</span><span><i style="--c:#ef512f"></i>漏自块</span><small>纵轴为 Q 块，横轴为 K 块。对角线加粗，移动指针可查看行信息。</small></div>
<div class="bottom"><div><div class="line"><b>动态 BF16</b><span id="bstat"></span></div><canvas id="base"></canvas><small id="brow"></small></div>
<div><div class="line"><b id="title"></b><span id="mstat"></span></div><canvas id="alt"></canvas><small id="mrow"></small></div>
<div class="note"><b>怎样读这组对照</b><p id="details"></p><p id="text"></p><hr><p id="err"></p><small>输出误差按该头全部 query 的相对 L2 计算，参照同一输入下的 FP32 全量注意力。后续层照常动态选块。</small></div></div></section>
<footer>Pixal3D · 1024 Shape Decoder · seed 42 · 64 token 邻域块 · 50% 跳块。漏底率按 SDPA 轮廓内距边缘超过 5 像素的射线计算。命中远处背面也算有覆盖，不能据此判断网格封闭或原面恢复。</footer></main>
<script>
const data=DATAHERE;
const el=id=>document.getElementById(id), pct=(n,d=3)=>(n*100).toFixed(d)+'%';
const desc={reverse:'保持所有正分块的选择，只反转零分并列顺序。观察漏选的红色段如何沿对角线移动。',
log:'保留原 BF16 logits，分别计算 log-softmax 后用 logaddexp 混合。极小的概率仍能排序，池化近似仍存在。',
row:'保持分数和该头的总块数与精度配额，把 K 块数均分到每行。同行的零分仍按 K 编号破平局。',
diag:'在漏选的行内，用自块换出最低分的一个保留块，沿用其精度。逐行块数和精度配额都不变。',
fp32:'保持选块完全一致，仅重新计算已选块的 FP32 注意力，最后转回模型数据类型。被删掉的 K 仍然缺失。',
oracle:'单独使用这个头的全量 FP32 输出。右图表示真正参与输出的全部 K，其他头仍按原配置执行。'};
function draw(id,d,mode){
 const c=el(id),b=d.b,r=d.mode[mode],bits=atob(r.mask),use=(i,j)=>{let n=i*b+j;return bits.charCodeAt(n>>3)>>(7-(n&7))&1};
 c.width=c.height=b*2;const ctx=c.getContext('2d');
 for(let i=0;i<b;i++)for(let j=0;j<b;j++){ctx.fillStyle=use(i,j)?'#344f70':'#e9edf3';ctx.fillRect(j*2,i*2,2,2)}
 for(let i=0;i<b;i++){ctx.fillStyle=use(i,i)?'#07a88e':'#ef512f';ctx.fillRect(i*2-2,i*2,6,2)}
 return i=>{let n=0;for(let j=0;j<b;j++)n+=use(i,j);return 'Q'+i+' · 保留 '+n+' 个 K 块 · '+(use(i,i)?'自块在内':'自块漏选')};
}
function update(){
 const d=data[el('sample').value],mode=el('mode').value,title=el('mode').selectedOptions[0].text,view=+el('view').value;
 el('gallery').replaceChildren();
 for(const [key,label] of [['sdpa','SDPA 参考'],['base','动态 BF16'],[mode,title]]){
 const r=d.mode[key],box=document.createElement('article'),x=22+view*350,y=123+d.rows.indexOf(key)*388;
 box.innerHTML='<h2>'+label+'</h2><svg viewBox="'+x+' '+y+' 350 350" aria-label="'+label+'灰模"><image width="1094" height="'+(98+388*d.rows.length)+'" href="data:image/png;base64,'+d.sheet+'"/></svg><p>本视角漏底 '+pct(r.gaps[view])+'　<span class="sub">三视角均值 '+pct(r.avg)+'</span></p>';
 el('gallery').appendChild(box)}
 const a=d.mode.base,b=d.mode[mode],label=r=>'漏 '+r.miss+' / '+d.b+' 个自块';
 el('title').textContent=title;el('bstat').textContent=label(a);el('mstat').textContent=label(b);
 const left=draw('base',d,'base'),right=draw('alt',d,mode),show=i=>{el('brow').textContent=left(i);el('mrow').textContent=right(i)};
 for(const id of ['base','alt'])el(id).onpointermove=e=>show(Math.min(d.b-1,Math.max(0,Math.floor(e.offsetY/el(id).clientHeight*d.b))));
 let i=0;while(i<d.b-1&&!left(i).includes('漏选'))i++;show(i);
 el('details').textContent='该头每个 query 在全量注意力下都最关注自身。原打分共 '+(d.b*d.b).toLocaleString()+' 个块对，其中 '+pct(d.zero/d.b/d.b,1)+' 为零。';
 el('text').textContent=desc[mode];el('err').innerHTML='本头输出误差　<strong>'+pct(a.error,2)+' → '+pct(b.error,2)+'</strong>';
}
document.querySelectorAll('select').forEach(s=>s.onchange=update);update();
</script></html>"""

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    data={n:load(root,n) for n in ('0_img','1_img','4_img','10_img')}
    (root/'compare.html').write_text(HTML.replace('DATAHERE',json.dumps(data,separators=(',',':'))))
