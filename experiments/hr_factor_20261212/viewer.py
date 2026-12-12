"""Build a standalone matched-view inspector using only measurements and raw renders."""
import base64
import json
import sys
from pathlib import Path

PAGE="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HR 灰模对照 · 打分与路由</title><link rel="icon" href="data:,"><style>
:root{font-family:system-ui,-apple-system,"PingFang SC",sans-serif;color:#142d41;background:#f6f8fb}
body{margin:0 auto;max-width:1450px;padding:24px 3.2vw 48px}h1{margin:6px 0 10px;font-size:clamp(23px,2.3vw,34px);letter-spacing:-.02em}p{font-size:14px;line-height:1.7;margin:8px 0;color:#425c70}
small{color:#146a68;font-weight:650;letter-spacing:.08em}nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap;border-top:1px solid #d6e2eb;margin-top:18px;padding:14px 0}
button,select{cursor:pointer;font:inherit;background:white;color:#153649;padding:8px 11px;border:1px solid #c8d5df;border-radius:7px}
button:hover{border-color:#217779}button[aria-pressed=true]{background:#105e61;color:white;border-color:#105e61}
nav label,nav button,nav select{font-size:14px}#angles,#presets{display:flex;gap:5px;flex-wrap:wrap}#presets{margin-bottom:16px}#presets button{font-size:13px}
main{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}article{border:1px solid #d6e0e8;border-radius:12px;overflow:hidden;background:white}
h2{padding:15px 12px 3px;font-size:15px;margin:0}article select{padding:4px 7px;border:0;font-size:15px;font-weight:650;max-width:100%}
.tag{margin:0 17px 12px;font-size:13px;min-height:21px;color:#4b6171}.photo{aspect-ratio:1;background:#f3f6f9;cursor:zoom-in;overflow:hidden;touch-action:manipulation}
canvas{width:100%;display:block}.photo.zoom{cursor:zoom-out}footer{padding:12px 16px;display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline;font-size:13px;color:#536979}
strong{font-size:22px;color:#103e50;font-variant-numeric:tabular-nums}details{font-size:14px;background:#fff;border:1px solid #d6e0e8;border-radius:8px;padding:14px;margin-top:16px}
summary{cursor:pointer;font-weight:600}.detail{width:100%;margin-top:12px;border-radius:6px}#note{color:#285d61;font-size:14px;font-weight:500}
@media(max-width:800px){body{padding:12px}main{grid-template-columns:1fr}article{max-width:500px;margin:auto}nav{gap:7px}}
</style>
<small>PIXAL3D &nbsp; / &nbsp; HR SELF-ATTENTION &nbsp; / &nbsp; SEED 42</small>
<h1>换掉打分，还是换掉配额？</h1>
<p>同一样本、同一相机、同一尺度，直接渲染未补洞的 Shape Decoder 网格。主对照保留一半块对，已选块全部用 FP16 计算。</p>
<nav><label>样本 <select id="subject"></select></label><div id="angles"></div>
<button id="reset">重置放大</button><span id="note">点任一灰模，同步放大三列。再次点击复原。</span></nav>
<div id="presets"></div><main></main>
<p id="explain"></p>
<details open><summary>原配置最大漏底处 · 同位置网格重新渲染</summary>
<p>从左到右依次为 SDPA、原配置、只均分配额、优先保自块、原配额换打分、真值打分全局排序。数字表示该区域回到参考深度 ±4 格的射线数。</p>
<img id="detail" class="detail" alt="灰模最大缺口局部对照"></details>
<details><summary>怎么看这些数字</summary><p>漏底率只统计该视角中 SDPA 内部、距离背景超过 5 像素，实验模型没有任何表面命中的射线。深度偏差大于 4 格的比例也包含漏底。射线数会重复观察同一片几何。真实 token 打分需要完整 QK，作为诊断对照，不代表加速结果。</p>
<p>原配额逐次记录原始稀疏轨迹中每个时间步、条件分支、层、头和查询块保留多少个键块。换打分时严格复用这一数量。均分配额把相同总数分到各行，差最多 1 个块。表中的全局排序则为当前打分重新分配额度。</p></details>
<script>
const data=DATA, pics=PICS, crops=CROPS;
const modes={
 nmin:['补 15 个空行','原始行序 · 第 11 步第 0 层 · 总预算不变'],
 ntt:['原始序列换打分','原行序 · 逐 token 权重求和 · 全局排序'],tbf:['真值转 BF16','真值分数转 BF16 · 原行配额'],flog:['池化后 FP32','FP32 计算池化 logits · 对数域全局排序'],
 sdpa:['SDPA','全量参考'],bg:['原配置','BF16 池化 · 头内全局排序'],bu:['只改配额','BF16 池化 · 行间均分'],
 tg:['原配额换打分','逐 token 注意力权重求和 · 原行配额'],tu:['均分配额换打分','逐 token 注意力权重求和 · 行间均分'],tt:['全局排序换打分','逐 token 注意力权重求和 · 头内全局排序'],
 self:['优先保自块','BF16 池化 · 自块优先再全局排序'],log:['对数域打分','BF16 池化 logits · 对数域排序'],full:['所有块都保留','原稀疏算子 · FP16 全算'],
 lg:['原配额对数域','对数域排序 · 原轨迹行配额'],safe:['同行保自块','BF16 池化 · 原轨迹行配额'],tsafe:['真值同行保自块','真实 token 质量 · 原轨迹行配额'],
 native:['原始序列分块','按行序连续分块 · BF16 池化'],tt75:['真值保留 75%','逐 token 注意力权重求和 · 全局排序'],bg75:['池化保留 75%','BF16 池化 · 全局排序']};
for(const k of ['bg','bu','tg','tu'])modes['e_'+k]=['前九步 · '+modes[k][0],'最后三步均改用 SDPA'];
const presets=[
['固定原配额','bg','tg','每一行保留块数不变，观察排序的作用。'],
['固定池化打分','bg','bu','使用相同的打分公式，把每个头的总配额改为行间均分。'],
['固定均分配额','bu','tu','各行使用同一组均分配额，比较两种打分。'],
['固定全局路由','bg','tt','两组都在头内全局排序，打分改变后逐行配额随之改变。'],
['保自块与换打分','self','tg','自块保留可减少部分碎面。注意缺口中命中的表面是否处于正确深度。'],
['全保留检查','bg','full','保留全部块以排查排列、逆置换和 FP16 执行路径。'],
['隔离前九步','e_bg','e_tg','只在前九步改变打分，末三步均用全量 SDPA。'],
['原始序列分块','native','ntt','使用移植接口的默认序列分块，保持全局排序，比较打分方式。'],
['打分精度','bg','flog','保持原始池化描述符，改用 FP32 计算 logits 和对数域排序。'],
['真值分数转 BF16','tg','tbf','两组都使用原行配额，检查真值块分数转成 BF16 后是否丧失效果。']];
const q=s=>document.querySelector(s), sub=q('#subject'),grid=q('main');
let view=2, group=0, zoom=1, cx=.5,cy=.5;
const text=(tag,v)=>{let el=document.createElement(tag);el.textContent=v;return el};
const option=(val,v)=>{let opt=text('option',v);opt.value=val;return opt};
for(const s of data.order)sub.append(option(s,s));
const fmt=x=>(x*100).toFixed(4)+'%';
function paint(){
 document.querySelectorAll('canvas').forEach(c=>{
 const ctx=c.getContext('2d'),im=c.pic;
 if(!im.naturalWidth)return;
 const side=420/zoom, x=Math.min(420-side,Math.max(0,cx*420-side/2)), y=Math.min(420-side,Math.max(0,cy*420-side/2));
 ctx.drawImage(im,420*view+x,y,side,side,0,0,c.width,c.height);
 c.parentElement.classList.toggle('zoom',zoom>1)
 });
}
function reset(){cx=cy=.5;zoom=1;paint()}
function panel(id,method){
 const s=sub.value, a=data.samples[s].geo[method],p=grid.children[id];
 p.replaceChildren();
 const sel=document.createElement('select'); sel.ariaLabel='选择第 '+(id+1)+' 列对照';
 for(const [k,v] of Object.entries(modes))if(data.samples[s].geo[k])sel.append(option(k,v[0]));
 sel.value=method;
 sel.onchange=()=>{group=-1;panel(id,sel.value);buttons();q('#explain').textContent='自定义对照。三列使用同一视角与放大位置。'};
 const h=text('h2','');h.append(sel);p.append(h);let tag=text('div',modes[method][1]);tag.className='tag';p.append(tag);
 const canvas=document.createElement('canvas'),im=new Image();canvas.width=canvas.height=720;canvas.pic=im;
 let wrap=text('div','');wrap.className='photo';p.append(wrap);wrap.append(canvas);
 wrap.onclick=e=>{if(zoom>1)return reset();const r=canvas.getBoundingClientRect();cx=(e.clientX-r.left)/r.width;cy=(e.clientY-r.top)/r.height;zoom=3;paint()};
 im.onload=paint;im.src=pics[s][method];
 const f=text('footer','当前视角漏底');f.append(text('strong',fmt(a.rates[view])),text('span','三视角平均 '+fmt(a.rate)));p.append(f);
}
function buttons(){
 q('#presets').replaceChildren();
 presets.forEach((a,i)=>{
 if(!data.samples[sub.value].geo[a[1]]||!data.samples[sub.value].geo[a[2]])return;
 let b=text('button',a[0]);b.setAttribute('aria-pressed',i===group);b.onclick=()=>{group=i;load()};q('#presets').append(b)
 });
 q('#angles').replaceChildren();
 [25,115,215].forEach((angle,i)=>{let b=text('button',angle+'°');b.setAttribute('aria-pressed',view===i);b.onclick=()=>{view=i;reset();load()};q('#angles').append(b)});
}
function load(){
 const s=sub.value;
 if(group<0){const methods=[...document.querySelectorAll('article select')].map(n=>n.value);methods.forEach((m,i)=>panel(i,m));buttons();return}
 if(!data.samples[s].geo[presets[group][1]]||!data.samples[s].geo[presets[group][2]])group=0;
 buttons(); const row=presets[group];['sdpa',row[1],row[2]].forEach((m,i)=>panel(i,m));
 q('#explain').textContent=row[3];q('#detail').src=crops[s];q('#detail').parentElement.hidden=!crops[s];
}
for(let i=0;i<3;i++)grid.append(document.createElement('article'));
sub.onchange=()=>{if(group<0)group=0;reset();load()};q('#reset').onclick=reset;load();
</script></html>"""

def build(root):
    j=json.loads((root/'summary.json').read_text())
    j['order']=[s for s in j['order'] if {'sdpa','bg','tg'}<=set(j['samples'][s]['geo'])]
    def uri(path):
        return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    pics={}
    crops={}
    for s in j['order']:
        pics[s]={}
        for m in j['samples'][s]['geo']:
            pics[s][m]=uri(root/'show'/f'{s}-{m}.png')
        path=root/'show'/f'{s}-detail.png'
        if path.exists():
            crops[s]=uri(path)
    html=PAGE.replace('DATA',json.dumps(j),1).replace('PICS',json.dumps(pics),1)
    marker='crops=CROPS;'
    html=html.replace(marker,'crops='+json.dumps(crops)+';',1)
    (root/'compare.html').write_text(html)

if __name__=='__main__':
    build(Path(sys.argv[1]))
