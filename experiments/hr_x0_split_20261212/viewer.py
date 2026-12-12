"""Build a standalone HR x0 comparison from metrics.json and the original PNG strips."""

import argparse
import base64
import json
import math
from pathlib import Path
import struct


def build(directory):
    raw = (directory / "metrics.json").read_text(encoding="utf-8")
    steps = json.loads(raw)["steps"]
    if [row["step"] for row in steps] != list(range(1, 13)):
        raise ValueError("Expected HR steps 1–12 in order")
    strips = {}
    for row in steps:
        if not math.isfinite(row["t"]):
            raise ValueError(f"Invalid t at step {row['step']}")
        for mode in ("dd", "ss", "sd", "ds", "mix"):
            key = f"{mode}-{row['step']:02d}"
            m = row[mode]
            if not (math.isfinite(m["mse"]) and m["mse"] >= 0
                    and len(m["gaps"]) == 3 and all(0 <= gap <= 1 for gap in m["gaps"])
                    and m["rays"] in range(7)):
                raise ValueError(f"Invalid measurement in {key}")
            png = (directory / "panels" / (key + ".png")).read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", png[16:24]) != (1260, 420):
                raise ValueError(f"Expected 1260 × 420 PNG for {key}")
            strips[key] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    page = PAGE.replace("__STRIPS__", json.dumps(strips)).replace("__DATA__", raw.replace("<", r"\u003c"))
    output = directory / "compare.html"
    output.write_text(page, encoding="utf-8")
    print(output)


PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8">
<link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>龟背城堡 · HR 逐步灰模对比</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f5f2;color:#1d3035;font:15px/1.6 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1110px,96%);margin:24px auto 48px}
header,.bar,.row,figcaption,.legend{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{margin:0 0 16px}h1,h2,p,figure{margin:0}h1{font-size:clamp(22px,3vw,30px);line-height:1.4}h2{font-size:17px}
small,.note,.legend,summary{font-size:14px;color:#53676d}
.tag{font:600 13px/1.8 ui-monospace,monospace;letter-spacing:1px;color:#097569}
.box{border:1px solid #dbe1dc;border-radius:14px;background:white;padding:16px 20px;margin-bottom:14px}
button,select,.link{font:inherit;font-size:14px;cursor:pointer;color:#294248;background:white;border:1px solid #cdd8d5;border-radius:7px;padding:6px 12px;text-decoration:none}
button:hover,select:hover,.link:hover{border-color:#0b796d}
button[aria-pressed=true]{color:#fff;border-color:#0b6e63;background:#0b6e63}
button:disabled{opacity:.35;cursor:default}
select{max-width:100%;font-weight:600}
.group{display:flex;gap:5px;flex-wrap:wrap;align-items:center}
#description{margin:10px 0 12px;font-size:14px;color:#40585c;line-height:1.5}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
figcaption{padding:7px 10px;font-size:14px;background:#f0f3f4;border-radius:9px 9px 0 0}
figure+figure figcaption{background:#def2ed;color:#065c54}
.crop{overflow:hidden;aspect-ratio:1;max-width:100%;border-radius:0 0 8px 8px;cursor:zoom-in;position:relative;background:#f5f6f6}
.crop img{width:300%;display:block;position:relative;max-width:none;user-select:none;pointer-events:none}
.pair.all .crop{aspect-ratio:3;cursor:default}
.pair.all img{width:100%}
.pair.zoom .crop{cursor:zoom-out}
.pair.zoom img{transform:scale(2.5)}
.step{font-weight:650;font-size:17px;min-width:97px;text-align:center}
.rail{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:14px;padding-top:14px}
.slider{min-width:0}
input{display:block;width:calc(91.666667% + 16px);margin:0 auto;accent-color:#097569;cursor:pointer}
#ticks{display:grid;grid-template-columns:repeat(12,1fr);margin-top:4px}
#ticks button{margin:auto;padding:0;line-height:26px;width:min(100%,34px);border-color:transparent}
.foot{margin-top:8px}
.legend{justify-content:flex-start;gap:20px;margin:12px 0 0}
.key{display:inline-block;vertical-align:middle;width:22px;border-top:3px solid #097569;margin-right:6px}
.base{border-color:#758291;border-top-style:dashed}
#chart{display:block;width:100%;height:194px;cursor:pointer;touch-action:pan-y}
#chart text{font:12px system-ui,sans-serif;fill:#56676c}
.readout{font-size:16px;color:#006c5c;font-weight:650;margin-left:auto}
.text{font-size:14px;color:#41555a}.text p{margin:6px 0}
summary{cursor:pointer;font-weight:600}
details{border-top:1px solid #e0e5e3;padding-top:10px;margin-top:12px}
@media(max-width:760px){main{margin-top:14px}.box{padding:12px}.pair{gap:5px}figcaption{font-size:12px;padding:6px;gap:3px}.rail{gap:6px}.rail>button{padding:6px}#ticks button{font-size:12px}.legend{gap:8px}.readout{width:100%}.pair.all{grid-template-columns:1fr}.tag{font-size:12px}button,select,.link{padding:6px 8px}.note{font-size:13px}}
</style>
<main>
<header>
  <div><div class="tag">PIXAL3D · HR SHAPE &nbsp; / &nbsp; SEED 42</div>
  <h1>龟背城堡 · 12 步灰模对比</h1></div>
  <p class="note">每步用当前速度直接预测 x₀，交给 Shape Decoder 解码。<br>同视角、同尺度，无材质，未补洞。</p>
</header>
<section class="box">
  <div class="bar">
    <select id="mode" aria-label="右侧对照条件">
      <option value="ss">主配置 · 全程稀疏，未量化</option>
      <optgroup label="仅替换当前步的速度">
        <option value="sd">稀疏历史 ＋ 当前 SDPA</option>
        <option value="ds">SDPA 历史 ＋ 当前稀疏</option>
      </optgroup>
      <option value="mix">独立轨迹 · INT8 / FP8 混合执行</option>
    </select>
    <div class="group" id="angles" aria-label="视角">
       <button>25°</button><button>115°</button><button>215°</button><button>三视角</button>
    </div>
  </div>
  <p id="description"></p>
  <div class="pair" id="pair">
    <figure><figcaption><strong>全程 SDPA</strong><span id="leftStep"></span></figcaption>
      <div class="crop"><img draggable="false" id="left" alt="同一步全程 SDPA 灰模"></div></figure>
    <figure><figcaption><strong id="name"></strong><span id="rightStep"></span></figcaption>
      <div class="crop"><img draggable="false" id="right" alt="同一步对照灰模"></div></figure>
  </div>
  <div class="rail">
    <button id="prev" aria-label="上一步">←</button>
    <div class="slider"><input type="range" id="step" aria-label="HR 去噪步" min="1" max="12" value="1"><div id="ticks"></div></div>
    <button id="next" aria-label="下一步">→</button>
  </div>
  <div class="row foot"><div class="group"><span class="step" id="current" aria-live="polite"></span><small id="time"></small></div>
    <span class="note" id="hint"></span></div>
</section>
<section class="box">
  <div class="bar"><h2 id="title"></h2><div id="metrics" class="group">
    <button>x₀ MSE</button><button>新增漏底率</button><button>固定射线漏底</button>
  </div></div>
  <div class="legend"><span><i class="key"></i><span id="legendName"></span></span><span><i class="key base"></i>全程 SDPA</span><span class="readout" id="value"></span></div>
  <svg id="chart" role="img" aria-label="随 HR 去噪步变化的实测值"></svg>
  <div class="text">
    <p id="explain"></p>
    <p>漏底可能来自轮廓偏移，也可能来自内部缺面。破洞位置和可见程度请对照上方灰模判断。</p>
    <details><summary>实验条件与读图方法</summary>
      <p>主配置使用 64 个邻近 token 分块，跳过 50% 的块。BF16 打分，保留块以 FP16 执行。关闭量化、模式复用、补偿和自块保护。</p>
      <p>右侧默认显示未干预的完整稀疏轨迹。两种单步诊断沿用各自的历史状态，只替换当步速度预测 x₀，不将替换结果传到后续步。混合执行使用 INT8 / FP8，单独推演整条轨迹。除所述变化外，其他条件相同。</p>
      <p>横轴为 HR 去噪步序号。MSE 比较潜变量，新增漏底率比较投影视图，固定射线只追踪六处位置。三者衡量不同现象，不能互相替代。单样本结果仅用于诊断。</p>
    </details>
  </div>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script id="strips" type="application/json">__STRIPS__</script>
<script>
'use strict';
const $=id=>document.getElementById(id), rows=JSON.parse($('data').textContent).steps,
      strips=JSON.parse($('strips').textContent), angles=['25°','115°','215°','三视角均值'];
const modes={
  ss:['全程稀疏','未干预的 12 步稀疏轨迹。邻近 64 个 token 分块，跳块 50%，BF16 打分，保留块 FP16 执行。关闭量化、复用、补偿和自块保护。'],
  sd:['稀疏历史 ＋ 当前 SDPA','保留稀疏轨迹走到本步的状态，用 SDPA 计算当前速度。与左图对照，观察历史状态差异的影响。'],
  ds:['SDPA 历史 ＋ 当前稀疏','从与左图相同的 SDPA 状态出发，只把当前速度换成主配置的稀疏计算，观察当步影响。'],
  mix:['INT8 / FP8 混合执行','沿用主配置的分块、跳块和打分设置，用 INT8 / FP8 混合执行，独立运行整条轨迹。']
};
let index=0,angle=1,metric=0,mode='ss',focus=null;
const pad=n=>String(n).padStart(2,'0');
function group(id,callback){
  [...$(id).children].forEach((b,i)=>b.onclick=()=>callback(i));
}
function highlight(id,selected){
  [...$(id).children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===selected)));
}
function zoom(){
  $('pair').classList.toggle('zoom',!!focus);
  document.querySelectorAll('.crop img').forEach(img=>{
    img.style.transformOrigin=focus?((angle+focus[0])*100/3)+'% '+focus[1]*100+'%':'';
  });
}
document.querySelectorAll('.crop').forEach(crop=>crop.onclick=e=>{
  if(angle===3)return;
  const rect=crop.getBoundingClientRect();
  focus=focus?null:[(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height];
  zoom();
});
function render(){
  const row=rows[index], step=pad(row.step),all=angle===3;
  $('step').value=row.step;
  $('prev').disabled=index===0;
  $('next').disabled=index===11;
  $('current').textContent='第 '+step+' / 12 步';
  $('time').textContent='t = '+Number(row.t.toPrecision(6));
  $('leftStep').textContent=$('rightStep').textContent=step+' / 12';
  $('name').textContent=$('legendName').textContent=modes[mode][0];
  $('description').textContent=modes[mode][1];
  $('pair').classList.toggle('all',all);
  $('hint').textContent=all?'从左到右为 25°、115°、215° · ← → 切步':'← → 切步 · 点击任一图同步放大局部，再点还原';
  for(const [id,key] of [['left','dd'],['right',mode]]){
    const img=$(id), src=key+'-'+step;
    if(img.dataset.src!==src){img.src=strips[src];img.dataset.src=src;}
    img.style.left=all?'0':(-100*angle)+'%';
  }
  highlight('angles',angle);highlight('metrics',metric);highlight('ticks',index);
  zoom();chart();
}
function measure(m){
  return [m.mse,100*(angle===3?m.gaps.reduce((a,b)=>a+b,0)/3:m.gaps[angle]),m.rays][metric];
}
function fmt(n,axis=false){
  if(!n)return '0';
  if(metric===2)return String(n);
  return n<0.001?n.toExponential(axis?1:4):String(Number(n.toPrecision(axis?3:5)));
}
function geometry(){
  const w=$('chart').clientWidth;
  return {w,x:i=>66+(w-86)*i/11};
}
function chart(){
  const {w,x}=geometry(),series=k=>rows.map(r=>measure(r[k])),ref=series('dd'),cur=series(mode);
  const top=metric===2?6:Math.max(...cur,...ref),unit=['','%',' 条'][metric];
  const y=v=>top?158-v/top*142:158;
  $('title').textContent=['x₀ 均方误差 · 潜变量单位²','新增漏底率 (%) · '+angles[angle],'固定射线漏底数 (条) · 共 6 条'][metric];
  $('explain').textContent=[
    '每步预测的 x₀ 与同一步 SDPA 预测的逐元素均方误差。切换视角不改变该值。',
    '以同一步 SDPA 距背景超过 5 像素的内部区域为准，计算对照在该区域中露出背景的像素占比。三视角时取各视角比例的等权平均。',
    '在同一组六条固定射线中，统计未击中网格的条数。它只反映这六处的情况，切换视角不改变计数。'
  ][metric];
  $('value').textContent='第 '+(index+1)+' 步　'+fmt(cur[index])+unit+'　·　SDPA '+fmt(ref[index])+unit;
  const count=metric===2?3:4;
  let svg='';
  for(let j=0;j<=(top?count:0);j++){
    const v=j*top/count,h=y(v);
    svg+='<path d="M66 '+h+' H'+(w-20)+'" stroke="#dee5e2"/><text text-anchor="end" x="58" y="'+(h+4)+'">'+fmt(v,true)+'</text>';
  }
  svg+='<path d="M'+x(index)+' 8 V160" stroke="#70afa7" stroke-width="2"/>';
  for(let i=0;i<12;i++)svg+='<text text-anchor="middle" x="'+x(i)+'" y="182">'+(i+1)+'</text>';
  for(const [values,color,base] of [[ref,'#758291',true],[cur,'#097569',false]]){
    const points=values.map((v,i)=>x(i)+','+y(v)).join(' ');
    svg+='<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="2.5" '+(base?'stroke-dasharray="5 5"':'')+'/>';
    values.forEach((v,i)=>{
      svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+((i===index?6:3)+(base?1:0))+'" fill="'+color+'" stroke="white"><title>第 '+(i+1)+' 步 · '+(base?'SDPA':modes[mode][0])+' '+fmt(v)+unit+'</title></circle>';
    });
  }
  $('chart').innerHTML=svg;
}
function go(i){index=Math.max(0,Math.min(11,i));render();}
rows.forEach(r=>{const b=document.createElement('button');b.textContent=r.step;$('ticks').append(b);});
group('ticks',go);
group('angles',i=>{angle=i;focus=null;render();});
group('metrics',i=>{metric=i;render();});
$('mode').onchange=e=>{mode=e.target.value;render();};
$('step').oninput=e=>go(+e.target.value-1);
$('prev').onclick=()=>go(index-1);
$('next').onclick=()=>go(index+1);
$('chart').onclick=e=>go(Math.round(11*(e.clientX-$('chart').getBoundingClientRect().left-66)/(geometry().w-86)));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){focus=null;zoom();}
  if(e.target.matches('select,input')||e.altKey||e.ctrlKey||e.metaKey)return;
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();go(index+(e.key==='ArrowLeft'?-1:1));}
});
window.addEventListener('resize',chart);
$('mode').value=mode;
render();
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
