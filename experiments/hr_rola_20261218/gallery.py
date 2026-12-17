"""Build RESULTS/index.html from summary.csv and the original RGB three-view sheets."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from PIL import Image

SAMPLES = ("0_img", "1_img", "4_img", "10_img")
MODES = ("sdpa", "da15", *(f"w{i}" for i in range(1, 10)))
ANGLES = (25, 115, 215)
METRICS = ("total_s", "hr_s", "speedup")
ORBIT = tuple(range(5, 360, 10))


def attach_orbit(root, sample, records):
    if not (root / "orbit").is_dir():
        return
    meta = json.loads((root / "orbit" / f"{sample}.json").read_text())
    main = json.loads((root / "views" / f"{sample}.json").read_text())
    if (meta["sample"] != sample or tuple(meta["angles"]) != ORBIT
            or any(meta[k] != main[k] for k in ("center", "extent", "elevation"))
            or set(meta["sheets"]) != set(MODES)):
        raise ValueError(f"{sample} 环视与三视图相机或配置不一致")
    for mode, spec in meta["sheets"].items():
        path = root / "orbit" / f"{sample}-{mode}.webp"
        if (hashlib.sha256(path.read_bytes()).hexdigest() != spec["webp_sha256"]
                or spec["mesh_sha256"] != main["renders"][mode]["mesh_sha256"]):
            raise ValueError(f"{sample}/{mode} 环视与灰模来源不符")
        with Image.open(path) as sheet:
            sheet.load()
            side = meta["side"]
            if sheet.size != (side*6, side*6) or sheet.mode != "RGB" or sheet.format != "WEBP":
                raise ValueError(f"{path} 环视尺寸或格式不符")
            missed = spec.get("subpixel_misses", {})
            if not set(missed)<=set(map(str,ORBIT)) or not all(0<=x<1 for x in missed.values()):
                raise ValueError(f"{path} 亚像素记录无效")
            if "background" in main:
                blank = tuple((c,c) for c in main["background"])
                for idx, angle in enumerate(ORBIT):
                    x,y = (idx%6)*side,(idx//6)*side
                    is_empty = sheet.crop((x,y,x+side,y+side)).getextrema()==blank
                    if is_empty != (str(angle) in missed):
                        raise ValueError(f"{path} {angle}° 的空白状态与光栅化记录不符")
            if missed:
                records[mode]["orbitMisses"] = sorted(map(int,missed))
        records[mode]["orbit"] = "orbit/" + path.name


def read_results(root, step=1):
    timings = {sample: {} for sample in (*SAMPLES, "mean")}
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        for name in ("sample", "mode", *METRICS):
            if (rows.fieldnames or []).count(name) != 1:
                raise ValueError(f"summary.csv 缺少或重复列 {name}")
        for row in rows:
            sample, mode = row["sample"], row["mode"]
            location = f"summary.csv 第 {rows.line_num} 行 ({sample}, {mode})"
            if sample not in timings or mode not in MODES:
                raise ValueError(f"{location} 未知样本或模式")
            if mode in timings[sample]:
                raise ValueError(f"{location} 重复计时")
            if "pair_step" in row and row["pair_step"] != str(step):
                raise ValueError(f"{location} 投影与目录不符")
            values = {}
            for name in METRICS:
                try:
                    value = float(row[name])
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{location} 无效的 {name}") from exc
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{location} 无效的 {name}")
                values[name] = value
            if values["hr_s"] > values["total_s"]:
                raise ValueError(f"{location} 采样耗时超过总耗时")
            timings[sample][mode] = values

    side = None
    for sample, records in timings.items():
        for mode in MODES:
            if mode not in records:
                raise ValueError(f"summary.csv 缺少 {sample} 的 {mode} 计时")
            expected = records["sdpa"]["total_s"] / records[mode]["total_s"]
            if not math.isclose(records[mode]["speedup"], expected, rel_tol=1e-6):
                raise ValueError(f"{sample} {mode} 加速比与 SDPA 耗时不符")
            if sample == "mean":
                for key in ("hr_s", "total_s"):
                    expected = mean(timings[s][mode][key] for s in SAMPLES)
                    if not math.isclose(records[mode][key], expected, rel_tol=1e-6):
                        raise ValueError(f"{mode} {key} 与四图平均不符")
                continue
            source = f"views/{sample}-{mode}.png"
            with Image.open(root / source) as sheet:
                side = side or sheet.height
                if (sheet.format, sheet.mode, sheet.size) != ("PNG", "RGB", (3 * side, side)):
                    raise ValueError(f"{source} 应为 {3 * side}×{side} RGB PNG，"
                                     f"实际为 {sheet.width}×{sheet.height} {sheet.mode} {sheet.format}")
                sheet.load()
            records[mode]["source"] = source
        if sample != "mean":
            camera_path = root / "views" / f"{sample}.json"
            if camera_path.is_file():
                camera = json.loads(camera_path.read_text())
                for mode in MODES:
                    missed = camera["renders"][mode].get("subpixel_misses", {})
                    if missed:
                        records[mode]["viewMisses"] = sorted(map(int,missed))
            attach_orbit(root, sample, records)
    return dict(samples=SAMPLES, modes=MODES, angles=ANGLES, side=side, results=timings)


def build(root, step=1, compare_xyz=False):
    data = read_results(root, step)
    data["step"] = step
    if compare_xyz:
        if step != 1:
            raise ValueError("请从原生截断实验目录合并三轴对照")
        alt = read_results(root / "xyz", 2)
        if alt["side"] != data["side"]:
            raise ValueError("两组图像分辨率不同")
        for sample in SAMPLES:
            paths = [base / "views" / f"{sample}.json" for base in (root, root / "xyz")]
            if any(path.exists() for path in paths):
                first, second = (json.loads(p.read_text()) for p in paths)
                if any(first[k] != second[k] for k in ("center", "extent", "angles", "elevation", "side")):
                    raise ValueError(f"{sample} 两组相机或比例不一致")
            for record in alt["results"][sample].values():
                record["source"] = "xyz/" + record["source"]
                if "orbit" in record:
                    record["orbit"] = "xyz/" + record["orbit"]
        data["xyz"] = alt["results"]
    page = root / "index.html"
    page.write_text(HTML.replace("__DATA__", json.dumps(data, allow_nan=False)), encoding="utf-8")
    return page


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Pixal3D · HR 灰模与耗时对照</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#1b3040;background:#fff;font:15px/1.55 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1440px,95%);margin:22px auto 48px}
h1,h2,p{margin:0}h1{font-size:24px}h2{font-size:18px}p,small{color:#506478;font-size:14px}
a{color:#086560;text-underline-offset:3px}
header,nav,.bar,.group{display:flex;gap:10px 20px;align-items:center;flex-wrap:wrap}
header,.bar{justify-content:space-between}.group{gap:5px}.group b{margin-right:5px}
header{margin-bottom:4px}
nav{margin:14px 0 9px}
button{font:inherit;font-size:14px;color:inherit;cursor:pointer;background:white;border:1px solid #cad5de;border-radius:6px;padding:5px 10px}
button:hover{background:#eff6f6;border-color:#086560}
button[aria-pressed=true]{color:white;background:#09675f;border-color:#09675f}
:focus-visible{outline:3px solid #d98219;outline-offset:2px}
.grid,.strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.grid{margin:12px 0}
article{border:1px solid #d9e2e9;border-radius:9px;overflow:hidden}
article .bar{padding:9px 12px;font-size:16px;gap:4px}
article a{font-size:13px}
.frame{display:block;position:relative;aspect-ratio:1;width:100%;overflow:hidden;border:none;border-radius:0;background:#f3f6f9;padding:0;cursor:zoom-in}
.frame:focus-visible{outline-offset:-3px}
.frame img{position:absolute;display:block;width:300%;top:0;left:0;user-select:none;pointer-events:none}
.magnified .frame{cursor:grab;touch-action:none}
.magnified .frame:active{cursor:grabbing}
#panels.canRotate .frame{cursor:ew-resize;touch-action:pan-y}
#orbit{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:8px 0}
#orbit[hidden]{display:none}
#az{width:min(450px,64vw);accent-color:#09675f}
#azLabel{color:#09675f;min-width:43px;font-weight:700}
.stats{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 14px;padding:9px 12px}
.stats strong{font-size:18px;color:#06635c;margin-left:auto}
.miss{margin:0 12px 10px;color:#854305;font-size:14px}
section{border-top:1px solid #d9e2e9;margin-top:24px;padding-top:16px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;margin-top:10px}
th,td{text-align:right;padding:6px 12px;border-bottom:1px solid #e1e8ee}
th:first-child{text-align:left}
thead th{background:#f3f6f9;color:#485f73;font-weight:500}
thead tr:first-child th[colspan]{text-align:center;font-weight:600}
th:nth-child(2),td:nth-child(5),thead tr:first-child th:last-child,thead tr:last-child th:nth-child(4){border-left:1px solid #d9e2e9}
thead tr:last-child th:first-child{text-align:right;border-left:1px solid #d9e2e9}
thead tr:last-child th:nth-child(2){border-left:none}
tbody button{padding:2px 7px}
tr.active{background:#edf8f6}
#all{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin-top:14px}
.strip{gap:2px;margin-top:4px}
.strip button:hover{outline:2px solid #09675f;outline-offset:-2px}
#overview .bar,#timing .bar{margin-bottom:5px}
@media(max-width:960px){
  #all{grid-template-columns:1fr 1fr}
  .grid{gap:6px}.stats{padding:7px;gap:4px 9px}
  article .bar{font-size:14px;padding:7px}
}
@media(max-width:660px){
  main{margin-top:12px}h1{font-size:20px}
  .grid,#all{grid-template-columns:1fr}
  .grid{gap:15px}nav{gap:8px}
  button{padding:5px 8px}
  .group b{font-size:14px}
  th,td{padding:5px 8px}
}
</style>
</head>
<body>
<main id="compare">
<header><h1>Pixal3D · HR 灰模与耗时对照</h1>
<div class="group"><a href="#timing">全部计时</a>　<a href="#overview">全权重三视图</a></div></header>
<p>同一相机与尺度下的 Shape Decoder 灰模，未补洞、无材质。DA15 为 DraftAttention2 保留 15% 块，BF16 打分，FP16 计算保留块。</p>
<p>免训练全局分支使用 Triton，按每个 token、每个头的稀疏输出 RMS 对齐。稀疏权重固定为 1，α 控制线性分支。1024 级，seed 42。</p>
<div id="selector" class="group" role="group" aria-label="固定投影"><b>固定投影</b></div>
<nav aria-label="灰模选择">
<div id="sample" class="group" role="group" aria-label="样本"><b>样本</b></div>
<div id="angle" class="group" role="group" aria-label="视角"><b>视角</b></div>
<div id="weight" class="group" role="group" aria-label="线性权重"><b>线性权重 α</b></div>
</nav>
<div id="orbit" hidden>
<label for="az"><b>同步环视</b></label><input id="az" type="range" min="5" max="355" step="10" value="215">
<output id="azLabel" for="az"></output>
<small>原始网格每 10° 渲染一次。1× 时可在模型上左右拖动，三个主视角使用高清图。</small>
</div>
<div class="bar">
<div class="group" id="zoom" role="group" aria-label="同步放大"><b>同步放大</b></div>
<p>点图放大，拖动三图同步平移。切换 α 保留局部，按 Esc 复位。</p>
<div class="group" id="scope" role="group" aria-label="计时范围"><b>计时</b></div>
</div>
<div class="grid" id="panels"></div>
<p>总耗时从准备开始到 HR 12 步完成，不含解码和其他阶段。加速比为对应 SDPA 总耗时除以该方法总耗时，四图汇总使用均值相除。</p>
<section id="timing">
<div class="bar"><h2>逐图与四图平均耗时</h2><div class="group"><a id="csv" href="summary.csv">汇总 CSV</a>　<a href="#compare">返回对照</a></div></div>
<p>点选表内权重可切换上方第三列。</p>
<div class="scroll">
<table><thead><tr><th rowspan="2">方法</th><th colspan="3" id="sampleName"></th><th colspan="3">四图平均</th></tr>
<tr><th>总耗时 (s)</th><th>HR (s)</th><th>加速比</th><th>总耗时 (s)</th><th>HR (s)</th><th>加速比</th></tr></thead>
<tbody id="rows"></tbody></table>
</div>
</section>
<section id="overview">
<div class="bar"><h2 id="allTitle"></h2><a href="#compare">返回对照</a></div>
<p>每组从左到右为 25°、115°、215°。点选任一小图可在上方查看对应视角，选择基线时沿用当前 α。</p>
<div id="all"></div>
</section>
<noscript>请在浏览器中启用 JavaScript 以查看本地对照。</noscript>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const {samples, modes, angles} = data;
const params = new URLSearchParams(location.search);
let sample = samples.find(s => s === params.get("sample")) || samples[0];
let angle = angles.indexOf(Number(params.get("angle")));
if(angle < 0) angle = 2;
let az = angles[angle];
let weight = modes.slice(2).find(m => m === params.get("mode")) || modes[2], average = false;
let selector = (data.xyz && params.get("projection")==="xyz") ? 2 : data.step;
let results = selector === 2 && data.xyz ? data.xyz : data.results;
const sampleNames = ["龟背城堡", "塔楼", "半身像", "盔甲"];
let zoom = 1, x = .5, y = .5;
const label = mode => mode === "sdpa" ? "SDPA" : mode === "da15" ? "DA15" : "DA15 + α 0." + mode.slice(1);
const fmt = n => n.toFixed(3);

function choices(id, items, title, select) {
  const buttons = items.map(value => {
    const button = document.createElement("button");
    button.textContent = title(value);
    button.onclick = () => select(value);
    $(id).append(button);
    return button;
  });
  return active => buttons.forEach((button, i) => button.setAttribute("aria-pressed", items[i] === active));
}
const setSelector = choices("selector", data.xyz ? [1,2] : [data.step],
  p => p === 1 ? "前 32 对 · X21 / Y11 / Z0" : "隔对取样 · X11 / Y10 / Z11", p => {
    selector = p; results = p === 2 && data.xyz ? data.xyz : data.results;
    if (!hasOrbit() && !angles.includes(az)) az=angles[2];
    overview(); update();
  });
const setSample = choices("sample", samples, s => sampleNames[samples.indexOf(s)] + " · " + s, s => {
  sample = s; reset(); overview(); update();
});
const setAngle = choices("angle", angles, a => a + "°", a => {
  az = a; reset(); update();
});
const setWeight = choices("weight", modes.slice(2), m => "0." + m.slice(1), m => {
  weight = m; update();
});
const setScope = choices("scope", [false, true], a => a ? "四图平均" : "当前样本", a => {
  average = a; update();
});
const setZoom = choices("zoom", [1, 2, 3, 5], z => z + "×", z => {
  zoom = z; position();
});

function reset() {
  zoom = 1; x = y = .5;
}
function hasOrbit(){return Boolean(results[sample].sdpa.orbit);}
function orbitTo(a){
  if (!hasOrbit()) return;
  az=((a%360)+360)%360;
  update();
}
$("az").oninput=e=>orbitTo(Number(e.target.value));
function position() {
  // x and y are shared center coordinates in one square, independent of the strip offset.
  const clamp = v => Math.min(1 - .5 / zoom, Math.max(.5 / zoom, v));
  x = clamp(x); y = clamp(y);
  setZoom(zoom);
  $("panels").classList.toggle("magnified", zoom > 1);
  $("panels").classList.toggle("canRotate", hasOrbit() && zoom === 1);
  const index=(az-5)/10;
  const column=angle >= 0 ? angle : index%6;
  const row=angle >= 0 ? 0 : Math.floor(index/6);
  document.querySelectorAll("#panels img").forEach(img => {
    img.style.width = (angle >= 0 ? 300 : 600) * zoom + "%";
    img.style.left = 100 * (.5 - (column + x) * zoom) + "%";
    img.style.top = 100 * (.5 - (row + y) * zoom) + "%";
  });
}
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { reset(); position(); }
});

function enableZoom(frame) {
  let drag = null, moved = false;
  frame.onpointerdown = e => {
    moved = false;
    if ((zoom === 1 && !hasOrbit()) || !e.isPrimary || e.button !== 0) return;
    frame.setPointerCapture(e.pointerId);
    drag = {id:e.pointerId, left:e.clientX, top:e.clientY, x, y, az};
  };
  frame.onpointermove = e => {
    if (!drag || drag.id !== e.pointerId) return;
    const dx = e.clientX - drag.left, dy = e.clientY - drag.top;
    if (Math.hypot(dx, dy) < 3 && !moved) return;
    moved = true;
    if (zoom===1) {
      const next=drag.az-10*Math.round(dx/16);
      if ((next+3600)%360!==az) orbitTo(next);
      return;
    }
    x = drag.x - dx / frame.clientWidth / zoom;
    y = drag.y - dy / frame.clientHeight / zoom;
    position();
  };
  frame.onlostpointercapture = () => { drag = null; };
  frame.onclick = e => {
    if (e.detail && moved) return;
    if (e.detail) {
      const rect = frame.getBoundingClientRect();
      x += ((e.clientX - rect.left) / rect.width - .5) / zoom;
      y += ((e.clientY - rect.top) / rect.height - .5) / zoom;
    }
    if (zoom === 1) zoom = 3;
    else if (!e.detail) reset();
    position();
  };
}

const panels = Array.from({length:3}, () => {
  const card = document.createElement("article");
  card.innerHTML = '<div class="bar"><b></b><a target="_blank" rel="noopener">三视原图 ↗</a></div>' +
    '<button class="frame"><img draggable="false"></button><div class="stats"></div>'+
    '<p class="miss" hidden>原网格在该角度的投影面积不足一个像素，未覆盖采样点。此处保留原始尺度。</p>';
  enableZoom(card.querySelector("button"));
  $("panels").append(card);
  return card;
});

function compare(mode) {
  if (mode.startsWith("w")) weight = mode;
  update();
  $("compare").scrollIntoView();
  $("weight").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
}

function overview() {
  $("allTitle").textContent = sample + " · 全权重三视图";
  $("all").replaceChildren();
  for (const mode of modes) {
    const item = document.createElement("div");
    item.innerHTML = "<b>" + label(mode) + '</b><div class="strip"></div>';
    angles.forEach((degrees, i) => {
      const button = document.createElement("button");
      button.className = "frame";
      const img = new Image();
      img.loading = "lazy";
      img.src = results[sample][mode].source;
      img.alt = sample + " " + label(mode) + " " + degrees + "°";
      img.style.left = -100 * i + "%";
      button.append(img);
      button.onclick = () => { az = degrees; reset(); compare(mode); };
      item.lastElementChild.append(button);
    });
    $("all").append(item);
  }
}

function update() {
  angle = angles.indexOf(az);
  $("orbit").hidden = !hasOrbit();
  $("az").value = az;
  $("azLabel").textContent = az + "°";
  setSelector(selector);
  $("csv").href = selector === 2 && data.xyz ? "xyz/summary.csv" : "summary.csv";
  setSample(sample); setAngle(az); setWeight(weight); setScope(average);
  [modes[0], modes[1], weight].forEach((mode, i) => {
    const card = panels[i], img = card.querySelector("img");
    const source = angle >= 0 ? results[sample][mode].source : results[sample][mode].orbit;
    const misses = results[sample][mode][angle>=0 ? 'viewMisses' : 'orbitMisses'] || [];
    card.querySelector('.miss').hidden = !misses.includes(az);
    if (img.getAttribute("src") !== source) img.src = source;
    img.alt = sample + " " + label(mode) + " " + az + "°";
    card.querySelector("b").textContent = label(mode);
    card.querySelector("a").href = results[sample][mode].source;
    const r = results[average ? "mean" : sample][mode];
    card.querySelector(".stats").innerHTML = "<b>总计 " + fmt(r.total_s) + " s</b><small>HR " +
      fmt(r.hr_s) + " s</small><strong>" + fmt(r.speedup) + "×</strong>";
  });
  position();
  $("sampleName").textContent = sample;
  $("rows").replaceChildren();
  for (const mode of modes) {
    const row = $("rows").insertRow();
    row.classList.toggle("active", mode === weight);
    const name = document.createElement("th");
    name.scope = "row";
    if (mode.startsWith("w")) {
      const button = document.createElement("button");
      button.textContent = label(mode);
      button.onclick = () => compare(mode);
      name.append(button);
    } else name.textContent = label(mode);
    row.append(name);
    for (const key of [sample, "mean"]) {
      const r = results[key][mode];
      for (const text of [fmt(r.total_s), fmt(r.hr_s), fmt(r.speedup) + "×"]) {
        row.insertCell().textContent = text;
      }
    }
  }
}
overview();
update();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, metavar="RESULTS")
    parser.add_argument("--step", type=int, choices=(1,2), default=1)
    parser.add_argument("--compare-xyz", action="store_true")
    try:
        args = parser.parse_args()
        print(build(args.results, args.step, args.compare_xyz))
    except (ValueError, OSError) as error:
        parser.error(str(error))
