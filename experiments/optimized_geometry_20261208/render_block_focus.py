"""Compare actual token-to-block assignments with dense query weights."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, hsv_to_rgb
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image
from plotly.offline import get_plotlyjs

from export_mesh_channels import SIZE, camera, framed, load_mesh
from pick_attention_queries import world
from render_single_query_maps import FORWARD, LAYER, SLUGS, THRESHOLD


def block_colors(block):
    # Give each block a deterministic color and decorrelate hue from its block index.
    hue = (block * .6180339887498948 + .04) % 1
    saturation = .61 + .27 * ((block * 7) % 11) / 10
    value = .69 + .26 * ((block * 11) % 13) / 12
    return hsv_to_rgb(np.stack((hue, saturation, value), axis=-1))


def region(ax, mesh, px, token):
    ax.imshow(mesh, extent=(0, SIZE, SIZE, 0))
    ax.set(xlim=(45, 377), ylim=(376, 75), aspect="equal")
    ax.axis("off")
    x, y = px[token, :2]
    ax.scatter(x, y, s=132, facecolor="none", edgecolor="white", linewidth=3.1, zorder=8)
    ax.scatter(x, y, s=132, facecolor="none", edgecolor="#15283e", linewidth=1.55, zorder=9)


def interactive(path, vertices, modes, weights, queries):
    payload = json.dumps({
        "xyz": vertices.T.tolist(), "queries": queries,
        "blocks": [b.tolist() for _, b in modes],
        "colors": [[("#%02x%02x%02x" % tuple(rgb)) for rgb in
                    (block_colors(np.arange(int(b.max()) + 1)) * 255).astype(int)] for _, b in modes],
        "weights": [[round(float(w), 7) for w in row] for row in weights],
    }, separators=(",", ":"))
    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>HR 分块与注意力</title>
<style>body{font:16px system-ui;margin:24px;color:#15283e;background:#f8fafc}#fig{height:76vh;min-height:480px}
select{padding:4px;margin:4px 15px 4px 5px}</style>
<h1>分块与注意力</h1>
<p>左图颜色表示分块，右图颜色表示基模的 dense 注意力。黑色标记是 query。两边可同步旋转。</p>
<label>Query<select id="query"></select></label>
<label>左图分块<select id="mode"><option>原分块</option><option>邻居分块</option></select></label>
<p id="caption"></p><div id="fig"></div><script>__PLOTLY__</script>
<script>
const d=__DATA__, q=document.getElementById('query'), m=document.getElementById('mode'), div=document.getElementById('fig');
d.queries.forEach(row=>q.add(new Option(row.label+' · #'+row.token)));
const [x,y,z]=d.xyz;
const camera={eye:{x:1.85,y:.43,z:-.86},up:{x:0,y:1,z:0}};
const scene=(domain)=>({domain:{x:domain},camera,aspectmode:'data',xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false}});
function trace(name, ids, color, size, opacity, text) {
  return {type:'scatter3d',mode:'markers',scene:name,x:ids.map(i=>x[i]),y:ids.map(i=>y[i]),z:ids.map(i=>z[i]),
          text,hovertemplate:'%{text}<extra></extra>',marker:{color,size,opacity}};
}
const all=x.map((_,i)=>i);
function draw(){
  const query=d.queries[q.selectedIndex], w=d.weights[q.selectedIndex], mode=m.selectedIndex;
  const b=d.blocks[mode], own=b[query.token], marked=all.filter(i=>b[i]===own);
  const visible=all.filter(i=>w[i]>=.0008);
  const weight=trace('scene2',visible,visible.map(i=>Math.log10(w[i])),3.6,1,
                     visible.map(i=>'token #'+i+' · '+(w[i]*100).toPrecision(3)+'%'));
  Object.assign(weight.marker,{colorscale:'Plasma',cmin:Math.log10(.0008),cmax:Math.log10(.08),
                               colorbar:{title:'单个 K 的权重',tickvals:[-3,-2,-1.4],ticktext:['0.1%','1%','4%']}});
  document.getElementById('caption').textContent='Query 所在块为 #'+own+'，含全部 dense 权重的 '+
    (100*marked.reduce((sum,i)=>sum+w[i],0)).toFixed(1)+'%。悬停可查看块号或权重。';
  return Plotly.react(div,[
    trace('scene',all,b.map(id=>d.colors[mode][id]),2.4,.75,b.map((id,i)=>'块 #'+id+' · token #'+i)),
    trace('scene',marked,d.colors[mode][own],5,1,marked.map(i=>'自块 #'+own+' · token #'+i)),
    trace('scene2',all,'#bec9d5',1.8,.2,[]),weight,
    ...['scene','scene2'].map(s=>trace(s,[query.token],'#142130',7,1,['Query #'+query.token]))],
    {showlegend:false,uirevision:'rotation',margin:{l:0,r:23,t:0,b:0},
     scene:scene([0,.48]),scene2:scene([.49,.97])},{responsive:true,displaylogo:false});
}
let syncing=false;
draw().then(()=>div.on('plotly_relayout', event=>{
  if(syncing)return;
  const source=['scene','scene2'].find(key=>event[key+'.camera']);
  if(!source)return;
  syncing=true;
  const target=source==='scene'?'scene2':'scene';
  Plotly.relayout(div,{[target+'.camera']:event[source+'.camera']}).finally(()=>{syncing=false});
}));
[q,m].forEach(el=>el.addEventListener('change',draw));
</script>"""
    path.write_text(html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", payload))


def compare(maps, queries, meshes, gray, output):
    center, extent = framed([load_mesh(p) for p in meshes])
    vertices = world(maps["coords"])
    px = (vertices - center) @ camera(115)
    px[:, :2] = px[:, :2] * SIZE / extent + SIZE / 2
    order = px[:, 2].argsort()
    with Image.open(gray) as gallery:
        clay = gallery.crop((22 + SIZE, 46, 22 + 2 * SIZE, 46 + SIZE)).convert("RGB")
        mesh = np.asarray(clay) / 255 * .66 + .34
    modes = (("Original blocks", maps["original_blocks"]), ("3D neighbor blocks", maps["neighbor_blocks"]))
    weights = maps["weights"][list(maps["calls"]).index(FORWARD * 30 + LAYER)].mean(0)
    norm = LogNorm(THRESHOLD, .08, clip=True)
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for slug, query, weight in zip(SLUGS, queries, weights):
        token = query["token"]
        top = weight.argsort()[-32:]
        selected = np.flatnonzero(weight >= THRESHOLD)
        selected = selected[np.argsort(weight[selected])]
        row = {"query": query["label"], "token": token, "top32_dense_mass": float(weight[top].sum())}
        fig = plt.figure(figsize=(13.3, 4.9), facecolor="#f8fafc")
        grid = fig.add_gridspec(1, 3, left=.033, right=.936, bottom=.12, top=.76, wspace=.08)
        axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
        for i, (label, block) in enumerate(modes):
            block_id = block[token]
            own = np.flatnonzero(block == block_id)
            num_blocks = len(np.unique(block[top]))
            own_mass = weight[own].sum()
            row[("original", "neighbor")[i]] = {
                "own_block_id": int(block_id), "own_block_dense_mass": float(own_mass),
                "top32_distinct_blocks": num_blocks, "top32_in_own_block": int((block[top] == block_id).sum()),
            }
            ax = axes[i]
            region(ax, mesh, px, token)
            ax.scatter(*px[order, :2].T, s=2.7, c=block_colors(block[order]), alpha=.78, linewidth=0)
            ax.scatter(*px[own, :2].T, s=16, c=block_colors(block[own]),
                       edgecolors="#172b40", linewidths=.65, zorder=6)
            ax.set_title(f"{label}\nTop 32: {num_blocks} blocks · Own block: {own_mass:.1%} of weight",
                         fontsize=10, color="#213750", pad=8)
        ax = axes[-1]
        region(ax, mesh, px, token)
        ax.scatter(*px[selected, :2].T, s=10 + 39 * norm(weight[selected]), c=weight[selected],
                   cmap="plasma", norm=norm, linewidths=.48, edgecolors="white", alpha=.94)
        ax.set_title(f"Dense attention weights\n{len(selected)} visible keys · {weight[selected].sum():.1%} of weight",
                     fontsize=10, color="#213750", pad=8)
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="plasma"),
                            cax=fig.add_axes([.945, .265, .012, .37]), ticks=[.0008, .002, .01, .04, .08])
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:g}%"))
        cbar.ax.tick_params(labelsize=8)
        cbar.outline.set_visible(False)
        fig.text(.04, .925, query["label"] + " query", fontsize=20, weight="bold", color="#142740")
        fig.text(.04, .87, "RTX 4090 · Forward 10 · Layer 14 · Mean over 12 attention heads", fontsize=10, color="#52667b")
        fig.text(.04, .054, "Ring = query · Block panels use one color per block. Dark outlines mark keys in the query's own block.",
                 color="#52667b", fontsize=10)
        fig.savefig(output / f"{slug}-blocks.png", dpi=155)
        plt.close(fig)
        with Image.open(output / f"{slug}-blocks.png") as rendered:
            rendered.verify()
        rows.append(row)
    (output / "block-focus.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    interactive(output / "block-focus-3d.html", vertices, modes, weights, queries)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("maps", "queries", "gray", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("meshes", nargs=5, type=Path)
    args = ap.parse_args()
    compare(np.load(args.maps), json.loads(args.queries.read_text()), args.meshes, args.gray, args.output)
