"""Render measured per-token attention and spatial routing errors."""
import argparse
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
from PIL import Image
from plotly.offline import get_plotlyjs
from scipy.stats import spearmanr

from export_mesh_channels import camera
from pick_attention_queries import world


def draw(ax, view, values, norm, cmap, *, mark=None):
    order = np.argsort(view[:, 2])
    ax.scatter(view[order, 0], -view[order, 1], s=1.2, c="#b8c3ce",
               alpha=.24, linewidths=0)
    active = order[values[order] > 0]
    active = active[np.argsort(values[active])]
    ax.scatter(view[active, 0], -view[active, 1], s=2.1, c=values[active], cmap=cmap,
               norm=norm, linewidths=0)
    if mark is not None:
        x, y, _ = view[mark]
        ax.scatter(x, -y, s=95, marker="+", color="white", linewidths=2.8, zorder=8)
        ax.scatter(x, -y, s=87, marker="+", color="#10cfdf", linewidths=1.7, zorder=9)
    ax.set(xlim=(view[:, 0].min() - .035, view[:, 0].max() + .035),
           ylim=(-view[:, 1].max() - .035, -view[:, 1].min() + .035), aspect="equal")
    ax.axis("off")


def colorbar(fig, axes, norm, cmap, label):
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=.68,
                 fraction=.035, pad=.018, label=label)


def plot_weights(path, view, queries, weights, kept):
    cmap = "inferno"
    norm = LogNorm(1e-5, .15)
    fig, ax = plt.subplots(4, 3, figsize=(11.3, 12.4), layout="constrained")
    cols = ("Dense SDPA weights", "Weight skipped · original", "Weight skipped · neighbors")
    for row, query in enumerate(queries):
        p = weights[row]
        distributions = (p.mean(0), *(np.mean(p * ~mask[row], axis=0) for mask in kept))
        for col, data in enumerate(distributions):
            draw(ax[row, col], view, np.where(data >= norm.vmin, data, 0), norm, cmap, mark=query["token"])
            title = cols[col] + "\n" if row == 0 else ""
            value = f" · {data.sum():.1%} of dense mass" if col else ""
            ax[row, col].set_title(f"{title}{query['label']}{value}", fontsize=10)
    fig.suptitle("Query-to-voxel attention | RTX 4090 | first forward, layer 0\n"
                 "Mean over heads · cyan + marks the query · shared logarithmic color scale", fontsize=14)
    colorbar(fig, ax, norm, cmap, "Attention weight per key (fraction)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_diagnostics(path, view, latent, query_metrics, energy):
    fig, ax = plt.subplots(3, 2, figsize=(8.5, 9.2), layout="constrained")
    names = ("Original blocks", "3D neighbor blocks")
    rows = (
        (latent, Normalize(0, np.percentile(latent, 98)), "magma", "Final HR latent MSE per voxel"),
        (query_metrics[:, 1], Normalize(0, .35), "viridis", "Own-block skip rate"),
        (query_metrics[:, 2] / energy.mean(), Normalize(0, .8), "inferno", "FP32 route error / dense energy"),
    )
    for row, (values, norm, cmap, label) in enumerate(rows):
        for col in range(2):
            draw(ax[row, col], view, values[col], norm, cmap)
            ax[row, col].set_title(names[col] if row == 0 else "", fontsize=11)
        colorbar(fig, ax[row], norm, cmap, label)
    fig.suptitle("Where the errors concentrate | 0_img\n"
                 "Side view · routing diagnostics average three layer-0 snapshots", fontsize=13)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_masks(path, view, query, h, weights, kept, blocks):
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.7), layout="constrained")
    for row, label in enumerate(("Original blocks", "3D neighbor blocks")):
        assigned = blocks[row] == blocks[row][query["token"]]
        selected = kept[row].astype(bool)
        palette = np.where(assigned, 2., np.where(selected, 1., 0.))
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#c8d3dd", "#4979a8", "#eb6a2e"])
        draw(ax[row, 0], view, palette + 1, Normalize(1, 3), cmap, mark=query["token"])
        note = "own K block kept" if selected[query["token"]] else "own K block skipped"
        ax[row, 0].set_title(f"{label} · {note}", fontsize=10)
        p = np.where((~selected) & (weights >= 1e-5), weights, 0)
        draw(ax[row, 1], view, p, LogNorm(1e-5, .5), "inferno", mark=query["token"])
        ax[row, 1].set_title(f"Dense weight skipped · {(weights * ~selected).sum():.1%}", fontsize=10)
    fig.suptitle(f"{query['label']} query · forward 0, layer 0, head {h}\n"
                 "Left: selected K in blue, query's own block in orange. Right: skipped dense weight.", fontsize=12)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_own_block(path, view, queries, weights, kept, blocks):
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#c8d3dd", "#487aa8", "#ec7437"])
    fig, axes = plt.subplots(4, 2, figsize=(8.0, 11.7), layout="constrained")
    for j, query in enumerate(queries):
        token = query["token"]
        for i, title in enumerate(("Original blocks", "3D neighbor blocks")):
            selected = kept[i, j]
            own = blocks[i] == blocks[i][token]
            palette = 1 + np.where(own, 2, np.where(selected, 1, 0))
            draw(axes[j, i], view, palette, Normalize(1, 3), cmap, mark=token)
            lost = (weights[j] * ~selected).sum()
            verdict = "own block skipped" if not selected[token] else "own block kept"
            prefix = title + "\n" if j == 0 else ""
            axes[j, i].set_title(f"{prefix}{query['label']} · {verdict}\n{lost:.1%} dense weight skipped", fontsize=9)
    fig.suptitle("Forward 20 · layer 0 · attention head 5 (zero-based)\n"
                 "Blue: selected keys · gray: skipped · orange: query's own block", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_interactive(path, vertices, queries, calls, weights, kept):
    dense = weights.mean(2)
    dropped = (weights[:, None] * ~kept).mean(3)
    def encode(values):
        return base64.b64encode(np.rint(values * 10_000_000).astype("<u4").tobytes()).decode()

    payload = json.dumps({
        "xyz": np.round(vertices, 5).T.tolist(), "queries": queries, "calls": calls.tolist(),
        "dense": encode(dense), "dropped": encode(dropped),
    }, separators=(",", ":"))
    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>HR 注意力热力图</title>
    <style>
    body{margin:24px;font:16px system-ui;color:#17253b;background:#f5f7fb} h1{margin-bottom:8px}
    #plot{height:min(75vh,800px);min-height:460px;background:#fff} select{margin:8px 15px 8px 4px;padding:5px}
    </style></head><body><h1>龟背城堡 · HR 注意力</h1>
    <p>拖动旋转，悬停查看体素权重。青色标记是 query。权重对所有 head 取均值。</p>
    <label>Query <select id="query"></select></label><label>Forward / layer <select id="frame"></select></label>
    <label>显示 <select id="mode"><option>Dense 权重</option><option>原分块跳过的权重</option><option>邻居分块跳过的权重</option></select></label>
    <p id="caption"></p><div id="plot"></div><script>__PLOTLY__</script>
    <script>const d=__DATA__; const q=document.getElementById('query'), f=document.getElementById('frame'), m=document.getElementById('mode');
    d.queries.forEach(x=>q.add(new Option(x.label+' · #'+x.token)));
    d.calls.forEach(x=>f.add(new Option(Math.floor(x/30)+' / '+x%30)));
    const [x,y,z]=d.xyz, n=x.length, queries=d.queries.length;
    function decode(value){
      const bytes=Uint8Array.from(atob(value), c=>c.charCodeAt(0));
      return new Uint32Array(bytes.buffer);
    }
    const dense=decode(d.dense), dropped=decode(d.dropped);
    let sceneCamera={eye:{x:1.85,y:0.43,z:-.86},up:{x:0,y:1,z:0}};
    function redraw(){
      const i=q.selectedIndex, j=f.selectedIndex, mode=m.selectedIndex, token=d.queries[i].token;
      const start=n*(mode===0?j*queries+i:(j*2+mode-1)*queries+i);
      const w=Array.from((mode===0?dense:dropped).subarray(start,start+n), v=>v/10000000);
      const s=w.reduce((a,b)=>a+b,0);
      document.getElementById('caption').textContent='此图显示的权重总量为 dense 注意力的 '+(s*100).toFixed(1)+'%。低于 0.001% 的键显示为灰色。';
      const highlight=w.map((v,k)=>v>=.00001?k:-1).filter(k=>k>=0);
      const colors=highlight.map(k=>Math.log10(w[k]));
      Plotly.react('plot',[
        {type:'scatter3d',mode:'markers',x,y,z,hoverinfo:'skip',marker:{size:1.7,color:'#b6c4d1',opacity:.23}},
        {type:'scatter3d',mode:'markers',x:highlight.map(k=>x[k]),y:highlight.map(k=>y[k]),z:highlight.map(k=>z[k]),
          text:highlight.map(k=>'token #'+k+' · '+(w[k]*100).toPrecision(3)+'%'),
          hovertemplate:'%{text}<extra></extra>',
          marker:{size:3,color:colors,cmin:-5,cmax:-.6,colorscale:'Inferno',
                  colorbar:{title:'权重',tickvals:[-5,-4,-3,-2,-1],ticktext:['0.001%','0.01%','0.1%','1%','10%']}}},
        {type:'scatter3d',mode:'markers',x:[x[token]],y:[y[token]],z:[z[token]],hoverinfo:'skip',
          marker:{size:8,color:'#10cfdf',symbol:'cross'}}],
        {showlegend:false,uirevision:'keep-view',margin:{t:0,b:0,l:0,r:0},scene:{aspectmode:'data',camera:sceneCamera,
          xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false}}}, {responsive:true,displaylogo:false});
    }
    [q,f,m].forEach(e=>e.addEventListener('change',redraw)); redraw();</script></body></html>"""
    path.write_text(html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", payload))


def summaries(queries, coords, calls, weights, kept, query_metrics, energy, latent, blocks):
    early = calls % 30 == 0
    averaged = query_metrics[early].mean(0)
    comparisons = []
    for i, label in enumerate(("original", "neighbor")):
        slices = []
        for axis, name in enumerate("xyz"):
            lo, hi = np.quantile(coords[:, axis], [.25, .75])
            l, h = coords[:, axis] <= lo, coords[:, axis] >= hi
            slices.append({"axis": name, "low_max": float(lo), "high_min": float(hi),
                           "latent_mse_low": float(latent[i, l].mean()),
                           "latent_mse_high": float(latent[i, h].mean()),
                           "layer0_fp32_relative_mse_low": float(averaged[i, 2, l].sum() / energy[early][:, l].mean(0).sum()),
                           "layer0_fp32_relative_mse_high": float(averaged[i, 2, h].sum() / energy[early][:, h].mean(0).sum()),
                           "diagonal_skip_low": float(averaged[i, 1, l].mean()),
                           "diagonal_skip_high": float(averaged[i, 1, h].mean())})
        comparisons.append({"layout": label, "spatial_bins": slices,
                            "spearman_latent_vs_layer0_diagonal_skip": float(spearmanr(latent[i], averaged[i, 1]).statistic),
                            "spearman_latent_vs_layer0_attention_error": float(spearmanr(latent[i], averaged[i, 2]).statistic),
                            "layer0_masked_fp32_relative_mse": float(averaged[i, 2].mean() / energy[early].mean()),
                            "layer0_mixed_vs_masked_fp32_relative_mse": float(averaged[i, 3].mean() / energy[early].mean())})
    rows = []
    for qi, item in enumerate(queries):
        delta = np.abs(coords - np.array(item["xyz"])).max(1)
        p = weights[0, qi]
        rows.append(item | {
            "local_dense_mass": float(p[:, delta <= 1].sum(-1).mean()),
            "far_dense_mass": float(p[:, delta >= 8].sum(-1).mean()),
            "skipped_weight_first_layer": [float((p * ~mask[qi]).sum(-1).mean()) for mask in kept[0]],
            "own_block_skipped_head_count_first_layer": [int((~mask[qi, :, item["token"]]).sum()) for mask in kept[0]],
            "block_ids": [int(b[item["token"]]) for b in blocks],
            "latent_mse": latent[:, item["token"]].tolist(),
        })
    return {"regions": rows, "spatial": comparisons}


def plot_x_profile(path, coords, latent, metrics, energy, calls):
    early = calls % 30 == 0
    error = metrics[early, :, 2, :].mean(0)
    reference = energy[early].mean(0)
    x = coords[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3), layout="constrained")
    for i, (label, color) in enumerate((("Original blocks", "#3c6c9f"), ("3D neighbor blocks", "#bf5631"))):
        positions, final, attention = [], [], []
        for left in range(0, 64, 4):
            in_bin = (x >= left) & (x < left + 4)
            if in_bin.sum() < 25:
                continue
            positions.append(x[in_bin].mean())
            final.append(latent[i, in_bin].mean())
            attention.append(error[i, in_bin].sum() / reference[in_bin].sum())
        axes[0].plot(positions, final, ".-", label=label, color=color)
        axes[1].plot(positions, np.asarray(attention) * 100, ".-", label=label, color=color)
    axes[0].set(ylabel="Final HR latent MSE", title="Full sampling")
    axes[1].set(ylabel="Relative FP32 routing MSE (%)", yscale="log", title="Layer 0 · three fixed input snapshots")
    for ax in axes:
        ax.set_xlabel("Voxel x coordinate (larger x is toward the head flank)")
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper left", frameon=False)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(args):
    maps = np.load(args.maps)
    history = np.load(args.latent)
    queries = json.loads(args.queries.read_text())
    coords, calls, weights, kept, metrics, energy = (maps[k] for k in
        ("coords", "calls", "weights", "kept", "query_metrics", "dense_energy"))
    weights = weights.transpose(0, 2, 1, 3)
    kept = kept.transpose(0, 1, 3, 2, 4)
    latent, blocks = history["error"], (maps["original_blocks"], maps["neighbor_blocks"])
    assert np.array_equal(coords, history["coords"])
    assert np.array_equal(maps["ids"], [q["token"] for q in queries])
    assert weights.shape == kept[:, 0].shape and np.allclose(weights.sum(-1), 1, atol=5e-6)
    vertices = world(coords)
    view = vertices @ camera(115)
    out = args.output
    plot_weights(out / "01-query-weights.png", view, queries, weights[0], kept[0])
    plot_diagnostics(out / "02-spatial-error.png", view, latent, metrics[calls % 30 == 0].mean(0),
                     energy[calls % 30 == 0])
    plot_x_profile(out / "04-x-profile.png", coords, latent, metrics, energy, calls)
    # Select the head with the strongest difference in skipped weight for the anatomical head query.
    lost = (weights[0, 0][None] * ~kept[0, :, 0]).sum(-1)
    h = int(np.abs(lost[0] - lost[1]).argmax())
    plot_masks(out / "03-head-token-mask.png", view, queries[0], h, weights[0, 0, h], kept[0, :, 0, h], blocks)
    last = list(calls).index(600)
    plot_own_block(out / "05-head5-failure.png", view, queries, weights[last, :, 5],
                   kept[last, :, :, 5], blocks)
    save_interactive(out / "attention-3d.html", vertices, queries, calls, weights, kept)
    stats = summaries(queries, coords, calls, weights, kept, metrics, energy, latent, blocks)
    stats["head_mask_example"] = {"query": queries[0], "call": int(calls[0]), "head": h,
                                  "lost_mass": lost[:, h].tolist(), "self_kept": kept[0, :, 0, h, queries[0]["token"]].tolist()}
    stats["direct_verified_calls"] = maps["direct_verified_calls"].tolist()
    stats["late_head5"] = [
        {"label": q["label"], "self_weight": float(weights[last, v, 5, q["token"]]),
         "own_block_kept": kept[last, :, v, 5, q["token"]].tolist()}
        for v, q in enumerate(queries)
    ]
    if (out / "diagonal.npz").exists():
        audit = np.load(out / "diagonal.npz")
        errors, reference = audit["error"].sum(0), audit["energy"].sum(0)
        stats["own_block_control"] = {
            "layouts": ["original", "neighbor"],
            "methods": ["draftmap", "same_budget_own_block", "mixed_output"],
            "regions": ["x<=18", "x>=41"],
            "relative_mse": (errors.sum(2) / reference.sum(0)).tolist(),
            "head5_share_of_high_x_route_error": (errors[:, 0, 5, 1] / errors[:, 0, :, 1].sum(1)).tolist(),
        }
    (out / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    for f in out.glob("*.png"):
        with Image.open(f) as image:
            image.verify()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("maps", "latent", "queries", "output"):
        ap.add_argument(key, type=Path)
    run(ap.parse_args())
