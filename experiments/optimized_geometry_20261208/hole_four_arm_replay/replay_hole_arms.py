"""Replay the two native SM89 routes with/without identical calibration residuals on each arm's Q/K/V."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor
from analyze_morton import route_mask
from bench import models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride
from bench_refresh import full_attention
from run_neighbor import build_layout


class Probe:
    def __init__(self, layout, ids, mode, anchor, cond, neg):
        self.layout, self.ids, self.mode, self.anchor = layout, ids, mode, anchor
        self.cond, self.neg = cond, neg
        self.scorer = ScoreOverride("bf16")
        self.native = executor.sm89_ragged_h3_attention
        self.lower = executor.sm89_h3_materialize_route
        self.fwd, self.step, self.time, self.layer = -1, 0, None, 30
        self.blocks = layout.inverse // 64
        self.records = []
        self.anchor_checks = 0

    def entry(self, _model, inputs):
        assert self.layer == 30
        self.layer = 0
        self.fwd += 1
        t = float(inputs[1][0])
        if t != self.time:
            self.step += 1
            self.time = t
        assert inputs[2] is self.cond or inputs[2] is self.neg
        self.branch = "positive" if inputs[2] is self.cond else "negative"

    def native_call(self, q, k, v, kw, frozen, read=False):
        box = {}
        def pick(scores, anchors, anchor_ids, **options):
            plan = self.anchor[self.key][0] if frozen else self.scorer.route(scores, anchors, anchor_ids, **options)
            box["plan"] = plan
            return plan
        def lower(*a, **options):
            native = self.lower(*a, **options)
            box["lower"] = native
            return native
        nop = lambda *a, **kw: None
        with patch.object(executor, "_route_sm89_probability", pick), patch.object(
                executor, "sm89_h3_draft_probability", nop if frozen else self.scorer.score), patch.object(
                executor, "sm89_h3_materialize_route", lower if read else self.lower):
            out = self.native(q, k, v, **kw)
        if read:
            ids, n8, n16 = box["lower"]
            p = box["plan"]
            b = p.fp8_counts.size(-1)
            assert torch.equal(n8, p.fp8_counts) and torch.equal(n16, p.fp16_counts)
            mask = route_mask(ids, n8 + n16, b)
            assert torch.equal(mask, route_mask(p.block_ids, p.fp8_counts + p.fp16_counts, b))
            i8 = route_mask(ids, n8, b)
            assert torch.equal(i8, route_mask(p.block_ids, p.fp8_counts, b))
            box["masks"] = mask, i8
        return out, box

    def measure(self, q, k, v, variants):
        # Actual model input order. The SM89 executor gathers the ragged layout internally.
        q = q[0, self.ids].permute(1,0,2).float().contiguous()
        k = k[0].permute(1,0,2).float().contiguous()
        v = v[0].permute(1,0,2).float().contiguous()
        logits = (q @ k.transpose(-1,-2)) * (q.size(-1) ** -.5)
        probs = logits.softmax(-1)
        dense = probs @ v
        power = dense.square().sum(-1)
        b = int(self.layout.counts.numel())
        masses = torch.zeros((*probs.shape[:2], b),device=q.device).scatter_add_(
            -1, self.blocks.expand_as(probs), probs)
        top = probs.argmax(-1)
        residual = self.anchor[self.key][1][0,self.ids].transpose(0,1)
        cpu = lambda x: x.detach().cpu().tolist()
        row = dict(forward=self.fwd, step=self.step, branch=self.branch, layer=self.layer-1,
                   per_head_fields_shape="head, query", dense_energy=cpu(power),
                   dense_top1_token=cpu(top), dense_top1_weight=cpu(probs.amax(-1)),
                   dense_top_block=cpu(masses.argmax(-1)), dense_top_block_mass=cpu(masses.amax(-1)),
                   residual_energy=cpu(residual.square().sum(-1)), routes={})
        qr = self.blocks[self.ids]
        distinct = sorted(set(qr.tolist()))
        qarr = torch.arange(len(qr),device=q.device)
        for name, (out, box) in variants.items():
            mask, i8 = box["masks"]
            allowed = mask[:,qr][:,:,self.blocks]
            any_key = allowed.any(-1,keepdim=True)
            masked = logits.masked_fill(~allowed,-torch.inf).masked_fill(~any_key,0).softmax(-1) * any_key
            fp32 = masked @ v
            raw = out[0,self.ids].transpose(0,1)
            corr = (raw.float() + residual).to(raw.dtype).float()
            raw = raw.float()
            block_rows = {}
            masks = mask[:,distinct].cpu()
            mask8 = i8[:,distinct].cpu()
            for z,qb in enumerate(distinct):
                block_rows[str(qb)] = [
                    {"int8_fp8":mask8[h,z].nonzero().flatten().tolist(),
                     "fp16":(masks[h,z]&(~mask8[h,z])).nonzero().flatten().tolist()} for h in range(masks.shape[0])]
            energy = lambda a,b:cpu((a-b).square().sum(-1))
            row["routes"][name] = dict(physical_keys_by_qblock_head=block_rows,
                self_kept=cpu(mask[:,qr,qr]), dense_mass=cpu((masses*mask[:,qr]).sum(-1)),
                fp32_mask_sse=energy(dense,fp32), mixed_sse=energy(dense,raw),
                mixed_plus_residual_sse=energy(dense,corr), mixed_minus_mask_sse=energy(fp32,raw))
        self.records.append(row)

    def call(self, q, k, v, **kw):
        assert kw["query_block_size"] == 64 and kw["prefix_tokens"] == 0
        layer = self.layer
        self.key = (self.branch,layer)
        self.layer += 1
        first = self.step == 1
        freeze = self.mode.startswith("frozen")
        use_residual = self.mode.endswith("_plus")
        calibrate = self.mode != "dynamic_bare"
        study = self.branch == "positive" and self.step in (2,6,11,12) and layer in (0,14,29)
        # The first run establishes the exact anchor plans/residuals used by calibrated arms.
        if first:
            out, box = self.native_call(q,k,v,kw,False)
            if not calibrate:
                return out
            dense = full_attention(q,k,v)
            r = dense.float() - out.float()
            if self.key not in self.anchor:
                self.anchor[self.key] = box["plan"], r
            else:
                plan, ref = self.anchor[self.key]
                for attr in ("block_ids","fp16_counts","fp8_counts"):
                    assert torch.equal(getattr(plan,attr),getattr(box["plan"],attr))
                assert torch.equal(ref,r)
                self.anchor_checks += 1
            return dense
        out, box = self.native_call(q,k,v,kw,freeze,study)
        if study:
            alt, other = self.native_call(q,k,v,kw,not freeze,True)
            source = "frozen" if freeze else "dynamic"
            self.measure(q,k,v,{source:(out,box), ("dynamic" if freeze else "frozen"):(alt,other)})
        return (out.float() + self.anchor[self.key][1]).to(out.dtype) if use_residual else out

    @contextmanager
    def install(self, model):
        hook = model.register_forward_pre_hook(self.entry)
        try:
            with patch.object(executor, "sm89_ragged_h3_attention", self.call), patch.object(
                executor, "materialize_ragged_2d_layout", return_value=self.layout):
                yield
        finally:
            hook.remove()


@torch.inference_mode()
def main(a):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((a.model/"pipeline.json").read_text())["args"]
    sc = cfg["shape_slat_sampler"]
    sampler = getattr(samplers,sc["name"])(**sc["args"])
    model = models.from_pretrained(str(a.model/cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model,"hr",a.coords,a.conditions)
    tags = json.loads(a.trace.read_text())["tokens"]
    ids = torch.tensor([r["token"] for r in tags], device=noise.coords.device)
    assert [r["coord"] for r in tags] == noise.coords[ids,1:].tolist()
    native = executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,
                width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_ = build_layout(noise.coords,native)
    for i,block in enumerate(model.blocks):
        block.self_attn.draft_attention2_options = dict(backend="anemoi",layer=i,
            sparse_config=SparseConfig(sparsity_ratio=.5),quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
    roots = a.root
    toggle = roots/"pixal-hr-residual-toggle-side-1209/latents"
    refs = dict(frozen_plus=toggle/"with_residual/shape_hr.pt", frozen_none=toggle/"without_residual/shape_hr.pt",
        dynamic_plus=roots/"pixal-hr-dynamic-residual-side-1210/latents/dynamic_residual/shape_hr.pt",
        dynamic_bare=roots/"pixal-neighbor-hr-1208/block128-study/bf16/64_bf16/shape_hr.pt")
    _, sdpa = torch.load(toggle/"sdpa/shape_hr.pt",map_location="cpu",weights_only=True)
    a.out.mkdir(exist_ok=True,parents=True)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    anchors = {}
    summary = {"query_order":tags,"q_blocks":(layout.inverse[ids]//64).tolist(),"modes":{}}
    for mode in ("frozen_plus","dynamic_control","dynamic_bare","dynamic_plus","frozen_none"):
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        p = Probe(layout,ids,mode,anchors,cond,neg)
        with p.install(model):
            result = sampler.sample(model,noise,cond=cond,neg_cond=neg,verbose=False,**sc["params"])
        assert p.fwd == 20 and p.step == 12 and len(p.records)==12 and len(result.pred_x_t)==12
        coords, feats = result.samples.coords.cpu(), result.samples.feats.detach().float().cpu()
        assert torch.equal(coords,noise.coords.cpu())
        prev = None
        if mode in refs:
            ref_c,ref_f = torch.load(refs[mode],map_location="cpu",weights_only=True)
            assert torch.equal(coords,ref_c)
            prev = (feats-ref_f.float()).abs().max().item()
            assert prev==0,(mode,prev)
        else:
            torch.save((coords,feats),a.out/"dynamic_control_shape_hr.pt")
        with gzip.open(a.out/(mode+".json.gz"),"wt") as dest:
            json.dump(p.records,dest,allow_nan=False,separators=(",",":"))
        row = {"historical_max_abs_delta":prev,"anchor_checks":p.anchor_checks,
            "local_final_rmse":(feats[ids.cpu()]-sdpa.float()[ids.cpu()]).square().mean(-1).sqrt().tolist(),
            "global_relative_rmse":float((feats-sdpa.float()).square().mean().sqrt()/sdpa.float().square().mean().sqrt())}
        summary["modes"][mode] = row
        (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print("ARM",mode,row,flush=True)
    print("DONE",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in ("model","coords","conditions","trace","out","root"):
        parser.add_argument("--"+f,type=Path,required=True)
    main(parser.parse_args())
