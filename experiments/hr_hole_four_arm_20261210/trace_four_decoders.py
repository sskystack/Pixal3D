"""Trace SDPA-hit quads through the decoder's sparse subdivision and output heads."""
from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from pixal3d import models
from pixal3d.models.sc_vaes.fdg_vae import SparseUnetVaeDecoder
from pixal3d.modules.sparse import SparseTensor

RESOLUTIONS = (64, 128, 256, 512, 1024)
OFFSETS = (
    ((0,0,0), (0,0,1), (0,1,1), (0,1,0)),
    ((0,0,0), (1,0,0), (1,0,1), (0,0,1)),
    ((0,0,0), (0,1,0), (1,1,0), (1,0,0)),
)


def keys(coordinates):
    xyz = coordinates.long() + 1024
    return (xyz[...,0] * 2048 + xyz[...,1]) * 2048 + xyz[...,2]


def lookup(coordinates, target):
    ordered, order = keys(coordinates).sort()
    requested = keys(target)
    i = torch.searchsorted(ordered, requested).clamp(max=len(ordered)-1)
    return order[i], ordered[i] == requested


def world(h, indices, margin):
    xyz = h.coords[indices, 1:]
    offset = (1+2*margin)*h.feats[indices,:3].sigmoid()-margin
    return (xyz.float()+offset)/1024-.5


def mesh_rays(mesh, targets, definition):
    positions = mesh.vertices.float()
    center = positions.new_tensor(definition["center"])
    basis = positions.new_tensor(definition["basis"])
    projected = (positions*positions.new_tensor([-1,1,-1])-center) @ basis
    projected[:,:2] = projected[:,:2] * (definition["size"]/definition["extent"]) + definition["size"]/2
    faces = mesh.faces.long()
    triangles = projected[faces,:2]
    mins,maxs = triangles.amin(1),triangles.amax(1)
    hits = {}
    for name,target in targets.items():
        p = projected.new_tensor(target["pixel"])+.5
        candidates = ((mins <= p)&(maxs >= p)).all(1).nonzero().flatten()
        abc = projected[faces[candidates]]
        a,b,c = abc.unbind(1)
        u,v = b[:,:2]-a[:,:2],c[:,:2]-a[:,:2]
        relative = p-a[:,:2]
        det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
        wb=(relative[:,0]*v[:,1]-relative[:,1]*v[:,0])/det
        wc=(u[:,0]*relative[:,1]-u[:,1]*relative[:,0])/det
        wa=1-wb-wc
        accept = (det.abs()>=1e-8)&(wa>=-1e-6)&(wb>=-1e-6)&(wc>=-1e-6)
        if accept.any():
            depth=wa*a[:,2]+wb*b[:,2]+wc*c[:,2]
            best=int(depth.masked_fill(~accept,-torch.inf).argmax())
            fid=int(candidates[best])
            indices=faces[fid]
            hits[name]={"face_id":fid,"vertex_indices":indices.tolist(),
                        "vertex_positions":positions[indices].tolist(),"depth":float(depth[best])}
        else:
            hits[name]=None
    return hits


def quads_from_reference(h, targets, margin):
    for target in targets.values():
        indices = target["sdpa_vertex_indices"]
        expected = h.feats.new_tensor(target["sdpa_vertex_positions"])
        torch.testing.assert_close(world(h, indices, margin), expected, rtol=0, atol=1e-6)
        corners = h.coords[indices,1:]
        anchor = corners.amin(0)
        span = corners.amax(0)-anchor
        assert sorted(span.tolist()) == [0,1,1]
        axis = int((span==0).nonzero()[0,0])
        cells = anchor + torch.tensor(OFFSETS[axis], dtype=anchor.dtype, device=anchor.device)
        assert ((corners[:,None]==cells[None]).all(-1).any(-1)).all()
        target.update(anchor=anchor.tolist(), axis=axis, cells=cells.tolist())
    return torch.tensor([t["cells"] for t in targets.values()], device=h.coords.device, dtype=h.coords.dtype)


def covers(quad, weights, target, definition):
    pixel = torch.tensor(target["pixel"], dtype=quad.dtype, device=quad.device) + .5
    center = quad.new_tensor(definition["center"])
    basis = quad.new_tensor(definition["basis"])
    transformed = (quad * quad.new_tensor([-1,1,-1])-center) @ basis
    transformed[:,:2] = transformed[:,:2] * (definition["size"]/definition["extent"]) + definition["size"]/2
    split = ((0,1,2),(0,2,3)) if weights[0]*weights[2] > weights[1]*weights[3] else ((0,1,3),(3,1,2))
    for i,j,k in split:
        a,b,c = transformed[[i,j,k],:2]
        u,v = b-a,c-a
        matrix = torch.stack((u,v),dim=1)
        if abs(float(torch.linalg.det(matrix))) < 1e-8:
            continue
        xy = torch.linalg.solve(matrix,pixel-a)
        if bool((xy >= -1e-4).all() and xy.sum() <= 1.0001):
            return True
    return False


def probe_input(level, module, args, output, saved):
    saved[level] = args[0].feats.detach()


@torch.inference_mode()
def trace(args):
    definition = json.loads(args.targets.read_text())
    targets = definition["targets"]
    models_cfg = json.loads((args.model/"pipeline.json").read_text())["args"]
    stat = models_cfg["shape_slat_normalization"]
    std,mean = (torch.tensor(stat[name], device="cuda") for name in ("std","mean"))
    model = models.from_pretrained(str(args.model/models_cfg["models"]["shape_slat_decoder"])).eval().cuda()
    model.low_vram = True
    model.set_resolution(1024)
    weight_layers = [block[-1].to_subdiv for block in model.blocks[:-1]]
    mode_paths = dict(item.split("=",1) for item in args.latents)
    assert list(mode_paths)[0] == "sdpa"
    ref_activations = {}
    parent_forward = SparseUnetVaeDecoder.forward
    results = {}
    for mode,file in mode_paths.items():
        coords,features = torch.load(file,map_location="cpu",weights_only=True)
        if mode=="sdpa":
            ref_coords,ref_features = coords,features
        assert torch.equal(coords,ref_coords)
        unnormalized = features.cuda()*std+mean
        x = SparseTensor(coords=coords.cuda(),feats=unnormalized)
        saved = {}
        handles = [layer.register_forward_hook(partial(probe_input, i, saved=saved))
                   for i,layer in enumerate(weight_layers)]
        recorded = {}
        def capture(self,*args,**kwargs):
            out=parent_forward(self,*args,**kwargs)
            recorded["tensor"]=out[0]
            return out
        try:
            with patch.object(SparseUnetVaeDecoder,"forward",capture):
                meshes,subs = model(x,return_subs=True)
        finally:
            for handle in handles:
                handle.remove()
        assert len(subs)==4 and len(meshes)==1
        final=recorded["tensor"]
        mesh=meshes[0]
        assert len(mesh.vertices)==len(final.coords)
        if mode == args.export_mode:
            import numpy as np
            np.savez_compressed(args.output.with_suffix(".npz"), vertices=mesh.vertices.float().cpu().numpy(),
                                faces=mesh.faces.int().cpu().numpy())
        hits=mesh_rays(mesh,targets,definition)
        for name,t in targets.items():
            t.setdefault("replay_hits",{})[mode]=hits[name]
        if mode=="sdpa":
            for name,t in targets.items():
                hit=hits[name]
                assert hit is not None, (name,t["pixel"])
                t["sdpa_vertex_indices"]=hit["vertex_indices"]
                t["sdpa_vertex_positions"]=hit["vertex_positions"]
                t["sdpa_face"]=hit["face_id"]
            cells = quads_from_reference(final, targets, model.voxel_margin)
        for n,(name,target) in enumerate(targets.items()):
            hit=hits[name]
            if hit is None:
                continue
            tri_ids=hit["vertex_indices"]
            tri_cells=final.coords[tri_ids,1:]
            torch.testing.assert_close(world(final,tri_ids,model.voxel_margin),
                                       mesh.vertices[tri_ids].float(),atol=1e-6,rtol=0)
            hit["hit_triangle_cells"]=tri_cells.tolist()
            hit["hit_original_quad"]=bool((tri_cells[:,None]==cells[n][None]).all(-1).any(-1).all())
            ref=target["replay_hits"]["sdpa"]["depth"]
            hit["depth_delta_voxels"]=(hit["depth"]-ref)*1024
        flat = cells.reshape(-1,3)
        grid = [flat//(1024//res) for res in RESOLUTIONS]
        aligned = [lookup(data.coords[:,1:],path)
                   for data,path in zip([*subs,final],grid)]
        initial_index, initial_present = aligned[0]
        assert initial_present.all() and torch.equal(subs[0].coords,x.coords)
        stages = []
        for level,(res,layer,sub) in enumerate(zip(RESOLUTIONS,weight_layers,subs)):
            ix, present = aligned[level]
            next_present = aligned[level+1][1]
            offset = grid[level+1]-2*grid[level]
            channel = offset[:,0]+2*offset[:,1]+4*offset[:,2]
            values = sub.feats[ix,channel].float()
            assert torch.equal(present & (values>0), next_present), (mode,res)
            h = saved[level][ix].float()
            if mode=="sdpa":
                assert bool(next_present.all())
                ref_activations[level]=h
            delta=h-ref_activations[level]
            w=layer.weight[channel].float()
            reconstructed=(h*w).sum(-1)+layer.bias[channel].float()
            projected_delta=(delta*w).sum(-1)
            torch.testing.assert_close(reconstructed[present],values[present],atol=.15,rtol=.008)
            stages.append([{
                "resolution":res,"parent":parent,"child":child,"channel":ch,
                "parent_present":pp,"child_present":cp,"logit":logit if pp else None,
                "feature_delta_rms":drms if pp else None,"projected_delta":dp if pp else None,
                "linear_fp32_logit":proj if pp else None,
            } for parent,child,ch,pp,cp,logit,drms,dp,proj in zip(
                grid[level].tolist(),grid[level+1].tolist(),channel.tolist(),
                present.tolist(),next_present.tolist(),values.tolist(),
                delta.square().mean(-1).sqrt().tolist(),projected_delta.tolist(),reconstructed.tolist())])
        final_ix,final_present=aligned[-1]
        result={}
        for n,(name,target) in enumerate(targets.items()):
            start=n*4
            end=start+4
            sl=slice(start,end)
            present=final_present[sl]
            ix=final_ix[sl]
            score=final.feats[ix[0],3+target["axis"]].item() if present[0] else None
            quad=None
            if present.all():
                quad=world(final,ix,model.voxel_margin)
            emitted=quad is not None and score>0
            intersects_target=False
            if emitted:
                intersects_target=covers(quad,F.softplus(final.feats[ix,6]),target,definition)
            latent_delta=(features[initial_index[sl].cpu()].float()-ref_features[initial_index[sl].cpu()].float())
            res={
                "final_count":int(present.sum()),"final_presence":present.tolist(),
                "intersected_logit":score,"quad_emitted":emitted,"same_quad_covers_pixel":intersects_target,
                "initial_latent_delta_rms":latent_delta.square().mean(-1).sqrt().tolist(),
                "stages":{str(res):stage[sl] for res,stage in zip(RESOLUTIONS,stages)},
            }
            if mode=="sdpa":
                assert emitted and intersects_target,(name,res)
            if hits[name] is None:
                assert not intersects_target,(name,mode,res)
            result[name]=res
        results[mode]=result
        print("TRACE_MODE", mode, len(final.coords),
              {name:(v["final_count"],v["intersected_logit"],v["same_quad_covers_pixel"]) for name,v in result.items()},
              flush=True)
        del saved, final, subs, x, aligned, unnormalized, meshes, mesh, recorded
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps({"targets":targets,"modes":results},indent=2,allow_nan=False)+"\n")
    print("TRACE_DONE",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    for field in ("model","targets","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--export-mode")
    p.add_argument("latents",nargs="+")
    trace(p.parse_args())
