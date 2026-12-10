"""Local same-QKV dense-output repairs with the remaining BF16-routed sampler left live."""
from pathlib import Path
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import json, math, sys, numpy as np
import torch
import torch.nn.functional as F
from anemoi.layers.attention import QuantConfig,SparseConfig
from anemoi.layers.attention.mpa import executor
from bench import models,samplers,stage_input
from bench_fp32_draftmap import ScoreOverride
from run_neighbor import build_layout
from pixal3d.modules.sparse.attention import modules as attn
from causal_geometry import Geometry, files, dump

def parse(name):
    # step range, layer range, head set, Chebyshev radius, intervention sites
    if name.startswith('state'):
        return ('state',int(name[5:]),-1,-1,-1,'all',2,'both')
    mode,steps,layers,heads,radius,points=name.split('_')
    mm=lambda x: tuple(map(int,x.split('-'))) if '-' in x else (int(x),int(x))
    return mode,*mm(steps),*mm(layers),heads,int(radius),points

@torch.inference_mode()
def main(names):
    f=files(); sdpath,bfpath=f['sd'],f['bf']
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((f['model']/'pipeline.json').read_text())['args']; sc=cfg['shape_slat_sampler']; params=sc['params'].copy()
    sampler=getattr(samplers,sc['name'])(**sc['args'])
    model=models.from_pretrained(str(f['model']/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    torch.manual_seed(42); noise,cond,neg=stage_input(model,'hr',f['coords'],f['conditions'])
    coords,sd=torch.load(sdpath,map_location='cpu',weights_only=True); cb,bf=torch.load(bfpath,map_location='cpu',weights_only=True)
    assert torch.equal(coords,cb) and torch.equal(noise.coords.cpu(),coords)
    native=executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,width=len(coords),logical_block=64,enable_anchors=False)
    layout,_=build_layout(noise.coords,native)
    xy=coords[:,1:]; centers={'head':torch.tensor([48,31,51]),'shell':torch.tensor([29,43,45])}
    distances={key:(xy-c).abs().amax(1) for key,c in centers.items()}
    def mask(r,which):
        if which.startswith('q'):
            return (layout.inverse//64==int(which[1:]))
        m=distances[which]<=r if which in centers else ((distances['head']<=r)|(distances['shell']<=r))
        if which=='far':
            d=torch.minimum(distances['head'],distances['shell'])
            ids=torch.argsort(d,descending=True,stable=True)[:int(m.sum())];m=torch.zeros_like(m);m[ids]=True
        return m.cuda()
    nstep=params.pop('steps',12); rescale=params.pop('rescale_t',1.0)
    t=np.linspace(1,0,nstep+1); t=(rescale*t/(1+(rescale-1)*t)).tolist()
    assert nstep==12
    def setopt(is_dense):
        for l,b in enumerate(model.blocks):
            b.self_attn.draft_attention2_options=None if is_dense else dict(backend='anemoi',layer=l,sparse_config=SparseConfig(sparsity_ratio=.5),quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
    def stackfor(st,runner):
        for key,val in [('materialize_ragged_2d_layout',lambda *a,**kw:layout),('sm89_h3_draft_probability',runner.score),('_route_sm89_probability',runner.route)]:
            st.enter_context(patch.object(executor,key,val))
    def one(x,s):
        return sampler.sample_once(model,x,t[s-1],t[s],cond,neg_cond=neg,**params).pred_x_prev
    path=Path('prefixes.pt')
    if not path.exists():
        prefixes={}
        for mode,reference in (('bf',bf),('sd',sd)):
            seq=[noise.feats.cpu()]; runner=ScoreOverride('bf16'); setopt(mode=='sd')
            with ExitStack() as st:
                if mode=='bf':stackfor(st,runner)
                x=noise
                for s in range(1,13): x=one(x,s); seq.append(x.feats.cpu())
            assert torch.equal(seq[-1].float(),reference.float()),(mode,(seq[-1]-reference).abs().max().item())
            prefixes[mode]=seq
            print('PREFIX_EXACT',mode,flush=True)
        torch.save(prefixes,path)
    else: prefixes=torch.load(path,map_location='cpu',weights_only=True)
    assert torch.equal(prefixes['bf'][0],noise.feats.cpu()) and torch.equal(prefixes['bf'][-1],bf) and torch.equal(prefixes['sd'][-1],sd)
    setopt(False); realsparse=attn.draft_attention2
    meta_path=Path('sampler_meta.json');meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for name in names:
        outpath=Path(name+'.pt')
        if name in meta and outpath.exists():continue
        mode,s0,s1,l0,l1,heads,radius,which=parse(name); runner=ScoreOverride('bf16')
        m=mask(radius,which); idx=m.nonzero().flatten(); H=(torch.arange(12,device='cuda') if heads=='all' else torch.tensor([h for h in range(12) if h!=5],device='cuda') if heads=='x5' else torch.tensor([int(z) for z in heads.split('+')],device='cuda'))
        edits=[]; swaps=[]; current={}; auditrows=[]
        blocks_per_token=layout.inverse//64
        local_blocks=blocks_per_token[idx].unique().tolist()
        prefix=s0 if mode=='state' else s0-1
        x=noise.replace(prefixes['bf'][prefix].cuda())
        if mode=='state':
            new=x.feats.clone();new[idx]=prefixes['sd'][prefix].cuda()[idx];x=x.replace(new)
        def intervene(qkv,*,operands=None,**kwargs):
            l=kwargs['layer']
            if mode in ('swap','audit','num','mask') and s0<=s<=s1 and l0<=l<=l1:
                current['layer']=l
                current['qkv']=operands if operands is not None else qkv.feats.unbind(1)
            else: current.clear()
            y=realsparse(qkv,operands=operands,**kwargs)
            if mode not in ('att','num','mask','can') or not(s0<=s<=s1 and l0<=l<=l1):return y
            q,k,v=operands if operands is not None else qkv.feats.unbind(1)
            # Exact dense on this trajectory's local query rows; keys/values span all tokens.
            qq=q.index_select(0,idx).index_select(1,H).transpose(0,1).unsqueeze(0)
            kk=k.index_select(1,H).transpose(0,1).unsqueeze(0); vv=v.index_select(1,H).transpose(0,1).unsqueeze(0)
            new=y.feats.clone(); old=new[idx[:,None],H[None,:]]
            if mode in ('num','mask'):
                plan=current['plan']
                opts=plan.block_ids; counts=plan.fp8_counts+plan.fp16_counts
                rows=opts[0,H[:,None],blocks_per_token[idx][None,:]].long()
                flag=torch.arange(rows.shape[-1],device=idx.device)<counts[0,H[:,None],blocks_per_token[idx][None,:],None]
                chosen=torch.zeros((*rows.shape[:-1],counts.shape[-1]+1),device=idx.device,dtype=torch.bool)
                chosen.scatter_(-1,rows.masked_fill(~flag,counts.shape[-1]),True)
                keep=chosen[:,:,blocks_per_token]
                score=(qq.squeeze(0).float()@kk.squeeze(0).float().transpose(-1,-2))*(qq.shape[-1]**-.5)
                dense=(score.softmax(-1)@vv.squeeze(0).float()).transpose(0,1)
                active=keep.any(-1,keepdim=True)
                sparse=((score.masked_fill(~keep,-torch.inf).masked_fill(~active,0.).softmax(-1)*active)@vv.squeeze(0).float()).transpose(0,1)
                dout=sparse if mode=='num' else old.float()+(dense-sparse)
            elif mode=='can':
                # Generate all outputs on an identical query/head batch before selecting patched entries.
                cf=mask(2,'both' if which!='far' else 'far').nonzero().flatten()
                Hfull=torch.arange(12,device=cf.device)
                qi=q.index_select(0,cf).index_select(1,Hfull).transpose(0,1).unsqueeze(0)
                kt=k.index_select(1,Hfull).transpose(0,1).unsqueeze(0); vt=v.index_select(1,Hfull).transpose(0,1).unsqueeze(0)
                full=F.scaled_dot_product_attention(qi,kt,vt).squeeze(0).transpose(0,1)
                pick=torch.searchsorted(cf,idx); assert torch.equal(cf[pick],idx)
                dout=full[pick[:,None],H[None,:]]
            else:
                dout=F.scaled_dot_product_attention(qq,kk,vv).squeeze(0).transpose(0,1)
            new[idx[:,None],H[None,:]]=dout.to(new.dtype)
            edits.append((s,l,(old.float()-dout.float()).square().mean().detach(),dout.float().square().mean().detach()))
            return y.replace(new)
        def route(scores,anchors,anchor_ids,**kw):
            plan=runner.route(scores,anchors,anchor_ids,**kw)
            if not current:return plan
            if mode in ('mask','num'):
                current['plan']=plan
                return plan
            q,k,v=current['qkv']
            ids=plan.block_ids.clone()
            n=plan.fp8_counts.shape[-1]
            for h in H.tolist():
                for b in local_blocks:
                    members=(blocks_per_token==b).nonzero().flatten()
                    scores_fp=(q[members,h].float() @ k[:,h].float().T) * q.shape[-1]**-.5
                    dense=scores_fp.softmax(-1); masses=torch.zeros((len(members),n),device=dense.device).scatter_add_(-1,blocks_per_token.expand(len(members),-1),dense)
                    n8=int(plan.fp8_counts[0,h,b]); n16=int(plan.fp16_counts[0,h,b])
                    row=ids[0,h,b,:n8+n16]
                    masks=torch.zeros(n,device=dense.device,dtype=torch.bool);masks[row.long()]=True
                    record=dict(step=s,layer=current['layer'],head=h,qblock=b,query_tokens=members.tolist(),xyz=coords[members.cpu(),1:].tolist(),self_block_kept=bool(masks[b]),top_self_token_count=int((dense.argmax(-1)==members).sum()),self_mass_min=float(masses[:,b].min()),self_mass_mean=float(masses[:,b].mean()),retained_mass_mean=float(masses[:,masks].sum(-1).mean()),retained_blocks=len(row),self_draft=float(scores[0,h,b,b]))
                    auditrows.append(record)
                    if mode=='audit' or bool(masks[b]) or len(row)==0:continue
                    # Keep the slot's execution precision, replace a minimum-mass retained K.
                    j=int(masses.mean(0)[row.long()].argmin());remove=int(row[j]);row[j]=b
                    assert len(row.unique())==len(row)
                    swaps.append(dict(step=s,layer=current['layer'],head=h,qblock=b,dropped=remove,dropped_mass=float(masses[:,remove].mean()),added_self_mass=float(masses[:,b].mean()),phase='int8' if j<n8 else 'fp16'))
            return replace(plan,block_ids=ids) if mode=='swap' else plan
        with ExitStack() as st:
            stackfor(st,runner)
            if mode in ('swap','audit','num','mask'):st.enter_context(patch.object(executor,'_route_sm89_probability',route))
            st.enter_context(patch.object(attn,'draft_attention2',intervene))
            for s in range(prefix+1,13):x=one(x,s)
        feats=x.feats.cpu();torch.save(feats,outpath)
        rr=float((feats-sd).square().mean().sqrt()/sd.square().mean().sqrt())
        edits_compact=[dict(step=s,layer=l,delta_rms=float(e.sqrt()),dense_rms=float(v.sqrt())) for s,l,e,v in edits]
        meta[name]=dict(mode=mode,steps=[s0,s1] if mode!='state' else [s0],layers=[l0,l1] if mode!='state' else [],heads=H.tolist(),r=radius,sites=which,local_queries=len(idx),n_edits=len(edits),sparse_calls_rerun=runner.calls,relative_rmse=rr,corrections=edits_compact,swaps=swaps,route_audit=auditrows)
        print('SAMPLED',name,rr,len(edits),flush=True);dump(meta_path,meta);del x
    del model,noise,cond,neg
    torch.cuda.empty_cache()

@torch.inference_mode()
def decode(names):
    g=Geometry();p=Path('sampler_geometry.json');results=json.loads(p.read_text()) if p.exists() else {}
    for n in names:
        if n in results:continue
        results[n]=g.test(torch.load(n+'.pt',map_location='cpu',weights_only=True))
        print('ARM',n,[(k,results[n][k]['gates']['256' if k=='head_1' else '128'][0],results[n][k]['final_cells'],results[n][k]['quad_covers'],results[n][k]['delta_depth_voxels']) for k in ['head_1','shell_1']],flush=True)
        dump(p,results);torch.cuda.empty_cache()
if __name__=='__main__':
    import gc
    main(sys.argv[1:]);gc.collect();torch.cuda.empty_cache();decode(sys.argv[1:])
