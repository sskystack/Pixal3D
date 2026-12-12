"""Pair two HR forwards at the exact same point of a real Pixal3D cascade."""
from importlib import import_module
import hashlib
import re
from unittest.mock import patch

import torch


def splitk(log):
    pattern = (r"Best config for sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk "
               r"with key (\(2\^\d+, \d+, \d+, 27\)): \{'SPLITK': (1|2|4|8|16)\}")
    pairs = re.findall(pattern,log.read_text(errors='replace'))
    if not pairs or len(pairs)!=len(dict(pairs)):
        raise ValueError('Expected unique logged sparse convolution keys')
    return {k:dict(SPLITK=int(v)) for k,v in pairs}


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def pin_splitk(stack,pipe,log,alternate,report):
    from flex_gemm.kernels.triton.spconv.sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk import (
        sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk as tuner)
    tune = import_module('flex_gemm.utils.autotuner')
    from pixal3d.modules.sparse import SparseTensor

    legacy = splitk(log)
    report['splitk'] = dict(config=legacy,source=log.name)
    stack.enter_context(patch.object(tune,'AUTOSAVE_AUTOTUNE_CACHE',False))
    stack.enter_context(patch.dict(tuner.cache,legacy))
    if not alternate:
        return
    other = splitk(alternate)
    decoder = pipe.models['shape_slat_decoder']
    original = decoder.upsample
    def unique_hr(raw):
        return torch.cat([raw[:,:1],((raw[:,1:]+.5)/512*63).round().int()],dim=1).unique(dim=0)
    def compare_support(x,*args,**kw):
        # Preserve the RNG sequence of the caller and keep spatial caches private.
        with torch.random.fork_rng(devices=[x.feats.device]),patch.dict(tuner.cache,other):
            fresh = SparseTensor(coords=x.coords.clone(),feats=x.feats.clone())
            test = unique_hr(original(fresh,*args,**kw)).cpu()
            del fresh
        y = original(x,*args,**kw)
        base = unique_hr(y).cpu()
        first,second = (set(map(tuple,t.tolist())) for t in (base,test))
        report['splitk'].update(alternative=other,primary_hash=fingerprint(base),alt_hash=fingerprint(test),
                                only_primary=sorted(first-second),only_alternative=sorted(second-first),
                                same_support=torch.equal(base,test))
        print('SUPPORT',len(base),len(test),len(first-second),len(second-first),flush=True)
        return y
    stack.enter_context(patch.object(decoder,'upsample',compare_support))


def inputs(noise,kw):
    result = dict(coords=fingerprint(noise.coords),noise=fingerprint(noise.feats))
    for slot in ('cond','neg_cond'):
        for k,t in kw[slot].items():
            if t is not None:
                result[slot+'_'+k] = fingerprint(t.feats if hasattr(t,'feats') else t)
    return result


def dense_pair(sample,model,noise,a,kw,work):
    assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
    before = inputs(noise,kw)
    with torch.random.fork_rng(devices=[noise.feats.device]):
        result = sample(model,noise,*a,**kw)
    x = result.samples
    assert len(result.pred_x_t)==12 and torch.equal(x.coords,noise.coords)
    assert torch.isfinite(x.feats).all() and inputs(noise,kw)==before
    dest = work/'matched_sdpa'
    dest.mkdir(exist_ok=True)
    torch.save((x.coords.cpu(),x.feats.float().cpu()),dest/'shape_hr.pt')
    return dict(inputs=before,steps=12,sdpa_latent=fingerprint(x.feats))
