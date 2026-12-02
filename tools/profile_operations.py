"""Profile operation groups inside the HR Shape and Texture DiTs."""

import ast
import inspect
import textwrap
import time
from contextlib import contextmanager

from profile_baseline import main, torch
from profile_detailed import DetailedBaseline, create_profiler as initialize_trace
from pixal3d.models.structured_latent_flow import SLatFlowModel
from pixal3d.modules.sparse.attention.modules import SparseMultiHeadAttention
from pixal3d.modules.sparse.attention.proj_attention import SparseProjectAttention
from pixal3d.modules.sparse.transformer.modulated import ModulatedSparseTransformerCrossBlock


def instrument_statements(owner, name, assignments, branches, scope):
    original = getattr(owner, name)
    code, first_line = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(code)))
    tree.body[0].decorator_list = []
    seen = set()
    assignments = {ast.unparse(ast.parse(src).body[0]): label for src, label in assignments.items()}

    def instrument(node, label):
        seen.add(label)
        call = ast.Call(ast.Name("_profile_operation", ast.Load()),
                        [ast.Name("self", ast.Load()), ast.Constant(label)], [])
        return ast.copy_location(ast.With([ast.withitem(call, None)], [node]), node)

    class Annotate(ast.NodeTransformer):
        def visit_Assign(self, node):
            label = assignments.get(ast.unparse(node))
            return instrument(node, label) if label else node

        def visit_If(self, node):
            label = branches.get(ast.unparse(node.test))
            return instrument(node, label) if label else self.generic_visit(node)

    Annotate().visit(tree)
    expected = set(assignments.values()) | set(branches.values())
    if seen != expected:
        raise RuntimeError(f"{owner.__name__}.{name}: missing {expected - seen}")
    ast.increment_lineno(tree, first_line - 1)
    namespace = {**original.__globals__, "_profile_operation": scope}
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(original), "exec"), namespace)
    setattr(owner, name, namespace[name])


class OperationBaseline(DetailedBaseline):
    def __init__(self, output):
        super().__init__(output)
        self.operation_layers = {}

    @contextmanager
    def operation(self, module, label):
        module_id = id(module)
        if self.region != "dit" or module_id not in self.operation_layers:
            yield
            return
        layer = self.operation_layers[module_id]
        if isinstance(module, SparseMultiHeadAttention):
            label = module._type + "." + label
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        host_start = time.perf_counter()
        yield
        host_ms = (time.perf_counter() - host_start) * 1000
        end.record()
        self.detail.append(("op." + label, layer, self.step, self.forward_in_step, host_ms, start, end))

    def attach(self, pipeline):
        instrument_statements(ModulatedSparseTransformerCrossBlock, "_forward", {
            "h = x.replace(self.norm1(x.feats))": "block.layer_norm",
            "h = x.replace(self.norm2(x.feats))": "block.layer_norm",
            "h = x.replace(self.norm3(x.feats))": "block.layer_norm",
            "h = h * (1 + scale_msa) + shift_msa": "block.apply_scale_shift",
            "h = h * (1 + scale_mlp) + shift_mlp": "block.apply_scale_shift",
            "h = h * gate_msa": "block.residual_gate",
            "h = h * gate_mlp": "block.residual_gate",
            "x = x + h": "block.residual_add",
        }, {"self.share_mod": "block.prepare_modulation"}, self.operation)

        instrument_statements(SparseMultiHeadAttention, "forward", {
            "qkv = self._fused_pre(qkv, num_fused=3)": "attention.reshape",
            "q = self._reshape_chs(q, (self.num_heads, -1))": "attention.reshape",
            "kv = self._fused_pre(kv, num_fused=2)": "attention.reshape",
            "h = self._reshape_chs(h, (-1,))": "attention.reshape",
            "q, k, v = qkv.unbind(dim=-3)": "attention.reshape",
            "k, v = kv.unbind(dim=-3)": "attention.reshape",
            "qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))": "attention.repack",
            "q = self.q_rms_norm(q)": "attention.qk_rms_norm",
            "k = self.k_rms_norm(k)": "attention.qk_rms_norm",
            "q, k = self.rope(q, k)": "attention.rope",
        }, {}, self.operation)

        instrument_statements(SparseProjectAttention, "forward", {
            "combined_feats = proj_feats + global_out.feats": "condition.image_add",
        }, {}, self.operation)

        instrument_statements(SLatFlowModel, "forward", {
            "h = self.input_layer(x)": "flow.input_linear",
            "h = self.out_layer(h)": "flow.output_linear",
            "t_emb = self.t_embedder(t)": "flow.timestep_embedding",
            "h = manual_cast(h, self.dtype)": "flow.dtype_cast",
            "h = manual_cast(h, x.dtype)": "flow.dtype_cast",
            "t_emb = manual_cast(t_emb, self.dtype)": "flow.dtype_cast",
            "h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))": "flow.final_norm",
        }, {"self.share_mod": "flow.shared_modulation",
            "self.image_attn_mode == 'proj'": "flow.prepare_context"}, self.operation)

        for key in ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024"):
            flow = pipeline.models[key]
            self.operation_layers[id(flow)] = None
            for layer, block in enumerate(flow.blocks):
                modules = (block, block.self_attn, block.cross_attn, block.cross_attn.cross_attn_block)
                self.operation_layers.update((id(module), layer) for module in modules)
        super().attach(pipeline)


def create_profiler(args):
    return OperationBaseline(initialize_trace(args).output)


if __name__ == "__main__":
    main(create_profiler)
