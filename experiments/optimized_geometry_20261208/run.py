"""Natural cascade with optimized SM89 attention and exact-output mesh reuse."""
import argparse
import functools
import json
from pathlib import Path
import shutil
import time

import torch

import inference
from graph_attention import GraphAttention
from tools.evaluate_mesh import evaluate, load_mesh


OPTIONS = (
    ("sdpa", .8, False, False),
    ("lr50", .5, True, False), ("hr50", .5, False, True), ("lrhr50", .5, True, True),
    ("lr80", .8, True, False), ("hr80", .8, False, True), ("lrhr80", .8, True, True),
)


class VerifiedPreviousMesh(Exception):
    pass


class Experiment:
    def __init__(self, args):
        self.args = args
        self.pipeline = None
        self.graph = None
        self.original_init = inference.init_pipeline
        self.original_configure = inference.configure_draft_attention2

    def previous_outputs(self):
        image, mode = self.image, self.mode
        if mode == 'hr50':
            dir_ = self.args.old_hr50 / image
            saved = torch.load(dir_ / 'latent_hr.pt', map_location='cpu', weights_only=True)
            return saved['coords'], saved['hr'], dir_ / 'hr.glb'
        ratio = 50 if mode.endswith('50') else 80
        tag = mode.removesuffix(str(ratio))
        dir_ = self.args.old / f'da{ratio}-lrhr-1204' / image / tag
        coords, feats = torch.load(dir_ / 'shape_hr.pt', map_location='cpu', weights_only=True)
        return coords, feats, dir_ / 'mesh.glb'

    def configure(self, pipeline, **kwargs):
        self.original_configure(pipeline, **kwargs)
        self.graph = GraphAttention() if kwargs['lr'] else None
        if self.graph is not None:
            for block in pipeline.models['shape_slat_flow_model_512'].blocks:
                block.self_attn.draft_attention2_options['anemoi_runner'] = self.graph

    def init(self, *args, **kwargs):
        if self.pipeline is None:
            self.pipeline = self.original_init(*args, **kwargs)
            self.instrument(self.pipeline)
        for res in (512, 1024):
            for block in self.pipeline.models[f'shape_slat_flow_model_{res}'].blocks:
                block.self_attn.draft_attention2_options = None
        return self.pipeline

    def instrument(self, pipeline):
        sampler = pipeline.shape_slat_sampler
        sample = sampler.sample
        names = {id(pipeline.models[f'shape_slat_flow_model_{res}']): key
                 for key, res in (('lr', 512), ('hr', 1024))}

        @functools.wraps(sample)
        def save(model, noise, *args, **kwargs):
            stage = names[id(model)]
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = sample(model, noise, *args, **kwargs)
            torch.cuda.synchronize()
            print('SHAPE_DONE', self.image, self.mode, stage, output.samples.feats.shape[0],
                  time.perf_counter() - start, flush=True)
            assert len(output.pred_x_t) == 12
            if stage == 'lr' and self.graph is not None:
                assert self.graph.calls == 630
            x = output.samples
            assert torch.equal(x.coords, noise.coords)
            torch.save((x.coords.cpu(), x.feats.float().cpu()), self.folder / f'shape_{stage}.pt')
            return output

        sampler.sample = save
        tex = pipeline.sample_tex_slat

        @functools.wraps(tex)
        def reuse_if_exact(*args, **kwargs):
            coords, feats = torch.load(self.folder / 'shape_hr.pt', weights_only=True)
            try:
                old_coords, old_feats, old_mesh = self.previous_outputs()
            except FileNotFoundError:
                self.reuse = {"exact": False, "source": None}
            else:
                exact = torch.equal(coords, old_coords) and torch.equal(feats, old_feats)
                self.reuse = {"exact": exact, "source": str(old_mesh)}
                print('GEOMETRY_INPUT', self.image, self.mode, self.reuse, flush=True)
                if exact and old_mesh.is_file() and not self.args.fresh:
                    shutil.copyfile(old_mesh, self.folder / 'mesh.glb')
                    raise VerifiedPreviousMesh
            return tex(*args, **kwargs)

        pipeline.sample_tex_slat = reuse_if_exact

    def run(self, filename):
        self.image = Path(filename).stem
        for mode, ratio, lr, hr in OPTIONS:
            self.mode, self.reuse = mode, None
            self.folder = self.args.output / self.image / mode
            self.folder.mkdir(parents=True, exist_ok=True)
            if (self.folder / 'metrics.json').exists():
                continue
            mesh_path = self.folder / 'mesh.glb'
            used_previous = False
            print('RUN', self.image, mode, flush=True)
            try:
                inference.run_inference(
                    image_path=str(self.args.images / filename), output_path=str(mesh_path),
                    model_path=str(self.args.model), seed=42, resolution=1024, low_vram=False,
                    draftattention2_lr=lr, draftattention2_hr=hr,
                    draftattention2_sparsity=ratio, draftattention2_fp16_ratio=.25 if ratio == .5 else 0.,
                )
            except VerifiedPreviousMesh:
                used_previous = True
            mesh = load_mesh(mesh_path)
            result = {'image': self.image, 'mode': mode, 'mesh_reused': used_previous,
                      'previous_geometry_input': self.reuse}
            if mode == 'sdpa':
                result.update(cd_mean_unsquared=0., voxel_iou=1., surface_f1=1.)
            else:
                ref = self.folder.parent / 'sdpa' / 'mesh.glb'
                result.update(evaluate(load_mesh(ref), mesh, 100_000, 128, .01, 42))
            temporary = self.folder / 'metrics.json.partial'
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            temporary.replace(self.folder / 'metrics.json')
            print('METRICS', json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'images', 'output', 'old', 'old-hr50'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('files', nargs='+')
    args = parser.parse_args()
    job = Experiment(args)
    inference.init_pipeline = job.init
    inference.configure_draft_attention2 = job.configure
    for item in args.files:
        job.run(item)
    print('ALL_GEOMETRY_DONE', flush=True)
