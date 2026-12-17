"""CPU checks for preserving true subpixel misses while rejecting raster failures."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


def load_renderer():
    spec=importlib.util.spec_from_file_location('renderer_test',Path(__file__).with_name('render_views.py'))
    mod=importlib.util.module_from_spec(spec)
    backend=SimpleNamespace(SIZE=8, BACKGROUND=(243,246,249), camera=lambda angle: angle)
    with patch.dict(sys.modules, {'trimesh':SimpleNamespace(),'export_mesh_channels':backend}):
        spec.loader.exec_module(mod)
    return mod


class SubpixelTest(unittest.TestCase):
    def test_real_raster_hit_takes_precedence(self):
        mod=load_renderer()
        faces=np.array([[0,1,2]],dtype='int32')
        pixels=np.full((16,16),-1,dtype='int32')
        xyz=np.array([[1.,1.,0.],[1.125,1.,0.],[1.,1.25,0.]])
        def hit(*args):
            pixels[6,5]=0
        mod.checked_engine(hit)(xyz,faces,1,16,None,pixels,None)
        self.assertEqual(pixels[6,5],0)
        pixels.fill(-1)
        with self.assertRaises(mod.SubpixelFrame) as caught:
            mod.checked_engine(lambda *args:None)(xyz,faces,1,16,None,pixels,None)
        self.assertAlmostEqual(caught.exception.args[0],.015625)
        with self.assertRaises(ValueError):
            mod.checked_engine(lambda *args:None)(xyz*100,faces,1,16,None,pixels,None)

    def test_no_catch_for_unrelated_render_failure(self):
        mod=load_renderer()
        def failed(*args):
            raise AssertionError('unexpected image')
        mod.render.render=failed
        with self.assertRaisesRegex(AssertionError,'unexpected image'):
            mod.rendered_angle(object(),None,25,None,None,{})
        def tiny(*args):
            raise mod.SubpixelFrame(.04)
        mod.render.render=tiny
        records={}
        frame=mod.rendered_angle(object(),None,25,None,None,records)
        self.assertEqual(records,{'25':.04})
        self.assertEqual(frame.tobytes(),Image.new('RGB',(8,8),mod.render.BACKGROUND).tobytes())


if __name__=='__main__':
    unittest.main()
