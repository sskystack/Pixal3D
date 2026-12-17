"""Synthetic checks of the per-head residual diagnostic, with no model or GPU."""
import unittest
import numpy as np
from summarize_alignment import validate, record


class AlignmentTest(unittest.TestCase):
    def test_correct_direction_and_sign(self):
        z=np.broadcast_to([4.,100.,1.,2.,-10.,1.,49.], (630,2,12,7)).copy()
        validate(z)
        a=record('example',1,'all',z[:,0])
        self.assertEqual(a['cos_to_error'],1.)
        self.assertEqual(a['cos_to_sparse'],-1.)
        self.assertEqual(a['inc_to_sparse_rms'],.1)
        self.assertEqual(a['error_ratio_01'],.25)
        self.assertEqual(a['improved_heads_01'],630*12)
        self.assertEqual(a['improved_heads_09'],0)
        for idx,value in ((3,-2.),(0,0.),(5,np.nan),(6,-1.),(4,11.)):
            copy=z.copy()
            copy[0,0,0,idx]=value
            with self.assertRaises(ValueError):
                validate(copy)


if __name__=='__main__':
    unittest.main()
