"""Synthetic checks of the per-head residual diagnostic, with no model or GPU."""
import unittest
import numpy as np
from summarize_alignment import validate, record, by_head, concentration


class AlignmentTest(unittest.TestCase):
    def test_correct_direction_and_sign(self):
        z=np.broadcast_to([4.,100.,1.,2.,-10.,1.,49.], (630,2,12,7)).copy()
        validate(z)
        a=record('example',1,'all',z[:,0])
        self.assertEqual(a['cos_to_error'],1.)
        self.assertEqual(a['cos_to_sparse'],-1.)
        self.assertEqual(a['cos_needed_01'],.25)
        self.assertEqual(a['inc_to_error_rms'],.5)
        self.assertEqual(a['inc_to_sparse_rms'],.1)
        self.assertEqual(a['error_ratio_01'],.25)
        self.assertEqual(a['improved_heads_01'],630*12)
        self.assertEqual(a['improved_heads_09'],0)
        for idx,value in ((3,-2.),(0,0.),(5,np.nan),(6,-1.),(4,11.)):
            copy=z.copy()
            copy[0,0,0,idx]=value
            with self.assertRaises(ValueError):
                validate(copy)

    def test_pooled_direction_and_per_image_head_count(self):
        # Equal length increments can make a purely orthogonal error worse.
        z=np.broadcast_to([4.,100.,1.,0.,0.,5.,85.],(4,21,30,12,7)).copy()
        a=record('pooled',1,'all',z)
        self.assertEqual(a['cos_to_error'],0.)
        self.assertEqual(a['error_ratio_01'],1.25)
        # Two of four inputs improve on one head. Identical signed changes cancel in the sum.
        z[:2,:,3,1,5]=3.
        z[:2,:,3,1,3]=1.
        rows=by_head(z,2)
        self.assertEqual(len(rows),360)
        r=rows[3*12+1]
        self.assertEqual((r['layer'],r['head'],r['pair_step']),(3,1,2))
        self.assertEqual(r['pooled_ratio_01'],1.)
        self.assertEqual(r['improved_images_01'],2)
        self.assertEqual(sum(row['improved_images_01'] for row in rows),2)
        self.assertEqual((r['1_img_ratio_01'],r['10_img_ratio_01']),(.75,1.25))

    def test_energy_partition(self):
        z=np.broadcast_to([4.,100.,1.,0.,0.,5.,85.],(4,21,30,12,7)).copy()
        z[:,:,0,5,:]=[4.*359,100.,1.,2.,0.,4.*359-3,85.]
        pooled, h5, others, later=concentration(z,'pooled',1)
        self.assertAlmostEqual(h5['error2_share'],.5)
        self.assertAlmostEqual(others['error2_share'],.5)
        self.assertEqual(later['head_calls'],4*21*29*12)
        self.assertEqual(h5['head_calls'],84)
        self.assertEqual(others['error_ratio_01'],1.25)
        self.assertAlmostEqual(pooled['oracle_saved_frac_0_or_01'],3./(8*359))
        self.assertAlmostEqual(others['oracle_saved_frac_0_or_01'],0.)


if __name__=='__main__':
    unittest.main()
