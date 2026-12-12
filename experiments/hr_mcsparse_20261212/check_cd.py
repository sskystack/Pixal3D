"""Analytic tests distinguish distances, squared distances, and symmetry factors."""
from pathlib import Path
import tempfile
import numpy as np
import trimesh
from cd_audit import original, scores, sample, area_weights
from score_pair import compare


def check():
    plane = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.]])
    face = [[0,1,2],[2,1,3]]
    with tempfile.TemporaryDirectory() as d:
        a,b,c=[Path(d)/f'{i}.npz' for i in 'abc']
        np.savez(a,vertices=plane,faces=face)
        np.savez(b,vertices=plane+[0.,0.,.125],faces=face)
        np.savez(c,vertices=plane,faces=face[::-1])
        r=compare(a,b,n=4096)
        for k in ('point_to_point','point_to_triangles'):
            v=r[k]
            np.testing.assert_allclose([v['cd_mean_unsquared'],v['cd_sum_unsquared'],
                                        v['cd_mean_squared'],v['cd_sum_squared']],
                                       [.125,.25,.125**2,2*.125**2],rtol=1e-10)
        self_pair=compare(a,a,n=4096)
        assert self_pair['point_to_point']['cd_mean_unsquared']==0
        assert self_pair['same_reference_independent_seed']['cd_mean_unsquared']>0
        assert self_pair['point_to_triangles']['cd_mean_unsquared']<1.e-14
        # Same surface and seed but different triangle order.
        same=compare(a,c,n=4096)
        assert same['point_to_point']['cd_mean_unsquared']>0
        assert same['point_to_triangles']['cd_mean_unsquared']<1.e-14
    m=trimesh.creation.icosphere(subdivisions=2)
    np.testing.assert_array_equal(sample(m,area_weights(m),1000,42),
                                  trimesh.sample.sample_surface(m,1000,seed=42)[0])
    s=scores(np.array([0.,0.,3.]),np.array([1.,3.,5.]),1.)
    assert s['cd_mean_unsquared']==2. and s['cd_mean_squared']==(3+35/3)/2
    print('CD checks passed. Linear units, squared units, ordered and permuted copies, independent draws.')


if __name__ == '__main__':
    check()
