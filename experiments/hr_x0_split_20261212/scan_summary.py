"""Separate omitted-block error from retained-block execution error for each branch."""
from pathlib import Path
import csv
import sys
import numpy as np

def summarize(root):
    with np.load(root/'scan.npz') as data, (root/'attention.csv').open('w',newline='') as dest:
        w = csv.writer(dest,lineterminator='\n')
        w.writerow(['step','branch','removed_sse','fp16_sse','fp16_over_removed','l0h5_over_removed',
                    'top_other_layer','top_other_head','top_other_share_of_rest'])
        for step in range(1,13):
            for branch in ('pos','neg'):
                mask=(data['steps']==step)&(data['branches']==branch)
                if not mask.any():
                    continue
                assert np.array_equal(data['layers'][mask],np.arange(30))
                err=data['squares'][mask]
                removed=err[:,:,1].copy()
                total=removed.sum()
                execution=err[:,:,2].sum()
                h5=removed[0,5]
                removed[0,5]=0
                l,h=np.unravel_index(removed.argmax(),removed.shape)
                w.writerow([step,branch,total,execution,execution/total,h5/total,l,h,
                            removed[l,h]/removed.sum()])

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
