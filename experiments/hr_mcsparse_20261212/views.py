"""Matched raw no-fill 1024 Shape Decoder images using the project's frozen cameras."""
import argparse
import shutil
import tempfile
from pathlib import Path
import visuals
import detail

NAMES = {
    'fixed15':'Draft 15% | frozen without residual','fixed50':'Draft 50% | frozen without residual',
    'massnr15':'Block mass 15% | no residual','mass15':'Block mass 15% | residual',
    'equal15':'Block mass 15% | balanced quotas, residual',
    'layer50':'Draft 50% | full layer 0 only','step50':'Draft 50% | full step 1 only',
    'cache15':'Draft 15% | frozen routes and residual','cache50':'Draft 50% | frozen routes and residual',
    'bg':'DraftAttention2 | BF16 pooled scores | 50%',
    'pool15':'Mean Q | 15% | residual',
    'poolnr15':'Mean Q | 15% | no residual',
    'warm15':'Draft 15% | full step 1 and layer 0',
    'warm50':'Draft 50% | full step 1 and layer 0',
    'tg':'Full token mass per block | frozen quotas | 50%',
    'mc15':'MC-Sparse | 15% | anchor 1',
    'mc25':'MC-Sparse | 25% | anchor 1',
    'mc50':'MC-Sparse | 50% | anchor 1',
    'mc42':'MC-Sparse | 42% | anchor 1',
    'nores15':'MC-Sparse | 15% | no residual',
    'nosort15':'MC-Sparse | 15% | no query grouping',
    'refresh6':'MC-Sparse | 15% | anchors 1, 6',
    'refresh10':'MC-Sparse | 15% | anchors 1, 10',
    'refresh3x':'MC-Sparse | 15% | anchors 1, 6, 10',
    'noL0':'MC-Sparse | 15% | all layers sparse on reuse',
}
SHORT = {'fixed15':'Frozen 15% only','fixed50':'Frozen 50% only','massnr15':'Mass, no residual',
         'mass15':'Mass + residual','equal15':'Balanced mass','layer50':'Layer 0 only','step50':'Step 1 only','cache15':'Cached Draft 15%','cache50':'Cached Draft 50%',
         'sdpa':'SDPA','bg':'Draft 50%','tg':'True mass 50%', 'mc15':'MC 15%', 'mc25':'MC 25%',
         'warm15':'Draft 15% warm','warm50':'Draft 50% warm',
         'pool15':'Mean Q + residual','poolnr15':'Mean Q only',
         'mc42':'MC 42%', 'mc50':'MC 50%', 'nores15':'MC no residual','nosort15':'MC no grouping',
         'refresh6':'MC steps 1, 6','refresh10':'MC steps 1, 10','refresh3x':'MC steps 1, 6, 10',
         'noL0':'MC all layers'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',default=['sdpa','bg','mc15','tg'])
    p.add_argument('--save',default='main')
    p.add_argument('--detail',action='store_true')
    a=p.parse_args()
    assert a.modes[:2]==['sdpa','bg']
    assert a.save not in SHORT
    visuals.LABELS.update(NAMES)
    target=a.root/'show'
    with tempfile.TemporaryDirectory() as tmp:
        engine=visuals.render.rasterizer(tmp)
        for s in a.samples:
            visuals.compare(a.root,s,a.modes,a.save,engine)
            if a.detail:
                assert len(a.modes)==6
                detail.COLUMNS=a.modes
                detail.CAPTIONS=[SHORT[m] for m in a.modes]
                shutil.copyfile(target/f'{s}-{a.save}.json',target/f'{s}-factor.json')
                detail.one(a.root,s,engine)
                shutil.copyfile(target/f'{s}-detail.json',target/f'{s}-{a.save}-detail.json')
        if a.detail and len(a.samples)>1:
            detail.board(a.root,a.samples)
            (target/'detail.png').replace(target/f'{a.save}-detail.png')


if __name__=='__main__':
    main()
