"""Fetch the authors' published evaluation examples into a private local cache."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from cd_audit import GALLERY, digest

BASE=f'https://raw.githubusercontent.com/dodododddo/mcsparse-project-page/{GALLERY}/'


def fetch(root):
    root.mkdir(exist_ok=True,parents=True)
    with urlopen(BASE+'asset-checksums.json',timeout=60) as r:
        content=r.read()
    hashes=json.loads(content)
    (root/'asset-checksums.json').write_bytes(content)
    names=[n for n in hashes if n.startswith('assets/meshes/') and n.endswith('.glb')]
    assert len(names)==16
    for n in sorted(names):
        p=root/n
        assert p.resolve().is_relative_to(root.resolve())
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists() or digest(p)!=hashes[n]:
            with urlopen(BASE+n,timeout=180) as r:
                b=r.read()
            assert hashlib.sha256(b).hexdigest()==hashes[n],n
            p.write_bytes(b)
        print(n,'verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    fetch(parser.parse_args().root)
