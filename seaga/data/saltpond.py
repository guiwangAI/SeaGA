"""SaltPond camera preparation with a maximum width of 1600 pixels."""

import concurrent.futures
import json
import time

import numpy as np
from PIL import Image

from utils import read_write_model as rw

from seaga.io import sha as digest


def prepare_salt(raw, out):
    """Scale intrinsics, feature tracks and RGB images together before splitting."""
    start = time.time()
    rgb = out / 'images'
    sp = out / 'sparse/0'
    rgb.mkdir(parents=True, exist_ok=True)
    sp.mkdir(parents=True, exist_ok=True)
    cams, ims, pts = rw.read_model(str(raw / 'sparse/0'), '.bin')
    assert len(cams) == 1 and len(ims) == 260
    cam = next(iter(cams.values()))
    assert cam.model == 'PINHOLE'
    names = sorted(i.name for i in ims.values())
    assert names == sorted(p.name for p in (raw / 'rgb').glob('*.png'))
    with Image.open(raw / 'rgb' / names[0]) as im:
        w, h = im.size
    W = 1600 if w > 1600 else w
    H = round(h * W / w)
    fx, fy, cx, cy = cam.params
    assert np.allclose([cx, cy], [cam.width / 2, cam.height / 2])
    ratio = np.array([W / cam.width, H / cam.height])
    K = np.array([[fx * ratio[0], 0, (W - 1) / 2], [0, fy * ratio[1], (H - 1) / 2], [0, 0, 1.]])
    cams[cam.id] = cam._replace(width=W, height=H, params=np.r_[K[0, 0], K[1, 1], W / 2, H / 2])
    for i, im in list(ims.items()):
        ims[i] = im._replace(xys=im.xys * ratio)
    rw.write_model(cams, ims, pts, str(sp), '.bin')

    def task(n):
        with Image.open(raw / 'rgb' / n) as im:
            assert im.mode == 'RGB' and im.size == (w, h)
            im.resize((W, H)).save(rgb / n, compress_level=3)
        return n, digest(rgb / n)

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        hashes = dict(pool.map(task, names))
    test = names[::8]
    split = dict(scene='saltpond', train=[n for n in names if n not in test], test=test, hw=[H, W], K=K.tolist(),
               image_hashes=hashes, colmap_sha256={p.name: digest(p) for p in sp.glob('*.bin')}, n_sfm=len(pts),
               source_size=[w, h], camera_size=[cam.width, cam.height], seconds=time.time() - start)
    (out / 'split.json').write_text(json.dumps(split, indent=2))
    print('split', len(split['train']), len(test), 'size', W, H, flush=True)
