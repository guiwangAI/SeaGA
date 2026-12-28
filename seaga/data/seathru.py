"""Undistort SeaThru-NeRF images into a centered pinhole camera and split the views."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from utils import read_write_model as rw

from seaga.io import sha as digest


def prepare(source, target):
    begin = time.monotonic()
    sparse = source / 'sparse' / '0'
    cams, ims, pts = rw.read_model(str(sparse), '.bin')
    assert len(cams) == 1
    cam = next(iter(cams.values()))
    assert cam.model == 'OPENCV'
    w, h = cam.width, cam.height
    fx, fy, cx, cy, *dist = cam.params
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    D = np.array(dist)
    # COLMAP uses pixel centers at n+.5, OpenCV at n.
    K[:2, 2] -= .5
    for factor in np.arange(1, 1.10, .002):
        new = np.array([[fx * factor, 0, (w - 1) / 2], [0, fy * factor, (h - 1) / 2], [0, 0, 1.]])
        mx, my = cv2.initUndistortRectifyMap(K, D, None, new, (w, h), cv2.CV_32FC1)
        if mx.min() >= 0 and my.min() >= 0 and mx.max() <= w - 1 and my.max() <= h - 1:
            break
    else:
        raise ValueError('invalid undistortion area')
    names = sorted(i.name for i in ims.values())
    assert len(set(names)) == len(ims) and all(Path(n).name == n for n in names)
    assert {p.name for p in (source / 'images_wb').glob('*.png')} == set(names)
    test = names[::8]
    train = [n for n in names if n not in test]
    out = target / 'images'
    model = target / 'sparse' / '0'
    out.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for i, im in ims.items():
        path = source / 'images_wb' / im.name
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert img.shape == (h, w, 3) and img.dtype in [np.uint8, np.uint16]
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        if img.dtype == np.uint16:
            img = np.rint(img / 257.).astype(np.uint8)
        if not cv2.imwrite(str(out / im.name), img, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(f'Failed to write {out / im.name}')
        hashes[im.name] = digest(out / im.name)
        xy = cv2.undistortPoints((im.xys - .5).reshape(-1, 1, 2), K, D, P=new).reshape(-1, 2) + .5
        ims[i] = im._replace(xys=xy)
    cams[cam.id] = cam._replace(model='PINHOLE', params=np.array([new[0, 0], new[1, 1], w / 2, h / 2]))
    rw.write_model(cams, ims, pts, str(model), '.bin')
    result = dict(scene=source.name, train=train, test=test, hw=[h, w], K=new.tolist(), image_hashes=hashes,
                colmap_sha256={f.name: digest(f) for f in model.glob('*.bin')}, n_sfm=len(pts),
                seconds=time.monotonic() - begin)
    (target / 'split.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(source.name, len(train), len(test), len(pts), factor, flush=True)
