"""Convert one calibrated COLMAP camera into the 3DGS convention."""

import numpy as np
import torch

from scene.cameras import MiniCam
from utils.graphics_utils import focal2fov, getWorld2View2, getProjectionMatrix


def cam(d, v):
    h, w = d.meta['hw']
    K = np.array(d.meta['K'])
    x, y = focal2fov(K[0, 0], w), focal2fov(K[1, 1], h)
    R, t, _ = d.camera(v)
    a = torch.tensor(getWorld2View2(R.T, t)).T.cuda()
    b = getProjectionMatrix(znear=.01, zfar=100., fovX=x, fovY=y).T.cuda()
    return MiniCam(w, h, y, x, .01, 100., a, a[None].bmm(b[None])[0])
