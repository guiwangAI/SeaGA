"""Inference only. A self-contained model contains static splats, shared residual atoms,
camera-local depth surfaces, a water field and the small head. No photographs or data paths."""

import ctypes as ct
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix

from seaga.gcds.consistency import imggrid
from seaga.io import load_tensor as read
from seaga.paths import NATIVE
from seaga.rendering.splat import Paint, network
from seaga.training.medium import Medium
from seaga.wptf.fusion import Detail
from seaga.wptf.weights import table

CP = ct.c_void_p


class LocalField:
    def __init__(self, state):
        assert state['schema'] == 1 and state['format'] == 'range_pq'
        self.hw = tuple(state['hw'])
        self.fx, self.fy, self.unit = state['fx'], state['fy'], state['unit']
        self.centers = state['centers'].numpy()
        self.poses = state['poses'].numpy()
        self.dictionary = state['codebook'].cuda()
        self.pages = state['pages'].pin_memory()
        self.transfer = torch.cuda.Stream()
        h, w = self.hw
        self.area = h * w
        self.patchsize = (h // 4) * (w // 4)
        assert self.pages.shape == (len(self.centers), self.area + 4 * self.patchsize)
        self.window = torch.empty((5, self.pages.shape[1]), device='cuda', dtype=torch.int32)
        self.rect = torch.empty((5, 14), device='cpu', dtype=torch.float32).numpy()
        self.rect[:, 12] = np.arange(5)
        self.last = None

    def lookup(self, pose):
        return self.table

    def select(self, pose):
        R, t, C = pose
        self.table, ix = table(self.poses, self.centers, self.unit, R, C)
        self.rect[:, :12] = self.table[:, :12]
        self.rect[:, 13] = self.table[:, 13]
        self.transfer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.transfer):
            for slot, id in enumerate(ix):
                if self.last is None or self.last[slot] != id:
                    self.window[slot].copy_(self.pages[int(id)], non_blocking=True)
            self.last = ix

        # The current window must not be overwritten until the previous draw completes.
    def ready(self):
        torch.cuda.current_stream().wait_stream(self.transfer)
        h, w = self.hw
        self.points = self.window[:, :self.area].contiguous()
        coeff = self.window[:, self.area:].view(torch.float16).reshape(5, 2, h // 4, w // 4, 4)
        self.patch = coeff[:, 0].contiguous().float()
        self.rim = coeff[:, 1].contiguous().float()


class Lookup:
    def __init__(self, field, net):
        self.bank, self.net = field, net
        self.bias = net.mean.flatten().contiguous()
        self.scale = net.sd.reciprocal().flatten().contiguous()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.fn = ct.CDLL(str(NATIVE / 'lookup.so')).project
        self.fn.argtypes = [CP, ct.c_int, ct.c_int, ct.c_float, ct.c_float] + [CP] * 9
        self.fn.restype = ct.c_int
        self.u = torch.empty((1, *field.hw, 32), dtype=torch.float16, device='cuda')
        net.c.half()

    def project(self, x, z, params):
        f = self.bank
        h, w = f.hw
        f.ready()
        ptr = [p.data_ptr() for p in [x, z, f.points, f.patch, f.dictionary]]
        err = self.fn(self.stream, w, h, f.fx, f.fy, *ptr, params.ctypes.data, self.bias.data_ptr(), self.scale.data_ptr(), self.u.data_ptr())
        if err:
            raise RuntimeError(err)
        return self.u.permute(0, 3, 1, 2)


class Scene(Detail):
    @torch.no_grad()
    def __init__(self, folder):
        self.bank = b = LocalField(read(folder / 'field.pt'))
        cfg = json.loads((folder / 'model.json').read_text())
        state = read(folder / 'cloud.pt')
        self.cloud = NS(**{k: v.cuda().contiguous() for k, v in state.items()})
        self.cloud.get_features = torch.empty_like(self.cloud.get_xyz)
        self.cloud.black = torch.zeros(3, device='cuda')
        self.splat = Paint()
        self.mat = m = Medium.__new__(Medium)
        nn.Module.__init__(m)
        m.kind = 'direct_dc_rel_prior_angle'
        m.unit = b.unit
        m.water = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 9))
        m.register_buffer('grid', imggrid(24, 32))
        m.register_buffer('center', torch.zeros(3))
        m.load_state_dict(read(folder / 'water.pt'))
        m.cuda().eval()
        xy = m.grid[..., :2]
        rr = xy.square().sum(-1, keepdim=True)
        rays = m.grid * m.grid.new_tensor([1 / b.fx, 1 / b.fy, 1.])
        dirs = F.normalize(torch.einsum('hwi,nij->nhwj', rays, rays.new_tensor(b.poses)), dim=-1)
        inp = torch.cat((dirs, dirs.square(), dirs * dirs.roll(1, -1), xy.expand_as(dirs[..., :2]), rr.expand_as(dirs[..., :1])), -1)
        out = m.water(inp)
        self.field = torch.cat([torch.sigmoid(out[..., :3]), F.softplus(out[..., 3:])], 3).permute(0, 3, 1, 2).contiguous()
        self.adjust = ct.CDLL(str(NATIVE / 'field.so')).confidence
        self.adjust.argtypes = [CP] * 3
        self.adjust.restype = ct.c_int
        self.projector = Lookup(b, network(folder / 'head.pt'))
        self.feats = 32
        self.mix = ct.CDLL(str(NATIVE / 'mix.so')).decode_texture
        self.mix.argtypes = [CP] + [ct.c_int] * 3 + [CP] * 7
        self.mix.restype = ct.c_int
        self.tune(folder / 'response.json', cfg['trust'])
        h, w = b.hw
        self.temp4 = torch.empty((h // 4, w // 4, 4), device='cuda')
        self.edge = ct.CDLL(str(NATIVE / 'rim.so')).extend
        self.edge.argtypes = 2 * [ct.c_int] + 3 * [ct.c_float] + 4 * [CP]
        self.edge.restype = ct.c_int
        self.proj = getProjectionMatrix(znear=.01, zfar=100., fovX=2 * math.atan(1 / b.fx), fovY=2 * math.atan(1 / b.fy)).T.cuda()

    def camera(self, R, t):
        b = self.bank
        h, w = b.hw
        a = np.eye(4, dtype=np.float32)
        a[:3, :3] = R
        a[:3, 3] = t
        av = torch.from_numpy(a.T).cuda()
        return MiniCam(w, h, 2 * math.atan(1 / b.fy), 2 * math.atan(1 / b.fx), .01, 100., av, av @ self.proj)

    def rim(self, y, *args):
        b = self.bank
        err = self.edge(*b.hw, b.fx, b.fy, 1. / b.unit, b.rim.data_ptr(), b.rect.ctypes.data, self.temp4.data_ptr(), y.data_ptr())
        if err:
            raise RuntimeError(err)
        return y

    @torch.no_grad()
    def draw(self, R, t):
        R, t = np.asarray(R), np.asarray(t).reshape(3)
        assert R.shape == (3, 3) and torch.cuda.current_stream().cuda_stream == 0
        pose = (R, t, -R.T @ t)
        self.bank.select(pose)
        c = self.camera(R, t)
        x, z = self.prepare(c, pose)
        y = self.blend(x, z, pose)
        return self.rim(y)


def load(folder):
    folder = Path(folder)
    if json.loads((folder / 'model.json').read_text()).get('cache'):
        from seaga.rendering.cache import Fast
        return Fast(folder)
    return Scene(folder)
