"""Blockwise water-field interpolation for arbitrary camera poses."""

import ctypes

import torch
from torch.nn import functional as F

from seaga.paths import NATIVE
from seaga.rendering.splat import CloudRenderer


class Supported(CloudRenderer):
    @torch.no_grad()
    def attach(self):
        assert 'angle' in self.mat.kind
        p = self.mat.grid
        xy = p[..., :2]
        rr = xy.square().sum(-1, keepdim=True)
        sensors = p * p.new_tensor([1. / self.bank.fx, 1. / self.bank.fy, 1.])
        R = p.new_tensor(self.bank.poses)
        dirs = F.normalize(torch.einsum('hwi,nij->nhwj', sensors, R), dim=-1)
        inp = torch.cat((dirs, dirs.square(), dirs * dirs.roll(1, -1),
                       xy.expand_as(dirs[..., :2]), rr.expand_as(dirs[..., :1])), -1)
        m = self.mat.water(inp)
        self.field = torch.cat((torch.sigmoid(m[..., :3]), F.softplus(m[..., 3:])), 3).permute(0, 3, 1, 2).contiguous()
        self.adjust = ctypes.CDLL(str(NATIVE / 'field.so')).confidence
        self.adjust.argtypes = [ctypes.c_void_p] * 3
        self.adjust.restype = ctypes.c_int
        return self

    def support(self, c, pose):
        table = self.bank.lookup(pose)
        target = self.mat.field(c)
        assert target.is_contiguous() and target.shape == (9, 24, 32)
        assert self.field.dtype == target.dtype == torch.float32
        assert torch.cuda.current_stream().cuda_stream == 0
        err = self.adjust(self.field.data_ptr(), table.ctypes.data, target.data_ptr())
        if err:
            raise RuntimeError(err)
        return target

    def prepare(self, c, pose):
        c.camera_center = c.camera_center.contiguous()
        field = self.support(c, pose)
        im, z = self.splat.run(c, self.cloud, self.mat, field)
        im.add_(F.interpolate(field[None, :3], im.shape[1:], mode="bilinear", align_corners=False)[0])
        return im.clamp_(0, 1), z
