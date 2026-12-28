"""Training camera bank, fixed 32-channel feature projector and cloud buffers."""

import ctypes

import numpy as np
import torch

from seaga.paths import NATIVE

eps = torch.finfo(torch.float32).eps


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class Bank:
    def __init__(self, path):
        data = read(path)
        self.__dict__.update(data)
        self.images = data['images'].cuda()
        self.inv = data['inv'].cuda()
        self.poses = data['poses'].numpy()
        self.centers = data['centers'].numpy()
        self.table = np.empty((5, 14), np.float32)

    def lookup(self, pose):
        R, t, C = pose
        delta = self.centers - C
        d = (np.linalg.norm(delta, axis=1) + np.linalg.norm(delta + self.unit * (self.poses[:, 2] - R[2]), axis=1)) / self.unit
        idx = np.argsort(d, kind='stable')[:5]
        a = self.table
        S = self.poses[idx]
        m = a[:, :12].reshape(5, 3, 4)
        m[:, :, :3] = S @ R.T
        m[:, :, 3] = -(S @ delta[idx, :, None])[:, :, 0]
        a[:, 12] = idx
        a[:, 13] = 1 / np.maximum(d[idx]**2, eps)
        return a


class Project:
    def __init__(self, bank, net):
        self.bank = bank
        self.net = net
        self.bias = net.mean.flatten().contiguous()
        self.scale = net.sd.reciprocal().flatten().contiguous()
        kernel = NATIVE / 'project.so'
        self.fn = ctypes.CDLL(str(kernel)).project
        cp = ctypes.c_void_p
        self.fn.argtypes = [cp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float] + [cp] * 8
        self.fn.restype = ctypes.c_int
        self.stream = torch.cuda.current_stream().cuda_stream
        h, w = bank.hw
        self.u = torch.empty(1, h, w, 32, dtype=torch.float16, device='cuda')
        self.net.c.half()

    def project(self, x, z, params):
        bank = self.bank
        h, w = bank.hw
        result = self.fn(self.stream, w, h, bank.fx, bank.fy, x.data_ptr(), z.data_ptr(), bank.images.data_ptr(), bank.inv.data_ptr(),
           params.ctypes.data, self.bias.data_ptr(), self.scale.data_ptr(), self.u.data_ptr())
        if result:
            raise RuntimeError(result)
        return self.u.permute(0, 3, 1, 2)


class Static:
    def __init__(self, g):
        self.get_features = g.get_features.contiguous()
        self.get_xyz = g.get_xyz.detach()
        self.get_opacity = g.get_opacity.contiguous()
        self.active_sh_degree = g.active_sh_degree
        self.cov = g.get_covariance().contiguous()
