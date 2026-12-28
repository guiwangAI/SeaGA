"""Decode 32 features into RGB and apply the water-aware frequency response."""

import ctypes

import numpy as np
import torch

from seaga.io import js
from seaga.paths import NATIVE
from seaga.rendering.water import Supported


class Detail(Supported):
    def support(self, c, pose):
        self.query = super().support(c, pose)
        return self.query

    def blend(self, x, z, pose):
        op = self.projector
        u = op.project(x, z, self.bank.lookup(pose))
        r = op.net.c(u)
        out = torch.empty_like(x)
        nf = self.feats
        assert r.stride(1) == 1 and r.shape[1] == 4 and nf == 32
        assert r.is_contiguous(memory_format=torch.channels_last) and u.is_contiguous(memory_format=torch.channels_last)
        assert r.dtype == u.dtype == torch.float16 and x.dtype == torch.float32 and x.is_contiguous()
        args = [x, op.u, r, op.net.mean, op.net.sd, op.net.delta, out]
        err = self.mix(op.stream, x.shape[1] * x.shape[2], nf, r.shape[1], *[a.data_ptr() for a in args])
        if err:
            raise RuntimeError(err)
        # Calibration also needs the uncorrected residual for frequency fitting.
        if self.response is None:
            return out
        dst = torch.empty_like(x)
        params = [x, out, op.u, op.net.mean, op.net.sd, *self.temp]
        err = self.response(
            *self.bank.hw, *[t.data_ptr() for t in params], self.coef.ctypes.data,
            dst.data_ptr(), self.bank.fx, self.bank.fy, self.mat.unit, self.trust,
            z.data_ptr(), self.query.data_ptr(), self.field.data_ptr(),
            self.bank.table.ctypes.data, None,
        )
        if err:
            raise RuntimeError(err)
        return dst

    def tune(self, record, trust):
        self.coef = np.array(js(record)["weights"], dtype=np.float32)
        assert self.coef.shape == (8,) and np.isfinite(self.coef).all()
        h, w = self.bank.hw
        self.temp = [
            torch.empty((3, (h + i - 1) // i, (w + i - 1) // i, 2), device="cuda")
            for i in (8, 32)
        ]
        self.trust = trust
        self.response = ctypes.CDLL(str(NATIVE / 'water.so')).radiometric
        self.response.argtypes = (
            [ctypes.c_int] * 2 + [ctypes.c_void_p] * 9
            + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 5
        )
        self.response.restype = ctypes.c_int
        return self
