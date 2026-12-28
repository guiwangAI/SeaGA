"""Skip tiles outside the splat's alpha support. One cached scratch arena per scene."""

import ctypes
import math

import torch


class Painter:
    def __init__(self, library):
        self.fn = library.paint
        cp = ctypes.c_void_p
        self.fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float] * 2 + [cp] * 12
        self.fn.restype = ctypes.c_int
        self.cache = [None] * 3
        self.ptr = (cp * 3)()
        self.cap = (ctypes.c_size_t * 3)()

    def __call__(self, c, g, bg):
        assert torch.cuda.current_stream().cuda_stream == 0
        h, w = c.image_height, c.image_width
        im = torch.empty(3, h, w, device='cuda')
        inv = torch.empty(1, h, w, device='cuda')
        fields = (bg, g.get_xyz, g.get_features, g.get_opacity, g.cov, c.world_view_transform.contiguous(), c.full_proj_transform.contiguous(), c.camera_center.contiguous(), im, inv)
        assert all(f.is_contiguous() and f.is_cuda and f.dtype == torch.float32 for f in fields)
        args = [f.data_ptr() for f in fields]
        while True:
            code = self.fn(len(g.get_xyz), w, h, math.tan(c.FoVx / 2), math.tan(c.FoVy / 2), *args, self.ptr, self.cap)
            if code == 0:
                break
            if code not in [1, 2, 3]:
                raise RuntimeError(code)
            i = code - 1
            self.cache[i] = torch.empty(self.cap[i], dtype=torch.uint8, device='cuda')
            self.ptr[i] = self.cache[i].data_ptr()
        return im, inv
