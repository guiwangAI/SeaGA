"""A bounded device cache, analytic camera transform and a captured low-res water network."""

import ctypes as ct
import math
from types import SimpleNamespace as NS

import numpy as np
import torch

from seaga.paths import NATIVE
from seaga.rendering.renderer import Scene, Lookup, LocalField
from seaga.wptf.weights import table


class Cache(LocalField):
    @torch.no_grad()
    def optimize(self):
        total = len(self.centers)
        # 256 MiB working budget for keeping a whole small surface on the device.
        # For a larger model keep exactly the five visible charts.
        small = (self.area + 8 * self.patchsize) * total * 4 <= 256 * 2**20
        n = total if small else 5
        h, w = self.hw
        self.points = torch.empty((n, self.area), device='cuda', dtype=torch.int32)
        self.patch = torch.empty((n, h // 4, w // 4, 4), device='cuda')
        self.rim = torch.empty_like(self.patch)
        self.cache = {}
        if small:
            for j in range(total):
                self.install(j, j)
            del self.pages, self.window
        self.resident = small

    def install(self, slot, idx):
        h, w = self.hw
        buf = self.window[slot % 5]
        buf.copy_(self.pages[idx], non_blocking=True)
        self.points[slot].copy_(buf[:self.area])
        lo, edge = buf[self.area:].view(torch.float16).reshape(2, h // 4, w // 4, 4)
        self.patch[slot].copy_(lo)
        self.rim[slot].copy_(edge)
        self.cache[idx] = slot

    def select(self, pose):
        R, _, C = pose
        self.table, ids = table(self.poses, self.centers, self.unit, R, C)
        texture = self.table
        from seaga.wptf.weights import balance

        if self.policy == "sampling":
            # Fade extrapolation beyond a 32-pixel low-frequency cell.
            dist = (self.centers[ids] - C) / self.unit
            h, w = self.hw
            pixels = np.linalg.norm((dist @ R[:2].T) * [self.fx * w / 2, self.fy * h / 2], axis=1)
            self.reliability = min(1., (32 / max(float(pixels[0]), 1.)) ** 2)
            src = texture[:, 13].copy()
            balance(texture, ids, self.centers, self.unit, C)
            texture[:, 13] *= src.sum() / texture[:, 13].sum()
            texture[:, 13] = src + self.reliability * (texture[:, 13] - src)
        elif self.policy == "center":
            # Both calibration passes use center weights.
            balance(texture, ids, self.centers, self.unit, C)
        elif self.policy != "distance":
            raise ValueError(f"Unexpected SeaGA camera policy: {self.policy}")
        if self.resident:
            self.rect = texture
            return
        self.rect[:] = texture
        self.cache = {i: self.cache[i] for i in ids if i in self.cache}
        free = [j for j in range(5) if j not in self.cache.values()]
        self.transfer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.transfer):
            for j, i in enumerate(ids):
                if i not in self.cache:
                    self.install(free.pop(), i)
                self.rect[j, 12] = self.cache[i]

    def ready(self):
        if not self.resident:
            torch.cuda.current_stream().wait_stream(self.transfer)


class Index(Lookup):
    def project(self, x, z, params):
        return super().project(x, z, self.bank.rect)


class Fast(Scene):
    @torch.no_grad()
    def __init__(self, folder):
        super().__init__(folder)
        self.bank.__class__ = Cache
        import json
        self.bank.policy = json.loads((folder / 'model.json').read_text()).get('policy', 'distance')
        self.bank.optimize()
        if self.bank.policy == 'sampling':
            record = json.loads((folder / 'response.json').read_text())
            self.uncertain = np.array(record['sparse'], dtype=np.float32)
            self.certain = self.coef.copy()
        op = self.projector
        op.__class__ = Index
        kernel = 'resident.so'
        fn = ct.CDLL(str(NATIVE / kernel)).project
        fn.argtypes = op.fn.argtypes
        fn.restype = ct.c_int
        op.fn = fn
        self.proj = self.proj.contiguous()
        self.posebuf = torch.zeros((5, 4), device='cuda')
        b = self.bank
        h, w = b.hw
        self.view = NS(image_width=w, image_height=h, FoVx=2 * math.atan(1 / b.fx), FoVy=2 * math.atan(1 / b.fy),
                    world_view_transform=self.posebuf[:4], camera_center=self.posebuf[4, :3])
        self.capture()
        self.renderer(json.loads((folder / 'model.json').read_text()).get('raster', 'original'))

    def renderer(self, mode):
        if mode not in ("original", "warp"):
            raise ValueError(f"Unexpected SeaGA rasterizer: {mode}")
        dll = NATIVE / "surface.so" if mode == "original" else NATIVE / "raster_warp.so"
        mod = ct.CDLL(str(dll))
        self.splat.fn, fn = mod.paint, self.splat.fn
        self.splat.fn.argtypes = fn.argtypes
        self.splat.fn.restype = ct.c_int

    def capture(self):
        # Record the small per-ray field evaluation. No output image is cached.
        c = self.view
        p = self.mat.grid
        sensors = p * p.new_tensor([math.tan(c.FoVx / 2), math.tan(c.FoVy / 2), 1.])
        xy = p[:, :, :2]
        rr = xy.square().sum(-1, keepdim=True)
        # CUDA graph uses raw pointers to constants prepared outside capture.
        self.constants = (sensors, xy, rr)

        def field():
            rays = torch.nn.functional.normalize(sensors @ c.world_view_transform[:3, :3].T, dim=-1)
            x = torch.cat([rays, rays.square(), rays * rays.roll(1, -1), xy, rr], -1)
            m = self.mat.water(x)
            f = torch.cat((m[:, :, :3].sigmoid(), torch.nn.functional.softplus(m[:, :, 3:])), 2)
            return c.world_view_transform @ self.proj, f.permute(2, 0, 1).contiguous()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.posebuf[:4].copy_(torch.eye(4, device='cuda'))
            for _ in range(3):
                field()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            c.full_proj_transform, self.result = field()
        self.mat.field = lambda cam, result = self.result:result

    def camera(self, R, t):
        if self.bank.policy == 'sampling':
            self.coef[:] = self.uncertain + self.bank.reliability * (self.certain - self.uncertain)
        a = np.zeros((5, 4), dtype=np.float32)
        a[:3, :3] = R.T
        a[3, :3] = t
        a[3, 3] = 1
        a[4, :3] = -R.T @ t
        self.posebuf.copy_(torch.from_numpy(a), non_blocking=True)
        self.graph.replay()
        return self.view
