"""Real-time water transport on splats. Bank contains training views only."""

import ctypes
from pathlib import Path

import torch
from torch import nn

from scene.gaussian_model import GaussianModel
from utils.sh_utils import SH2RGB

from seaga.gcds.consistency import imggrid
from seaga.io import js, load_tensor
from seaga.paths import NATIVE
from seaga.rendering.rasterizer import Painter
from seaga.training.medium import Medium, sensor
from seaga.wptf.projection import Static


class Paint(Painter):
    def __init__(self):
        src = ctypes.CDLL(str(NATIVE / 'surface.so'))
        super().__init__(src)
        p = ctypes.c_void_p
        self.fill = src.emission
        self.fill.argtypes = [ctypes.c_int] + 3 * [ctypes.c_float] + 6 * [p]
        self.fill.restype = ctypes.c_int

    def run(self, c, cloud, model, field):
        view = c.world_view_transform.contiguous()
        attrs = [cloud.get_xyz, c.camera_center, view, cloud.rgb, field, cloud.get_features]
        tx, ty, _ = sensor(c)
        assert all(x.dtype == torch.float32 and x.is_cuda and x.is_contiguous() for x in attrs)
        err = self.fill(len(cloud.get_xyz), tx, ty, model.unit, *[x.data_ptr() for x in attrs])
        if err:
            raise RuntimeError(err)
        return self(c, cloud, cloud.black)


def network(path):
    model = load_tensor(path)
    state = model['model']
    net = nn.Module()
    net.kind = model['kind']
    ids = sorted(set(int(k.split('.')[1]) for k in state if k.startswith('c.')))
    block = []
    for i in ids:
        w = state['c.%d.weight' % i]
        block.append(nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1))
        if i != ids[-1]:
            block.append(nn.SiLU())
    net.c = nn.Sequential(*block)
    for k in ['mean', 'sd', 'delta']:
        net.register_buffer(k, torch.empty_like(state[k]))
    net.load_state_dict(state)
    return net.eval().cuda().to(memory_format=torch.channels_last)


class CloudRenderer:
    @torch.no_grad()
    def __init__(self, folder):
        folder = Path(folder)
        self.info = info = js(folder / 'model.json')
        assert 'direct' in info['kind'] and info['degree'] == 0
        self.g = GaussianModel(3)
        self.g.load_ply(str(folder / 'point_cloud.ply'))
        self.mat = Medium.__new__(Medium)
        nn.Module.__init__(self.mat)
        self.mat.kind = info['kind']
        self.mat.unit = js(folder / 'unit.json')['unit']
        self.mat.water = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 9))
        self.mat.register_buffer('grid', imggrid(24, 32))
        self.mat.register_buffer('center', torch.zeros(3))
        self.mat.load_state_dict(load_tensor(folder / 'water.pt'))
        self.mat = self.mat.cuda().eval()
        self.cloud = Static(self.g)
        self.cloud.get_features = torch.empty_like(self.g.get_xyz)
        self.cloud.black = torch.zeros(3, device='cuda')
        self.cloud.rgb = SH2RGB(self.g._features_dc[:, 0]).contiguous()
        self.splat = Paint()
