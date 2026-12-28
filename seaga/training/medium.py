"""View-dependent underwater image formation and geometry checkpointing."""

import json
import math
import time
from argparse import ArgumentParser

import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from torch import nn
from torch.nn import functional as F

from arguments import OptimizationParams
from utils.sh_utils import SH2RGB

from seaga.gcds.consistency import imggrid

KIND = 'direct_dc_rel_prior_angle'


def sensor(c):
    return [math.tan(c.FoVx / 2), math.tan(c.FoVy / 2), 1.]


def config():
    parser = ArgumentParser()
    return OptimizationParams(parser).extract(parser.parse_args([]))


class Medium(nn.Module):
    settings_type = GaussianRasterizationSettings
    rasterizer_type = GaussianRasterizer

    def __init__(self, d, kind):
        super().__init__()
        if kind != KIND:
            raise ValueError(f'Expected {KIND} for SeaGA, got {kind!r}')
        self.kind = kind
        self.unit = d.g['depth_scale']
        self.register_buffer('grid', imggrid(24, 32))
        center = np.mean([d.camera(v)[2] for v in d.tr], 0)
        self.register_buffer('center', torch.as_tensor(center, dtype=torch.float32, device='cuda'))
        self.water = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 9)
        )
        nn.init.zeros_(self.water[-1].weight)
        nn.init.constant_(self.water[-1].bias, -1)

    def water_features(self, c):
        p = self.grid
        ab = p * p.new_tensor(sensor(c))
        rays = F.normalize(ab @ c.world_view_transform[:3, :3].T, dim=-1)
        xy = p[:, :, :2]
        r = xy.square().sum(-1, keepdim=True)
        return torch.cat((rays, rays.square(), rays * rays.roll(1, -1), xy, r), -1)

    def field(self, c):
        m = self.water(self.water_features(c))
        field = torch.cat((torch.sigmoid(m[:, :, :3]), F.softplus(m[:, :, 3:])), 2)
        return field.permute(2, 0, 1).contiguous()

    def colors(self, c, g, field):
        with torch.no_grad():
            delta = g.get_xyz - c.camera_center
            vec = delta @ c.world_view_transform[:3, :3]
            coord = vec[:, :2] / (vec[:, 2:].clamp_min(1e-6) * delta.new_tensor(sensor(c)[:2]))
            path = delta.norm(dim=1, keepdim=True) / self.unit
        water = F.grid_sample(
            field[None], coord[None, None], align_corners=False, padding_mode='border'
        )[0, :, 0].T
        b, a, s = water.split(3, 1)
        j = SH2RGB(g._features_dc[:, 0])
        return (j * torch.exp(-a * path) - b * torch.exp(-s * path)).contiguous()

    def forward(self, c, g, degree=0):
        if degree != 0:
            raise ValueError('SeaGA uses DC colors only')
        field = self.field(c)
        colors = self.colors(c, g, field)
        xy = torch.zeros_like(g.get_xyz, requires_grad=True)
        cfg = self.settings_type(
            image_height=c.image_height, image_width=c.image_width,
            tanfovx=math.tan(c.FoVx / 2), tanfovy=math.tan(c.FoVy / 2),
            bg=self.center.new_zeros(3), scale_modifier=1.,
            viewmatrix=c.world_view_transform, projmatrix=c.full_proj_transform,
            sh_degree=0, campos=c.camera_center, prefiltered=False, debug=False,
            antialiasing=False,
        )
        out, radii, inv = self.rasterizer_type(raster_settings=cfg)(
            means3D=g.get_xyz, means2D=xy, colors_precomp=colors,
            opacities=g.get_opacity, scales=g.get_scaling, rotations=g.get_rotation,
        )
        back = F.interpolate(field[None, :3], out.shape[1:], mode='bilinear', align_corners=False)[0]
        return out + back, inv, xy, radii


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def store_cloud(d, g, model, it, info):
    destdir = d.paths.geometry(d.phase)
    destdir.mkdir(exist_ok=True, parents=True)
    g.save_ply(str(destdir / 'point_cloud.ply'))
    torch.save(model.state_dict(), destdir / 'water.pt')
    info.update(points=len(g.get_xyz), iteration=it, peak=torch.cuda.max_memory_allocated() / 2**20, degree=0)
    (destdir / 'unit.json').write_text(json.dumps(dict(unit=d.g['depth_scale'])))
    (destdir / 'model.json').write_text(json.dumps(info, indent=2))
