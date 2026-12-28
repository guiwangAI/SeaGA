"""Read the prepared training split and validate its CPCD graph."""

import numpy as np
import torch
from PIL import Image

from utils import read_write_model as rw

from seaga.io import js, sha
from seaga.paths import paths_for


def load_rgb(p):
    with Image.open(p) as f:
        return torch.from_numpy(np.asarray(f).copy()).cuda().permute(2, 0, 1).float() / 255


class Data:
    """Training cameras, active views (tr) and views withheld for evaluation (held)."""

    def __init__(self, n, phase):
        self.phase = phase
        self.name = n
        self.dev = phase == 'dev'
        assert phase in ['dev', 'final']
        self.paths = paths_for(n)
        self.raw = self.paths.prepared
        self.meta = js(self.raw / 'split.json')
        self.cache = self.paths.graph(phase)
        self.g = js(self.cache / 'graph.json')
        self.held = self.meta['train'][3::8] if self.dev else self.meta['test']
        self.tr = [v for v in self.meta['train'] if v not in self.held]
        assert self.tr == self.g['train'] and not (set(self.tr) & set(self.held + self.meta['test']))
        assert self.g['split_sha256'] == sha(self.raw / 'split.json')
        self.cams = {v.name: v for v in rw.read_images_binary(self.raw / 'sparse/0/images.bin').values()}

    def rgb(self, name):
        path = self.raw / 'images' / name
        assert sha(path) == self.meta['image_hashes'][name]
        return load_rgb(path)

    def support(self, name):
        assert name in self.tr
        return self.rgb(name)

    def camera(self, name):
        c = self.cams[name]
        rot = c.qvec2rotmat()
        return rot, c.tvec, -rot.T @ c.tvec
