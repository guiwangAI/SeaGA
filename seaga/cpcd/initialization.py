"""Initialize Gaussians from the union of SfM points and covisible block seeds."""

from types import SimpleNamespace

import numpy as np

from scene.dataset_readers import fetchPly
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud


def init_cloud(d, extent, *, storage_degree=3):
    """Combine COLMAP and block seeds. Only DC colors enter the renderer.

    The standard writer expects degree-3 storage. The SaltPond writer pads the
    unused coefficients on the CPU, so its training tensors only store DC.
    """
    seed = fetchPly(str(d.raw / 'sparse/0/points3D.ply'))
    with np.load(d.cache / 'graph.npz') as graph:
        pts = graph['seeds']
        xyz = np.vstack([seed.points, pts[:, :3]])
        rgb = np.vstack([seed.colors, pts[:, 3:]])
    cloud = BasicPointCloud(points=xyz, colors=rgb, normals=np.zeros_like(xyz))
    cameras = [SimpleNamespace(image_name=v) for v in d.tr]
    g = GaussianModel(storage_degree)
    g.create_from_pcd(cloud, cameras, extent)
    return g
