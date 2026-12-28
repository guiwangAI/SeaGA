"""Fused SeaGA water-field sampling and gradients for SaltPond.

After building the native libraries, run this module directly to check its
forward values and derivatives on synthetic inputs.
"""

import ctypes
import math

import torch

from seaga.paths import NATIVE

op = ctypes.CDLL(str(NATIVE / 'train_field.so')).train_field_view
ptr = ctypes.c_void_p
op.argtypes = [ptr, ctypes.c_int] + [ctypes.c_float] * 3 + [ptr] * 8
op.restype = ctypes.c_int


def launch(inputs, params, grad=None):
    xyz, dc, projected, center, field = inputs
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and dc.shape == (len(xyz), 1, 3)
    assert projected.shape == xyz.shape and center.shape == (3,) and field.shape == (9, 24, 32)
    assert all(x.is_contiguous() and x.device == xyz.device and x.dtype == torch.float32 for x in inputs)
    assert xyz.is_cuda and torch.cuda.current_device() == xyz.get_device()
    out = torch.empty_like(xyz)
    dg = torch.zeros_like(field) if grad is not None else None
    if grad is not None:
        assert grad.shape == out.shape and grad.device == xyz.device and grad.dtype == out.dtype
        grad = grad.contiguous()
    status = op(torch.cuda.current_stream().cuda_stream, len(xyz), *params,
              *[x.data_ptr() for x in inputs], None if grad is None else grad.data_ptr(),
              out.data_ptr(), None if dg is None else dg.data_ptr())
    if status:
        raise RuntimeError('train_field CUDA error ' + str(status))
    return out, dg


class Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xyz, dc, view, center, field, params):
        # Reuse the original cuBLAS matmul order. A one-ulp difference from a
        # hand-written dot product can move rays markedly at grazing angles.
        assert view.shape == (4, 4)
        projected = ((xyz - center) @ view[:3, :3]).contiguous()
        tensors = (xyz, dc, projected, center, field)
        ctx.save_for_backward(*tensors)
        ctx.params = params
        return launch(tensors, params)[0]

    @staticmethod
    def backward(ctx, grad):
        ddc, dw = launch(ctx.saved_tensors, ctx.params, grad)
        return None, ddc[:, None, :], None, None, dw, None


def residual(c, g, field, unit):
    params = math.tan(c.FoVx / 2), math.tan(c.FoVy / 2), unit
    return Direct.apply(g.get_xyz.detach(), g._features_dc, c.world_view_transform, c.camera_center.contiguous(), field, params)


def check():
    # Compare both gradients, including points behind the sensor and points
    # with no radiance contribution. No training or test data are required.
    import torch.nn.functional as F
    torch.manual_seed(0)
    device = 'cuda'
    n = 32771
    xyz = torch.randn(n, 3, device=device)
    dc = torch.randn(n, 1, 3, device=device, requires_grad=True)
    view = torch.eye(4, device=device)
    view[:3, :3] = torch.tensor([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]], device=device)
    center = torch.tensor([.47, -.24, -1.7], device=device)
    field = torch.rand(9, 24, 32, device=device, requires_grad=True)
    params = (.57, .42, 2.7)
    result = Direct.apply(xyz, dc, view, center, field, params)
    d = xyz - center
    v = d @ view[:3, :3]
    uv = v[:, :2] / (v[:, 2:].clamp_min(1.e-6) * d.new_tensor(params[:2]))
    water = F.grid_sample(field[None], uv[None, None], align_corners=False, padding_mode='border')[0, :, 0].T
    b, a, s = water.chunk(3, dim=1)
    dist = d.norm(dim=1, keepdim=True) / params[-1]
    target = (.28209479177387814 * dc[:, 0] + .5) * torch.exp(-a * dist) - b * torch.exp(-s * dist)
    grad = torch.randn_like(result)
    grad[::2] = 0
    got = torch.autograd.grad(result, (dc, field), grad)
    ref = torch.autograd.grad(target, (dc, field), grad)
    errors = []
    for name, out, truth in zip(['color', 'dc', 'field'], [result, *got], [target, *ref]):
        delta = out.detach() - truth.detach()
        relative = float(delta.norm() / truth.norm())
        worst = float(delta.abs().max())
        print(name, 'relative L2', relative, 'max', worst)
        errors.append((name, relative, worst))
    # Grid gradients are sums over points, with non-deterministic atomic order.
    for name, relative, worst in errors:
        assert relative < 2e-5 and worst < (1.e-4 if name == 'field' else 1.e-5), errors


if __name__ == '__main__':
    check()
