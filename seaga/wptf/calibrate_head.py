"""Fit shared band gains from the five training views reserved by the dev head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim

from seaga.io import js, load_tensor
from seaga.paths import SCENES as NAMES, SHARED, home, paths_for
from seaga.training.medium import sync
from seaga.wptf.bands import make
from seaga.wptf.train_head import HEADS, Router


def fit_curve():
    kind = HEADS['dev']
    head_dir = SHARED / 'heads/dev' / kind
    path = home(NAMES[0]) / head_dir
    record = js(path / 'training.json')
    net = Router(kind).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(load_tensor(path / 'weights.pt')['model'])
    net.eval()
    lp = LPIPS('vgg').cuda().eval().requires_grad_(False)
    data = []
    start = sync()
    with torch.no_grad():
        for n, v in record['validation']:
            assert [n, v] not in record['train']
            orig = paths_for(n).prepared / 'split.json'
            split = js(orig)
            assert v in split['train'] and v not in split['test']
            p = load_tensor(paths_for(n).features / (v + '.pt'))
            assert v not in p['train'] and p['name'] == v
            t = p['raw'].cuda().float()
            x = t[:3]
            y = net(t[None, :32])[0]
            data.append((x, make(x, t[3:6], y), t[32:]))
    assert len(data) == 5

    # Keep both broad components fixed and calibrate the six detail bands.
    reference = torch.tensor(js(Path(__file__).with_name('initial_response.json'))['weights'], device='cuda')
    mask = reference.new_tensor([1., 1., 1., 0., 1., 1., 1., 0.])
    weights = nn.Parameter(reference.clone())

    def vector():
        return weights * mask + reference * (1 - mask)

    opt = torch.optim.LBFGS([weights], line_search_fn='strong_wolfe')
    hist = []

    def closure():
        opt.zero_grad()
        loss = 0
        for x, vec, gt in data:
            im = (x + (vector()[:, None, None, None] * vec).sum(0)).clamp(0, 1)
            err = ((im - gt).square().mean().log() + (1 - ssim(im, gt)).log()
                   + lp(im[None] * 2 - 1, gt[None] * 2 - 1).mean().log())
            (err / len(data)).backward()
            loss += err.detach() / len(data)
        hist.append(float(loss))
        print(len(hist), round(float(loss), 5), np.round(weights.detach().cpu().numpy(), 3), flush=True)
        return loss

    opt.step(closure)
    assert torch.isfinite(weights).all()
    out = dict(weights=vector().detach().cpu().tolist(), labels=record['validation'],
               kind=kind, history=hist, seconds=sync() - start)
    for root in dict.fromkeys([home(NAMES[0]), home('saltpond')]):
        target = root / head_dir / 'detail.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit_curve()
