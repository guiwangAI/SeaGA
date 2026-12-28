"""Extract WPTF features on training views withheld from auxiliary geometry fitting."""

import json
import sys
from types import SimpleNamespace

import torch
from torch import nn

from utils.loss_utils import ssim

from seaga.data.camera import cam
from seaga.data.scene import Data
from seaga.evaluation.timing import clear
from seaga.io import js, load_tensor, sha
from seaga.rendering.water import Supported
from seaga.training.medium import sync
from seaga.wptf.projection import Bank, Project


def source(d):
    """Check split membership and depth units before loading geometry."""
    src = d.paths.geometry(d.phase)
    info = js(src / 'model.json')
    assert info['train'] == d.tr and info['split'] == sha(d.raw / 'split.json')
    assert js(src / 'unit.json')['unit'] == d.g['depth_scale']
    return src


def bank_path(d):
    """Build the development subset once, using its own training cameras and depth units."""
    full = d.paths.bank('final')
    if not d.dev:
        return full
    dest = d.paths.bank('dev')
    if dest.is_file():
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    data = load_tensor(full)
    indices = [data['names'].index(v) for v in d.tr]
    data['names'] = d.tr
    for key in ('images', 'poses', 'centers'):
        data[key] = data[key][indices]
    data['unit'] = d.g['depth_scale']
    fields = []
    for view in d.tr:
        item = load_tensor(d.paths.stereo('dev') / (view + '.pt'))
        assert set(item['neighbors']) <= set(d.tr)
        fields.append((item['disp'][0].float() / data['unit']).half())
    data['inv'] = torch.stack(fields)
    temp = dest.with_suffix('.pt.part')
    torch.save(data, temp)
    temp.replace(dest)
    return dest


@torch.no_grad()
def extract(n):
    d = Data(n, 'dev')
    src = source(d)
    model = Supported(src)
    model.bank = Bank(bank_path(d))
    assert model.bank.names == d.tr and not set(d.tr) & set(d.held + d.meta['test'])
    assert model.bank.unit == d.g['depth_scale'], 'Use a fresh SeaGA development cache'
    model.attach()
    ident = SimpleNamespace(mean=torch.zeros(32, device='cuda'), sd=torch.ones(32, device='cuda'), c=nn.Identity())
    raw = Project(model.bank, ident)
    dst = d.paths.features
    dst.mkdir(parents=True, exist_ok=True)
    print(n, 'loading', len(d.held), flush=True)
    start = sync()
    for v in d.held:
        assert v not in d.meta['test'] and v not in d.tr
        c, p = cam(d, v), d.camera(v)
        x, z = model.prepare(c, p)
        a = raw.project(x, z, model.bank.lookup(p))[0]
        assert (x - a[:3]).abs().max() < 1e-3 and torch.isfinite(a).all()
        assert a[24:29].min() >= 0 and a[24:29].max() <= 1
        y = d.rgb(v)
        tensor = torch.cat([a, y.half()], 0).contiguous().cpu()
        torch.save(dict(raw=tensor, train=d.tr, name=v, split=sha(d.raw / 'split.json')), dst / (v + '.pt'))
        print(v, round(float(a[24:29].float().mean()), 4), [round(float(ssim(t, y)), 6) for t in (x, (x + a[3:6]).clamp(0, 1), (x + a[29:32]).clamp(0, 1))])
    summary = dict(name=n, source=str(src), views=d.held, unit=d.g['depth_scale'], seconds=sync() - start)
    (dst / 'info.json').write_text(json.dumps(summary, indent=2))
    print('done', n, summary['seconds'])


if __name__ == '__main__':
    for n in sys.argv[1:]:
        extract(n)
        clear()
