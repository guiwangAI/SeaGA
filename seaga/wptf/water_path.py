"""Estimate the block water correction on held-out training views."""

import json
import sys

import numpy as np
import torch

from seaga.data.camera import cam
from seaga.data.scene import Data
from seaga.evaluation.timing import clear
from seaga.io import load_tensor, sha
from seaga.training.medium import KIND, Medium
from seaga.wptf.correspondences import LinkSet, residual, sample
from seaga.wptf.features import source


@torch.no_grad()
def estimate_trust(name):
    """Compare cross-view residuals at different relative light path lengths."""
    d = Data(name, 'dev')
    alltrain = Data(name, 'final')
    assert set(d.held).isdisjoint(alltrain.held)
    assert set(d.held + d.tr) == set(alltrain.tr)
    views = {v: cam(alltrain, v) for v in alltrain.tr}
    links = LinkSet(alltrain, views, {v: alltrain.support(v) for v in alltrain.tr})
    # Both endpoints are expressed in the scale used by the 7k models.
    scale = alltrain.g['depth_scale'] / d.g['depth_scale']
    model = Medium(d, KIND).cuda()
    model.load_state_dict(load_tensor(source(d) / 'water.pt'))
    field = {v: model.field(c) for v, c in views.items()}
    entries = []
    for v in d.held:
        for n, u, t, a, b, x, y, w, q in links.link[v]:
            if n not in d.tr:
                continue
            gap = ((a - b).abs() / (a + b)).flatten()
            hi = gap > gap.median()
            errs = {'raw': (x - y).abs().mean(1) / (2**.5)}
            i, j = sample(field[v], u), sample(field[n], t)
            r = residual(x, y, i, j, a * scale, b * scale)
            errs['aux'] = r.abs().mean(1)
            for part, keep in [('all', torch.ones_like(hi)), ('low', ~hi), ('high', hi)]:
                assert keep.any()
                row = dict(view=v, neighbor=n, group=part, count=int(keep.sum()), avg_gap=float(gap[keep].mean()))
                for tag, e in errs.items():
                    row[tag] = float(e[keep].mean())
                    assert np.isfinite(row[tag])
                entries.append(row)
    assert {r['view'] for r in entries} == set(d.held)
    results = {}
    for part in ['all', 'low', 'high']:
        rows = [r for r in entries if r['group'] == part]
        results[part] = {k: np.average([r[k] for r in rows], weights=[r['count'] for r in rows]) for k in ('avg_gap', 'raw', 'aux')}
        results[part]['count'] = sum(r['count'] for r in rows)
    folder = d.paths.diagnostics
    folder.mkdir(parents=True, exist_ok=True)
    out = dict(scene=name, scale=scale, split=sha(d.raw / 'split.json'),
               held=d.held, mean=results, edges=entries)
    (folder / 'coherence.json').write_text(json.dumps(out, indent=2))
    r = results['all']
    trust = max(0., 1. - r['aux'] / max(r['raw'], 1.e-20))
    (folder / 'trust.json').write_text(json.dumps(dict(scene=name, trust=trust, split=out['split']), indent=2))
    print(name, 'water correction', round(trust, 5), flush=True)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        estimate_trust(n)
        clear()
